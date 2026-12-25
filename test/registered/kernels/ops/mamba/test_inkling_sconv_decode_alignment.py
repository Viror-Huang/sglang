"""fused_causal_conv1d_update_decode must handle channel-contiguous strided views."""

import pytest
import torch

from sglang.kernels.ops.mamba.inkling_sconv import (
    fused_causal_conv1d_update_decode as cuda_fused_decode,
)
from sglang.kernels.ops.mamba.inkling_sconv_triton import (
    fused_causal_conv1d_update_decode as fused_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

VIEW_KINDS = (
    "aligned",
    "odd_x_offset",
    "odd_x_stride",
    "odd_cache_offset",
    "odd_cache_stride",
)
MISALIGNED_VIEW_KINDS = VIEW_KINDS[1:]


def _make_inputs(view_kind: str):
    torch.manual_seed(0)
    T, D, W, pool = 4, 128, 4, 16
    weight = torch.randn(D, W, device="cuda", dtype=torch.bfloat16)
    cache_indices = torch.tensor([0, -1, 2, 3], dtype=torch.int32, device="cuda")
    cache_mask = torch.tensor(
        [True, True, False, True], dtype=torch.bool, device="cuda"
    )

    x_storage = torch.randn(T, D + 2, device="cuda", dtype=torch.bfloat16)
    x = x_storage[:, :D]
    cache_storage = torch.randn(pool, W - 1, D, device="cuda", dtype=torch.bfloat16)
    cache = cache_storage

    if view_kind == "odd_x_offset":
        x = x_storage[:, 1 : D + 1]
    elif view_kind == "odd_x_stride":
        x_storage = torch.randn(T, D + 1, device="cuda", dtype=torch.bfloat16)
        x = x_storage[:, :D]
    elif view_kind == "odd_cache_offset":
        cache_storage = torch.randn(
            pool, W - 1, D + 2, device="cuda", dtype=torch.bfloat16
        )
        cache = cache_storage[:, :, 1 : D + 1]
    elif view_kind == "odd_cache_stride":
        cache_storage = torch.randn(
            pool, W - 1, D + 1, device="cuda", dtype=torch.bfloat16
        )
        cache = cache_storage[:, :, :D]
    elif view_kind != "aligned":
        raise ValueError(f"unknown view kind: {view_kind}")

    return x, weight, cache, cache_indices, cache_mask


def _reference_decode(x, weight, cache, cache_indices, cache_mask):
    T, D = x.shape
    W1 = weight.shape[1] - 1
    xf = x.float()
    wf = weight.float()
    cache_f = cache.float()
    out = torch.empty((T, D), dtype=torch.float32, device=x.device)
    expected_cache = cache.clone()

    for t in range(T):
        raw_slot = int(cache_indices[t].item())
        valid = raw_slot != -1
        slot = raw_slot if valid else 0
        use_history = bool(cache_mask[t].item())
        acc = xf[t] * wf[:, W1]
        if use_history:
            for iw in range(W1):
                acc = acc + cache_f[slot, iw] * wf[:, iw]
        acc = torch.nn.functional.silu(acc) + xf[t]
        out[t] = acc

        if valid:
            if W1 > 1:
                expected_cache[slot, : W1 - 1] = cache[slot, 1:W1] if use_history else 0
            expected_cache[slot, W1 - 1] = x[t]

    return out.to(torch.bfloat16), expected_cache


@pytest.mark.parametrize("view_kind", VIEW_KINDS)
def test_fused_decode_handles_channel_contiguous_views(view_kind):
    x, weight, cache, cache_indices, cache_mask = _make_inputs(view_kind)
    expected_y, expected_cache = _reference_decode(
        x, weight, cache, cache_indices, cache_mask
    )

    actual_y = fused_decode(
        x,
        weight,
        cache,
        cache_indices,
        cache_mask,
        activation="silu",
        use_residual=True,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(actual_y, expected_y, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)


@pytest.mark.parametrize("view_kind", MISALIGNED_VIEW_KINDS)
def test_cuda_jit_rejects_misaligned_views(view_kind):
    x, weight, cache, cache_indices, cache_mask = _make_inputs(view_kind)
    before = cache.clone()

    with pytest.raises(Exception, match="Tensor match failed"):
        cuda_fused_decode(
            x,
            weight,
            cache,
            cache_indices,
            cache_mask,
            activation="silu",
            use_residual=True,
        )

    torch.testing.assert_close(cache, before, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-x"]))
