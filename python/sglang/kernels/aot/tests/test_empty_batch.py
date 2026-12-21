import sys

import pytest
import torch
from sgl_kernel import (
    fp8_scaled_mm,
    fused_qk_norm_rope,
    int8_scaled_mm,
    moe_sum_reduce,
)


@pytest.mark.parametrize(
    "fn, input_dtype, out_dtype",
    [
        (int8_scaled_mm, torch.int8, torch.bfloat16),
        (fp8_scaled_mm, torch.float8_e4m3fn, torch.bfloat16),
    ],
)
def test_scaled_mm_empty_batch_returns_empty_output(fn, input_dtype, out_dtype):
    mat_a = torch.empty((0, 128), dtype=input_dtype)
    mat_b = torch.empty((128, 32), dtype=input_dtype)
    scales_a = torch.empty((0,), dtype=torch.float32)
    scales_b = torch.empty((32,), dtype=torch.float32)

    output = fn(mat_a, mat_b, scales_a, scales_b, out_dtype)

    assert output.shape == (0, 32)
    assert output.dtype == out_dtype
    assert output.device == mat_a.device


def test_moe_sum_reduce_empty_batch_is_noop():
    input_tensor = torch.empty((0, 4, 32), dtype=torch.bfloat16)
    output_tensor = torch.empty((0, 32), dtype=torch.bfloat16)

    assert moe_sum_reduce(input_tensor, output_tensor, 2.5) is None
    assert output_tensor.shape == (0, 32)


def test_fused_qk_norm_rope_empty_batch_is_noop():
    qkv = torch.empty((0, 8 * 64), dtype=torch.bfloat16)
    weight = torch.ones((64,), dtype=torch.bfloat16)
    position_ids = torch.empty((0,), dtype=torch.int32)

    assert (
        fused_qk_norm_rope(
            qkv,
            4,
            2,
            2,
            64,
            1e-6,
            weight,
            weight,
            10000.0,
            True,
            position_ids,
            1.0,
            1.0,
            1.0,
            1.0,
        )
        is None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
