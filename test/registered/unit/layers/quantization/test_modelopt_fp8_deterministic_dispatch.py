"""ModelOpt per-tensor FP8 dispatch under deterministic inference."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import torch  # noqa: E402

from sglang.srt.layers.quantization import modelopt_quant  # noqa: E402


class TestModelOptFp8DeterministicDispatch(CustomTestCase):
    def _apply(self, *, deterministic, use_sm120_fp8=False):
        method = object.__new__(modelopt_quant.ModelOptFp8LinearMethod)
        method.use_marlin = False
        method.use_sm120_fp8 = use_sm120_fp8
        method.cutlass_fp8_supported = True
        method.should_use_torch_scaled_mm = None
        layer = SimpleNamespace(
            weight=torch.empty((8, 4), dtype=torch.float8_e4m3fn),
            weight_scale=torch.ones(1),
            input_scale=torch.ones(1),
            orig_dtype=torch.bfloat16,
            use_flashinfer_bmm=True,
        )
        x = torch.empty((2, 8), dtype=torch.bfloat16)
        bmm_output = torch.zeros((2, 4), dtype=torch.bfloat16)
        fallback_output = torch.zeros((2, 4), dtype=torch.bfloat16)
        deterministic_output = torch.zeros((2, 4), dtype=torch.bfloat16)

        with (
            patch.object(
                modelopt_quant,
                "get_exec",
                return_value=SimpleNamespace(
                    deterministic=SimpleNamespace(
                        enable_deterministic_inference=deterministic
                    )
                ),
            ),
            patch.object(
                modelopt_quant,
                "apply_fp8_linear_bmm_flashinfer",
                return_value=bmm_output,
            ) as bmm,
            patch.object(
                modelopt_quant, "apply_fp8_linear", return_value=fallback_output
            ) as fallback,
            patch.object(
                modelopt_quant,
                "apply_fp8_linear_deterministic",
                return_value=deterministic_output,
            ) as sm120_deterministic,
        ):
            actual = method.apply(layer, x)

        return (
            actual,
            bmm_output,
            fallback_output,
            deterministic_output,
            bmm,
            fallback,
            sm120_deterministic,
        )

    def test_deterministic_uses_the_row_stable_fallback(self):
        """FlashInfer bmm_fp8 rows vary with batch shape, so deterministic mode
        must route them through the existing row-stable FP8 linear path."""
        (
            actual,
            _,
            fallback_output,
            _,
            bmm,
            fallback,
            sm120_deterministic,
        ) = self._apply(deterministic=True)

        self.assertIs(actual, fallback_output)
        fallback.assert_called_once()
        bmm.assert_not_called()
        sm120_deterministic.assert_not_called()

    def test_normal_mode_keeps_flashinfer_bmm(self):
        actual, bmm_output, _, _, bmm, fallback, sm120_deterministic = self._apply(
            deterministic=False
        )

        self.assertIs(actual, bmm_output)
        bmm.assert_called_once()
        fallback.assert_not_called()
        sm120_deterministic.assert_not_called()

    def test_sm120_deterministic_path_stays_first(self):
        actual, _, _, deterministic_output, bmm, fallback, sm120_deterministic = (
            self._apply(deterministic=True, use_sm120_fp8=True)
        )

        self.assertIs(actual, deterministic_output)
        sm120_deterministic.assert_called_once()
        bmm.assert_not_called()
        fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
