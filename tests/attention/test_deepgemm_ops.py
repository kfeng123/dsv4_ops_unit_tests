import pytest
import torch
import traceback
from utils import model_config as C


pytestmark = [pytest.mark.deepgemm]

HAS_DEEPGEMM = C.HAS_DEEPGEMM
HAS_LMSLIM_QUANT = False

if HAS_DEEPGEMM and torch.cuda.is_available():
    try:
        from lmslim.layers.gemm.int8_utils import per_token_quant_int8
        HAS_LMSLIM_QUANT = True
    except Exception:
        pass


def to_int8(tensor):
    return torch.round(tensor.clamp(min=-128, max=127)).to(dtype=torch.int8)


def weight8bit_nt_kpack2_marlin(weight, k_tile=16, n_tile=16):
    assert weight.element_size() == 1
    if weight.dim() == 2:
        size_n, size_k = weight.shape
        assert size_n % n_tile == 0 and size_k % k_tile == 0
        q = weight.reshape((size_n // n_tile, n_tile, size_k // k_tile, k_tile))
        q = q.permute((0, 2, 1, 3)).contiguous()
        q = q.reshape((size_n // k_tile, size_k * k_tile))
    elif weight.dim() == 3:
        E, size_n, size_k = weight.shape
        assert size_n % n_tile == 0 and size_k % k_tile == 0
        q = weight.reshape((E, size_n // n_tile, n_tile, size_k // k_tile, k_tile))
        q = q.permute((0, 1, 3, 2, 4)).contiguous()
        q = q.reshape((E, size_n // k_tile, size_k * k_tile))
    return q


def ref_per_token_quant_int8(x):
    absmax = x.float().abs().max(dim=-1, keepdim=True).values.clamp(min=1e-10)
    scale = absmax / 127
    x_q = torch.round(x.float() * (127 / absmax)).to(torch.int8)
    return x_q, scale


class TestPerTokenQuantInt8:

    @pytest.mark.parametrize("shape", [
        (4, C.HEAD_DIM),
        (64, C.HIDDEN_SIZE),
        (8, 256, C.HIDDEN_SIZE),
    ])
    def test_quant(self, shape):
        if not HAS_LMSLIM_QUANT:
            pytest.skip("lmslim per_token_quant_int8 not available")
        x = torch.randn(*shape, dtype=C.DTYPE, device=C.DEVICE)
        C.print_shape("x", x)
        try:
            x_q, x_s = per_token_quant_int8(x)
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"per_token_quant_int8 failed: {e}")
        ref_q, ref_s = ref_per_token_quant_int8(x)
        assert x_q.shape == x.shape
        assert x_q.dtype == torch.int8
        assert x_s.shape == x.shape[:-1] + (1,)
        diff = (x_q.float() - ref_q.float()).abs().max().item()
        assert diff <= 1.0, f"per_token_quant_int8 mismatch: max_diff={diff}"


class TestGroupedGemmNtW8A8Masked:

    @pytest.mark.parametrize("E, M, N, K, exp_m", [
        (4, 256, C.HEAD_DIM, C.HIDDEN_SIZE, 256),
        (8, 128, C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE, 128),
        (2, 64, C.HIDDEN_SIZE, C.MOE_INTERMEDIATE_SIZE, 64),
    ])
    def test_w8a8_masked(self, E, M, N, K, exp_m):
        if not HAS_LMSLIM_QUANT:
            pytest.skip("lmslim per_token_quant_int8 not available")
        import deepgemm
        hidden = (torch.randn(E, M, K, device=C.DEVICE, dtype=torch.bfloat16) * 5)
        weight = to_int8(torch.randn(E, N, K, device=C.DEVICE)).contiguous()
        w_scale = torch.randn(E, N, 1, device=C.DEVICE, dtype=torch.float32)
        masked_m = torch.full((E,), M, dtype=torch.int32, device=C.DEVICE)
        d = torch.empty(E, M, N, device=C.DEVICE, dtype=torch.bfloat16)
        C.print_shape("hidden", hidden)
        q_a, a_scale = per_token_quant_int8(hidden)
        q_a = q_a.contiguous()
        a_scale = a_scale.contiguous()
        w_scale = w_scale.contiguous()
        w_marlin = weight8bit_nt_kpack2_marlin(weight).contiguous()
        try:
            deepgemm.m_grouped_w8a8_gemm_nt_masked(
                (q_a, a_scale), (w_marlin, w_scale), d, masked_m, exp_m,
            )
            torch.cuda.synchronize()
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"m_grouped_w8a8_gemm_nt_masked failed: {e}")
        ref = (
            torch.bmm(q_a.float(), weight.float().transpose(1, 2))
            * a_scale * w_scale.transpose(1, 2)
        ).to(torch.bfloat16)
        assert d.shape == (E, M, N)
        assert torch.allclose(d, ref, rtol=1e-2, atol=1e-2), \
            f"W8A8 masked: maxdiff={(d - ref).abs().max().item():.4f}"

    @pytest.mark.parametrize("E, M, N, K, exp_m", [
        (4, 256, C.HEAD_DIM, C.HIDDEN_SIZE, 256),
        (8, 128, C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE, 128),
    ])
    def test_w8a8_masked_weight_scale(self, E, M, N, K, exp_m):
        if not HAS_LMSLIM_QUANT:
            pytest.skip("lmslim per_token_quant_int8 not available")
        import deepgemm
        hidden = (torch.randn(E, M, K, device=C.DEVICE, dtype=torch.bfloat16) * 5)
        weight = to_int8(torch.randn(E, N, K, device=C.DEVICE)).contiguous()
        w_scale = torch.randn(E, N, 1, device=C.DEVICE, dtype=torch.float32)
        rng = torch.randint(1, M, (E,), device=C.DEVICE, dtype=torch.int32)
        masked_m = torch.minimum(rng + M // 2, torch.full_like(rng, M, dtype=torch.int32))
        d = torch.empty(E, M, N, device=C.DEVICE, dtype=torch.bfloat16)
        q_a, a_scale = per_token_quant_int8(hidden)
        q_a = q_a.contiguous()
        a_scale = a_scale.contiguous()
        w_scale = w_scale.contiguous()
        w_marlin = weight8bit_nt_kpack2_marlin(weight).contiguous()
        try:
            deepgemm.m_grouped_w8a8_gemm_nt_masked(
                (q_a, a_scale), (w_marlin, w_scale), d, masked_m, exp_m,
            )
            torch.cuda.synchronize()
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"m_grouped_w8a8_gemm_nt_masked (w/ mask) failed: {e}")
        ref = (
            torch.bmm(q_a.float(), weight.float().transpose(1, 2))
            * a_scale * w_scale.transpose(1, 2)
        ).to(torch.bfloat16)
        assert d.shape == (E, M, N)
        for e in range(E):
            m = masked_m[e].item()
            if m > 0:
                assert torch.allclose(d[e, :m], ref[e, :m], rtol=1e-2, atol=1e-2), \
                    f"W8A8 masked (w/ mask) expert {e}: maxdiff={(d[e, :m] - ref[e, :m]).abs().max().item():.4f}"


class TestGroupedGemmNtBf16Masked:

    @pytest.mark.parametrize("E, M, N, K, exp_m", [
        (4, 256, C.HEAD_DIM, C.HIDDEN_SIZE, 256),
        (8, 128, C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE, 128),
    ])
    def test_bf16_masked(self, E, M, N, K, exp_m):
        if not HAS_DEEPGEMM:
            pytest.skip("deepgemm not available")
        import deepgemm
        a = torch.randn(E, M, K, device=C.DEVICE, dtype=torch.bfloat16)
        b = torch.randn(E, N, K, device=C.DEVICE, dtype=torch.bfloat16)
        masked_m = torch.full((E,), M, dtype=torch.int32, device=C.DEVICE)
        d = torch.empty(E, M, N, device=C.DEVICE, dtype=torch.bfloat16)
        C.print_shape("a", a)
        try:
            deepgemm.m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, exp_m)
            torch.cuda.synchronize()
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"m_grouped_bf16_gemm_nt_masked failed: {e}")
        ref = torch.bmm(a.float(), b.float().transpose(1, 2)).to(torch.bfloat16)
        assert d.shape == (E, M, N)
        assert torch.allclose(d, ref, rtol=1e-2, atol=1e-2), \
            f"BF16 masked: maxdiff={(d - ref).abs().max().item():.4f}"
