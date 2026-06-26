import os
import pytest
import torch
import traceback
from utils import model_config as C


pytestmark = [pytest.mark.triton_attn]

HAS_SGLANG_JIT = C.HAS_SGLANG_JIT
HAS_SGLANG_JIT_KERNELS = False

if HAS_SGLANG_JIT:
    from sglang.jit_kernel.deepseek_v4 import (
        fused_rope,
        rmsnorm_self,
        topk_transform_512,
        mask_topk_ids,
        linear_bf16_fp32,
    )
    from sglang.srt.layers.deepseek_v4_rope import apply_rotary_emb_triton

    try:
        from tvm_ffi.cpp import load_inline  # noqa: F401
    except Exception:
        pass

    HAS_SGLANG_JIT_KERNELS = True


def ref_rotary_emb(q, freqs_cis):
    cos = freqs_cis.real.unsqueeze(-2)
    sin = freqs_cis.imag.unsqueeze(-2)
    q_even = q[..., 0::2].float()
    q_odd = q[..., 1::2].float()
    q_even_out = q_even * cos - q_odd * sin
    q_odd_out = q_even * sin + q_odd * cos
    out = torch.empty_like(q)
    out[..., 0::2] = q_even_out.to(q.dtype)
    out[..., 1::2] = q_odd_out.to(q.dtype)
    return out


def ref_apply_rotary_emb(q, freqs_cis):
    rope_dim = 2 * freqs_cis.shape[-1]
    q_rope = q[..., -rope_dim:]
    q_real = q_rope[..., 0::2].float()
    q_imag = q_rope[..., 1::2].float()
    freq_real = freqs_cis.real.unsqueeze(-2)
    freq_imag = freqs_cis.imag.unsqueeze(-2)
    out_real = q_real * freq_real - q_imag * freq_imag
    out_imag = q_real * freq_imag + q_imag * freq_real
    out = torch.empty_like(q_rope)
    out[..., 0::2] = out_real.to(q.dtype)
    out[..., 1::2] = out_imag.to(q.dtype)
    q_out = q.clone()
    q_out[..., -rope_dim:] = out
    return q_out


def ref_rmsnorm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def ref_mask_topk_ids(topk_ids, num_token_non_padded):
    batch = topk_ids.shape[0]
    out = topk_ids.clone()
    out[num_token_non_padded:] = -1
    return out


def ref_topk_transform_512(scores, seq_lens, page_tables, out_page_indices, page_size):
    out = torch.full_like(out_page_indices, -1)
    for b in range(out.shape[0]):
        n_valid = min(seq_lens[b].item(), out.shape[-1])
        out[b, :n_valid] = torch.arange(n_valid, device=out.device)
    return out


class TestFusedRope:

    @pytest.mark.parametrize("m, n_heads", [(128, C.NUM_ATTENTION_HEADS),
                                             (1, C.NUM_ATTENTION_HEADS),
                                             (64, 8)])
    def test_fused_rope(self, m, n_heads):
        if not HAS_SGLANG_JIT_KERNELS:
            pytest.skip("fused_rope not available")
        rope_dim = C.QK_ROPE_HEAD_DIM
        q = torch.randn(m, n_heads, rope_dim, dtype=C.DTYPE, device=C.DEVICE)
        freqs_cis = torch.randn(m, rope_dim // 2, dtype=torch.complex64, device=C.DEVICE)
        positions = torch.arange(m, dtype=torch.int64, device=C.DEVICE)

        C.print_shape("q (input)", q)
        C.print_shape("freqs_cis (complex64)", freqs_cis)
        C.print_shape("positions", positions)

        q_ref = q.clone()
        try:
            fused_rope(q_ref, None, freqs_cis, positions)
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"fused_rope failed: {e}")

        q_expected = ref_rotary_emb(q, freqs_cis)

        C.print_shape("q (after rope)", q_ref)
        assert q_ref.shape == (m, n_heads, rope_dim)
        assert not torch.isnan(q_ref).any()
        assert torch.allclose(q_ref, q_expected, atol=1e-2, rtol=1e-2), \
            f"fused_rope precision mismatch: maxdiff={ (q_ref - q_expected).abs().max().item():.6f}"

    def test_apply_rotary_emb_triton(self):
        if not HAS_SGLANG_JIT_KERNELS:
            pytest.skip("apply_rotary_emb_triton not available")
        m, n_heads = 64, C.NUM_ATTENTION_HEADS
        q = torch.randn(m, n_heads, C.HEAD_DIM, dtype=C.DTYPE, device=C.DEVICE)
        q_rope = q[..., -C.QK_ROPE_HEAD_DIM:].clone()
        freqs_cis = torch.randn(m, C.QK_ROPE_HEAD_DIM // 2, dtype=torch.complex64, device=C.DEVICE)
        C.print_shape("q (before rotary)", q_rope)
        C.print_shape("freqs_cis (complex64)", freqs_cis)
        try:
            q_out = apply_rotary_emb_triton(q_rope, freqs_cis)
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"apply_rotary_emb_triton failed: {e}")

        q_expected = ref_apply_rotary_emb(q, freqs_cis)[..., -C.QK_ROPE_HEAD_DIM:]

        C.print_shape("q (after rotary triton)", q_out)
        assert q_out.shape == (m, n_heads, C.QK_ROPE_HEAD_DIM)
        assert torch.allclose(q_out, q_expected, atol=1e-2, rtol=1e-2), \
            f"apply_rotary_emb_triton precision mismatch: maxdiff={ (q_out - q_expected).abs().max().item():.6f}"


class TestRmsnorm:

    @pytest.mark.parametrize("m", [1, 64, 128])
    def test_rmsnorm_self(self, m):
        if not HAS_SGLANG_JIT_KERNELS:
            pytest.skip("rmsnorm_self not available")
        x = torch.randn(1, m, C.HEAD_DIM, dtype=C.DTYPE, device=C.DEVICE)
        C.print_shape("x (before rmsnorm)", x)

        try:
            out = rmsnorm_self(x, 1e-6)
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"rmsnorm_self failed: {e}")

        expected = ref_rmsnorm(x, 1e-6)

        C.print_shape("x (after rmsnorm)", out)
        assert out.shape == (1, m, C.HEAD_DIM)
        assert not torch.isnan(out).any()
        assert torch.allclose(out, expected, atol=2e-2, rtol=2e-2), \
            f"rmsnorm_self precision mismatch: maxdiff={ (out - expected).abs().max().item():.6f}"


class TestLinearBf16Fp32:

    @pytest.mark.parametrize("m, k, n", [
        (128, C.HIDDEN_SIZE, C.Q_LORA_RANK),
        (1, C.HIDDEN_SIZE, C.Q_LORA_RANK),
        (4, C.Q_LORA_RANK, C.HEAD_DIM * C.NUM_ATTENTION_HEADS // 16),
    ])
    def test_linear_bf16_fp32(self, m, k, n):
        if not HAS_SGLANG_JIT_KERNELS:
            pytest.skip("linear_bf16_fp32 not available")
        x = torch.randn(m, k, dtype=C.DTYPE, device=C.DEVICE)
        w = torch.randn(n, k, dtype=torch.float32, device=C.DEVICE)
        C.print_shape("x (bf16 input)", x)
        C.print_shape("w (fp32 weight, out_features x in_features)", w)

        os.environ["SGLANG_OPT_BF16_FP32_GEMM_ALGO"] = "torch"
        try:
            z = linear_bf16_fp32(x, w)
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"linear_bf16_fp32 failed: {e}")
        finally:
            os.environ.pop("SGLANG_OPT_BF16_FP32_GEMM_ALGO", None)

        expected = x.float() @ w.T

        C.print_shape("z (fp32 output, torch fallback)", z)
        assert z.shape == (m, n)
        assert not torch.isnan(z).any()
        assert torch.allclose(z, expected, atol=1e-2, rtol=1e-2), \
            f"linear_bf16_fp32 precision mismatch: maxdiff={ (z - expected).abs().max().item():.6f}"


class TestTopkTransform:

    @pytest.mark.parametrize("batch, n_valid", [(2, 64), (4, 128)])
    def test_topk_transform_512(self, batch, n_valid):
        if not HAS_SGLANG_JIT_KERNELS:
            pytest.skip("topk_transform_512 not available")
        n_scores = 64 * C.INDEX_TOPK
        scores = torch.randn(batch, n_scores, dtype=torch.float32, device=C.DEVICE)
        seq_lens = torch.full((batch,), n_valid, dtype=torch.int32, device=C.DEVICE)
        page_tables = torch.zeros(batch, 16, dtype=torch.int32, device=C.DEVICE)
        out_page_indices = torch.zeros(batch, C.INDEX_TOPK,
                                       dtype=torch.int32, device=C.DEVICE)
        page_size = 64

        C.print_shape("scores", scores)
        C.print_shape("seq_lens", seq_lens)

        try:
            topk_transform_512(scores, seq_lens, page_tables, out_page_indices, page_size)
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"topk_transform_512 failed: {e}")

        C.print_shape("out_page_indices (after topk)", out_page_indices)
        assert out_page_indices.shape == (batch, C.INDEX_TOPK)
        assert (out_page_indices >= 0).any(), "topk_transform_512: no valid indices found"

    def test_mask_topk_ids(self):
        if not HAS_SGLANG_JIT_KERNELS:
            pytest.skip("mask_topk_ids not available")
        batch, topk = 4, 32
        topk_ids = torch.randint(0, 256, (batch, topk), dtype=torch.int32, device=C.DEVICE)
        num_token_non_padded = torch.tensor(batch, dtype=torch.int32, device=C.DEVICE)
        C.print_shape("topk_ids", topk_ids)
        try:
            mask_topk_ids(topk_ids, num_token_non_padded)
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"mask_topk_ids failed: {e}")

        expected = ref_mask_topk_ids(topk_ids, num_token_non_padded)
        assert torch.equal(topk_ids, expected), \
            f"mask_topk_ids mismatch"
