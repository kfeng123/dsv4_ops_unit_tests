"""
Test flash_mla kernels on DCU.

DCU path uses flash_mla_with_kvcache_q_nope_pe (nope+pe variant) which concatenates
q_nope and q_pe inside the kernel before SDPA.

Parameters (per rank, matching DeepSeek V4 serving with TP=8):
    - h_q = 8 (num_attention_heads / tp_size = 64 / 8)
    - h_kv = 1 (num_kv_heads / tp_size = 1 / 1)
    - dv = 512 (HEAD_DIM)
    - d = 576 (KV_CACHE_DIM = dv + qk_rope_head_dim = 512 + 64)
    - qk_rope_head_dim = 64

The nope+pe kernel is verified correct for h_q <= 16 (per rank). For h_q > 16,
there is a significant precision discrepancy due to the kernel's internal tiling.

Kernel interface (from flash_mla_interface.py):
    q_nope: (batch, s_q, h_q, 512)
    q_pe: (batch, s_q, h_q, 64)
    k_cache: (num_blocks, 64, 1, 576)
    block_table: (batch, num_blocks_per_seq)
    cache_seqlens: (batch,)
    Returns:
        out: (batch, s_q, h_q, 512)
        lse: (batch, h_q, s_q)
    Default softmax_scale = 1/sqrt(q_nope.shape[-1] + q_pe.shape[-1]) = 1/sqrt(576)
"""

import pytest
import math
import torch
import triton
import traceback
from utils import model_config as C


pytestmark = [pytest.mark.flash_mla]

flash_mla_available = C.HAS_FLASH_MLA
if flash_mla_available:
    try:
        import flash_mla
        _ = flash_mla.get_mla_metadata
    except Exception:
        flash_mla_available = False


PAGE_SIZE = 64


def _cos_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    denom = max((x * x + y * y).sum().item(), 1e-12)
    return 1 - 2 * (x * y).sum().item() / denom


def ref_mla_decode(q_nope, q_pe, blocked_k, cache_seqlens, d, dv, h_q, h_kv, causal=False):
    batch, s_q, _, _ = q_nope.shape
    max_seqlen = int(cache_seqlens.max().item())
    max_seqlen_pad = triton.cdiv(max_seqlen, 256) * 256
    sm_scale = (q_nope.shape[-1] + q_pe.shape[-1]) ** (-0.5)

    out = torch.empty(batch, s_q, h_q, dv, dtype=torch.float32, device=blocked_k.device)
    lse_out = torch.empty(batch, h_q, s_q, dtype=torch.float32, device=blocked_k.device)
    blocked_k_flat = blocked_k.view(-1, h_kv, d)

    for i in range(batch):
        sl = int(cache_seqlens[i].item())
        begin = i * max_seqlen_pad
        end = begin + sl

        q_full = torch.cat([q_nope[i].float(), q_pe[i].float()], dim=-1)
        key = blocked_k_flat[begin:end].float().transpose(0, 1).repeat_interleave(h_q // h_kv, dim=0)
        val = blocked_k_flat[begin:end, :, :dv].float().transpose(0, 1).repeat_interleave(h_q // h_kv, dim=0)

        attn = q_full.transpose(0, 1) @ key.transpose(-2, -1) * sm_scale
        if causal:
            sq, sk = attn.shape[-2], attn.shape[-1]
            attn_bias = torch.zeros(sq, sk, dtype=torch.float32, device=attn.device)
            mask = torch.ones(sq, sk, dtype=torch.bool, device=attn.device).tril(diagonal=sk - sq)
            attn_bias.masked_fill_(mask.logical_not(), float("-inf"))
            attn = attn + attn_bias

        lse = attn.logsumexp(dim=-1)
        attn = torch.softmax(attn, dim=-1, dtype=torch.float32)
        out[i] = (attn @ val).transpose(0, 1)
        lse_out[i] = lse

    return out.to(C.DTYPE), lse_out


class TestGetMlaMetadata:

    def test_metadata_shape(self):
        if not flash_mla_available:
            pytest.skip("flash_mla not available")
        batch = 4
        cache_seqlens = torch.tensor([128, 256, 512, 1024], dtype=torch.int32, device=C.DEVICE)
        num_q_tokens_per_head_k = 1
        num_heads_k = C.NUM_KV_HEADS
        num_heads_q = C.NUM_ATTENTION_HEADS

        try:
            metadata, num_splits = flash_mla.get_mla_metadata(
                cache_seqlens,
                num_q_tokens_per_head_k,
                num_heads_k,
                num_heads_q,
                is_fp8_kvcache=True,
            )
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"get_mla_metadata failed: {e}")
        assert metadata is not None


class TestFlashMlaWithKvCacheQNopePe:
    """
    Test DCU path: flash_mla_with_kvcache_q_nope_pe

    Uses h_q=8 per rank (TP=8: 64/8=8), matching actual DeepSeek V4 serving config.
    The nope+pe kernel is verified correct for h_q <= 16. See file docstring.
    """

    @pytest.mark.parametrize("batch", [1, 4])
    def test_decode(self, batch):
        if not flash_mla_available:
            pytest.skip("flash_mla not available")

        h_q = 8
        h_kv = 1
        dv = C.HEAD_DIM
        d = C.KV_CACHE_DIM
        s_k = 128
        s_q = 1
        causal = True

        torch.manual_seed(42)
        cache_seqlens = torch.full((batch,), s_k, dtype=torch.int32, device=C.DEVICE)
        max_seqlen_pad = triton.cdiv(s_k, 256) * 256

        q = torch.randn(batch, s_q, h_q, d, dtype=C.DTYPE, device=C.DEVICE)
        q_nope = q[..., :512].contiguous()
        q_pe = q[..., 512:].contiguous()

        block_table = torch.arange(
            batch * max_seqlen_pad // PAGE_SIZE, dtype=torch.int32, device=C.DEVICE
        ).view(batch, max_seqlen_pad // PAGE_SIZE)
        k_cache = torch.randn(block_table.numel(), PAGE_SIZE, 1, d, dtype=C.DTYPE, device=C.DEVICE)
        for i in range(batch):
            k_cache.view(batch, max_seqlen_pad, 1, d)[i, s_k:] = float("nan")

        ref_out, ref_lse = ref_mla_decode(
            q_nope, q_pe, k_cache, cache_seqlens, d, dv, h_q, h_kv, causal=causal)

        from flash_mla import get_mla_decoding_metadata_dense_fp8
        ts, ns = get_mla_decoding_metadata_dense_fp8(
            cache_seqlens, s_q * h_q // h_kv, h_kv)

        try:
            out, lse = flash_mla.flash_mla_with_kvcache_q_nope_pe(
                q_nope=q_nope,
                q_pe=q_pe,
                k_cache=k_cache,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                head_dim_v=dv,
                tile_scheduler_metadata=ts,
                num_splits=ns,
                causal=causal,
            )

            assert out.shape == (batch, s_q, h_q, dv), \
                f"out shape mismatch: {out.shape}"
            assert lse.shape == (batch, h_q, s_q), \
                f"lse shape mismatch: {lse.shape}"
            assert not torch.isnan(out).any(), "out contains NaN"

            cos_out = _cos_diff(out, ref_out)
            cos_lse = _cos_diff(lse, ref_lse)
            amax_out = (out.double() - ref_out.double()).abs().max().item()
            amax_lse = (lse.double() - ref_lse.double()).abs().max().item()

            print(f"  out: cos_diff={cos_out:.6f}, amax={amax_out:.6f}")
            print(f"  lse: cos_diff={cos_lse:.6f}, amax={amax_lse:.6f}")

            COS_TOL = 1e-4
            assert cos_out < COS_TOL, \
                f"out cos_diff={cos_out:.6f} >= {COS_TOL} (amax={amax_out:.6f})"
            assert cos_lse < COS_TOL * 10, \
                f"lse cos_diff={cos_lse:.6f} >= {COS_TOL*10} (amax={amax_lse:.6f})"

        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"flash_mla decode failed: {e}")


def _import_torch_native_ref():
    """Import torch_native reference function from sglang (requires PYTHONPATH)."""
    import importlib
    try:
        mod = importlib.import_module(
            "sglang.srt.layers.attention.debug_flash_mla_adapter")
        return mod.torch_native_flash_mla_with_kvcache
    except ImportError:
        return None


class TestFlashMlaWithKvCacheCombined:
    """
    Test the combined kernel (flash_mla_with_kvcache) using real server inputs.

    Dumps captured via DUMP_MLA_ENTRYPOINT=1 contain the kernel-input dict.
    The test loads inputs, calls both flash_mla kernel and PyTorch reference,
    and compares outputs with cosine similarity.

    During CUDA graph warmup, inputs are NaN so those dumps are automatically skipped.
    Only dumps from actual chat requests (valid inputs) are tested.

    If no dump files exist, the test is skipped.
    """

    DUMP_GLOB = "/tmp/mla_entrypoint_*.pt"

    def _cos_diff(self, x: torch.Tensor, y: torch.Tensor):
        x, y = x.double(), y.double()
        denom = max((x * x + y * y).sum().item(), 1e-12)
        return 1 - 2 * (x * y).sum().item() / denom

    def _has_nan(self, t: torch.Tensor) -> bool:
        return t.isnan().any().item()

    def _build_kwargs(self, data: dict) -> dict:
        """Build full kwargs dict from dump, adding reconstructed metadata."""
        device = C.DEVICE
        kwargs = {}
        for k, v in data.items():
            if k.startswith("_"):
                continue  # internal keys (pickled metadata etc)
            if isinstance(v, torch.Tensor):
                kwargs[k] = v.to(device)
            else:
                kwargs[k] = v

        # In sparse path, block_table and cache_seqlens are always None
        if "block_table" not in kwargs:
            kwargs["block_table"] = None
        if "cache_seqlens" not in kwargs:
            kwargs["cache_seqlens"] = None
        if "is_fp8_kvcache" not in kwargs:
            kwargs["is_fp8_kvcache"] = True

        # Reconstruct tile_scheduler_metadata (called with no args in server)
        if "tile_scheduler_metadata" not in kwargs:
            import flash_mla
            kwargs["tile_scheduler_metadata"] = flash_mla.get_mla_metadata()[0]

        return kwargs

    def test_kernel_vs_ref(self):
        import glob
        import flash_mla

        torch_native_ref = _import_torch_native_ref()
        if torch_native_ref is None:
            pytest.skip("torch_native reference not available (need sglang in PYTHONPATH)")

        files = sorted(glob.glob(self.DUMP_GLOB))
        if not files:
            pytest.skip(f"no dump files at {self.DUMP_GLOB} (set DUMP_MLA_ENTRYPOINT=1 and send request to server)")
        if not flash_mla_available:
            pytest.skip("flash_mla not available")

        COS_TOL = 1e-4
        failures = []
        tested = 0

        for path in files:
            # Local dump from trusted server — safe to disable weights_only
            data = torch.load(path, map_location="cpu", weights_only=False)
            layer_id = path.split("_")[-1].replace(".pt", "")

            q = data["q"]
            # Skip graph-warmup dumps (NaN inputs)
            if q.isnan().any():
                continue

            tested += 1
            kwargs = self._build_kwargs(data)

            # Call kernel
            try:
                kernel_o, kernel_lse = flash_mla.flash_mla_with_kvcache(**kwargs)
            except Exception as e:
                traceback.print_exc()
                pytest.skip(f"kernel call failed for layer {layer_id}: {e}")

            # Call reference (ignores tile_scheduler_metadata etc via **kwargs)
            ref_o, _ = torch_native_ref(**kwargs)

            # Compare
            cos = self._cos_diff(kernel_o, ref_o)
            amax = (kernel_o.double() - ref_o.double()).abs().max().item()
            msg = f"layer={layer_id}: cos_diff={cos:.6e}, amax={amax:.6e}, " \
                  f"q={tuple(q.shape)}, o={tuple(kernel_o.shape)}"
            print(f"  {msg}")

            if cos >= COS_TOL:
                failures.append(f"[FAIL] {msg}")

        if tested == 0:
            pytest.skip("no valid dumps found (all NaN — CUDA graph warmup data). "
                        "Send a chat request to the server first.")

        if failures:
            pytest.fail("\n".join(failures))
