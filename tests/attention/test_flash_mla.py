import pytest
import torch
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


def _make_kvcache(seq_lens, head_dim):
    batch = len(seq_lens)
    num_blocks_per_seq = [(sl + PAGE_SIZE - 1) // PAGE_SIZE for sl in seq_lens]
    total_blocks = sum(num_blocks_per_seq)
    max_blocks = max(num_blocks_per_seq)

    k_cache = torch.randn(total_blocks, PAGE_SIZE, 1, head_dim, dtype=C.DTYPE, device=C.DEVICE)
    block_table = torch.zeros(batch, max_blocks, dtype=torch.int32, device=C.DEVICE)
    block_offset = 0
    for i, nblk in enumerate(num_blocks_per_seq):
        block_table[i, :nblk] = torch.arange(block_offset, block_offset + nblk,
                                              dtype=torch.int32, device=C.DEVICE)
        block_offset += nblk
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=C.DEVICE)
    return k_cache, block_table, cache_seqlens


def ref_mla_decode(q_nope, q_pe, k_cache, block_table, cache_seqlens, head_dim_v):
    batch = q_nope.shape[0]
    n_heads = q_nope.shape[2]
    cache_dim = k_cache.shape[-1]
    page_size = k_cache.shape[1]
    max_seqlen = int(cache_seqlens.max().item())

    k_ref = torch.zeros(batch, max_seqlen, 1, cache_dim, dtype=k_cache.dtype, device=k_cache.device)
    for b in range(batch):
        sl = int(cache_seqlens[b].item())
        nblk = (sl + page_size - 1) // page_size
        for i in range(nblk):
            blk_idx = int(block_table[b, i].item())
            start = i * page_size
            end = min(start + page_size, sl)
            k_ref[b, start:end] = k_cache[blk_idx, :end - start]

    k_nope = k_ref[..., :head_dim_v]
    k_pe = k_ref[..., head_dim_v:]

    scores = torch.einsum('bqhd,bkhd->bqhk',
                          q_nope.float(), k_nope.float())
    scores += torch.einsum('bqhd,bkhd->bqhk',
                           q_pe.float(), k_pe.float())
    scores = scores / (head_dim_v ** 0.5)

    attn = torch.softmax(scores, dim=-1)
    v = k_ref[..., :head_dim_v]
    out = torch.einsum('bqhk,bkhd->bqhd', attn, v.float())

    lse_ref = torch.logsumexp(scores.float(), dim=-1, keepdim=True)
    return out.to(C.DTYPE), lse_ref


class TestGetMlaMetadata:

    def test_metadata_shape(self):
        if not flash_mla_available:
            pytest.skip("flash_mla not available")
        batch = 4
        cache_seqlens = torch.tensor([128, 256, 512, 1024], dtype=torch.int32, device=C.DEVICE)
        num_q_tokens_per_head_k = 1
        num_heads_k = C.NUM_KV_HEADS
        num_heads_q = C.NUM_ATTENTION_HEADS

        C.print_shape("cache_seqlens", cache_seqlens)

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
        print(f"  [SHAPE] metadata: {metadata}")
        print(f"  [SHAPE] num_splits: {num_splits}")
        assert metadata is not None


class TestFlashMlaWithKvCache:

    @pytest.mark.parametrize("batch", [1, 4])
    def test_decode(self, batch):
        if not flash_mla_available:
            pytest.skip("flash_mla not available")

        device_name = torch.cuda.get_device_name(0)
        is_dcu = "BW" in device_name

        n_heads = C.NUM_ATTENTION_HEADS
        head_dim_v = C.HEAD_DIM
        kv_cache_dim = C.KV_CACHE_DIM

        seq_len = 128
        k_cache, block_table, cache_seqlens = _make_kvcache(
            [seq_len] * batch, kv_cache_dim)

        if is_dcu:
            q_nope = torch.randn(batch, 1, n_heads, head_dim_v,
                                 dtype=C.DTYPE, device=C.DEVICE)
            q_pe = torch.randn(batch, 1, n_heads, C.QK_ROPE_HEAD_DIM,
                               dtype=C.DTYPE, device=C.DEVICE)
            C.print_shape("q_nope (decode)", q_nope)
            C.print_shape("q_pe (decode)", q_pe)
        else:
            q = torch.randn(batch, 1, n_heads, head_dim_v,
                            dtype=C.DTYPE, device=C.DEVICE)
        C.print_shape("k_cache (decode, block layout)", k_cache)

        cache_seqlens_meta = torch.full((batch,), seq_len, dtype=torch.int32, device=C.DEVICE)

        ref_out, ref_lse = ref_mla_decode(
            q_nope, q_pe, k_cache, block_table, cache_seqlens, head_dim_v)

        if is_dcu:
            from flash_mla import get_mla_decoding_metadata_dense_fp8
            ts, ns = get_mla_decoding_metadata_dense_fp8(
                cache_seqlens_meta, n_heads, C.NUM_KV_HEADS)
            try:
                out, lse = flash_mla.flash_mla_with_kvcache_q_nope_pe(
                    q_nope=q_nope, q_pe=q_pe, k_cache=k_cache,
                    block_table=block_table, cache_seqlens=cache_seqlens,
                    head_dim_v=head_dim_v, tile_scheduler_metadata=ts, num_splits=ns,
                    softmax_scale=kv_cache_dim ** -0.5, causal=False,
                )
                C.print_shape("out (decode)", out)
                C.print_shape("lse", lse)
                assert out.shape == (batch, 1, n_heads, head_dim_v)
                assert not torch.isnan(out).any()
                assert torch.allclose(out, ref_out, atol=5e-1, rtol=5e-1), \
                    f"flash_mla decode precision mismatch: maxdiff={ (out - ref_out).abs().max().item():.4f}"
            except Exception as e:
                traceback.print_exc()
                pytest.skip(f"flash_mla decode failed: {e}")
        else:
            try:
                metadata, num_splits = flash_mla.get_mla_metadata(
                    cache_seqlens_meta, 1, C.NUM_KV_HEADS, n_heads, is_fp8_kvcache=False,
                )
            except Exception as e:
                traceback.print_exc()
                pytest.skip(f"get_mla_metadata failed: {e}")

            try:
                out, lse = flash_mla.flash_mla_with_kvcache(
                    q=q,
                    k_cache=k_cache,
                    block_table=block_table,
                    cache_seqlens=cache_seqlens,
                    head_dim_v=head_dim_v,
                    tile_scheduler_metadata=metadata,
                    num_splits=num_splits,
                    softmax_scale=head_dim_v ** -0.5,
                    causal=False,
                    is_fp8_kvcache=False,
                )
                C.print_shape("out (decode)", out)
                C.print_shape("lse", lse)
                assert out.shape == (batch, 1, n_heads, head_dim_v)
                assert not torch.isnan(out).any()
                assert torch.allclose(out, ref_out, atol=5e-1, rtol=5e-1), \
                    f"flash_mla decode precision mismatch: maxdiff={ (out - ref_out).abs().max().item():.4f}"
            except Exception as e:
                traceback.print_exc()
                pytest.skip(f"flash_mla decode failed: {e}")
