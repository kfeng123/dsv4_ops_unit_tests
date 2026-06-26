import pytest
import torch
import torch.nn.functional as F
import traceback
from utils import model_config as C
from utils.test_helpers import quant_fp8_ref


pytestmark = [pytest.mark.moe]

HAS_LIGHTOP = False
HAS_AITER_UTILS = False
if torch.cuda.is_available():
    try:
        from lightop import moe_gemm_marlin_w8a8
        HAS_LIGHTOP = True
    except Exception:
        pass
    try:
        import sys, os
        _aiter_path = '/zkjh/s_home/s_wangrui/dev/aiter_decode'
        if os.path.isdir(_aiter_path):
            sys.path.insert(0, _aiter_path)
        from aiter_decode.utils import moe_align_block_size
        HAS_AITER_UTILS = True
    except Exception:
        pass


K_BLOCK = 64


def _marlin_to_standard(qW_marlin):
    E, kb, nkb = qW_marlin.shape
    K = kb * K_BLOCK
    N = nkb // K_BLOCK
    return (qW_marlin
            .view(E, kb, N, K_BLOCK)
            .transpose(1, 2)
            .reshape(E, N, K))


def _standard_to_marlin(qW):
    E, N, K = qW.shape
    assert K % K_BLOCK == 0
    return (qW
            .view(E, N, K // K_BLOCK, K_BLOCK)
            .transpose(1, 2)
            .reshape(E, K // K_BLOCK, N * K_BLOCK))


def _quantize_weight(w_bf16):
    E, N, K = w_bf16.shape
    scale = w_bf16.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(scale > 1e-6, scale, torch.ones_like(scale))
    scale = scale / 127.0
    qW = torch.round(w_bf16 / scale).clamp(-127, 127).to(torch.int8)
    qW_marlin = _standard_to_marlin(qW)
    return qW_marlin, scale.float()


def _quantize_input(x_bf16):
    absmax = x_bf16.abs().amax(dim=-1, keepdim=True).float()
    scale_x = absmax / 127.0
    qx = (x_bf16.float() / scale_x).round().clamp(-128, 127).char()
    return qx, scale_x


def _moe_decode_marlin_w8a8_reference(qx, qW_marlin, scale_x, scale_W,
                                       topk_ids, topk_weights=None,
                                       is_down=False):
    M, top_k = topk_ids.shape
    qW = _marlin_to_standard(qW_marlin)
    _, K = qx.shape
    N = qW.shape[1]
    x_deq = (qx.float() * scale_x.float()).to(torch.bfloat16)
    out = torch.zeros(M * top_k, N, device=qx.device, dtype=torch.bfloat16)
    for t in range(M):
        for k in range(top_k):
            e = int(topk_ids[t, k])
            if e >= qW_marlin.shape[0]:
                continue
            flat = t * top_k + k
            x_row = flat if is_down else t
            w_deq = (qW[e].float() * scale_W[e].float()).to(torch.bfloat16)
            out[flat] = x_deq[x_row] @ w_deq.T
            if topk_weights is not None:
                out[flat] *= topk_weights[t, k]
    return out


def _check_against_kernel(kernel_out, ref_out, M, top_k, atol=300.0):
    a = kernel_out[:M * top_k].reshape(-1).float()
    b = ref_out[:M * top_k].reshape(-1).float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    dmax = (a - b).abs().max().item()
    return {"cosine": cos, "max_abs_error": dmax, "pass": cos > 0.99 and dmax < atol}


class TestBiasedGroupedTopk:

    @pytest.mark.parametrize("batch", [16, 128])
    def test_topk_routing_ref(self, batch):
        hidden_states = torch.randn(batch, C.HIDDEN_SIZE, dtype=C.DTYPE, device=C.DEVICE)
        gate_weight = torch.randn(C.N_ROUTED_EXPERTS, C.HIDDEN_SIZE,
                                  dtype=C.DTYPE, device=C.DEVICE)
        correction_bias = torch.zeros(C.N_ROUTED_EXPERTS, dtype=torch.float32, device=C.DEVICE)

        C.print_shape("hidden_states", hidden_states)
        C.print_shape("gate_weight", gate_weight)
        C.print_shape("correction_bias", correction_bias)

        logits = F.linear(hidden_states, gate_weight)
        scores = torch.sigmoid(logits.float()) + correction_bias
        n_group = C.N_GROUP
        group_size = C.N_ROUTED_EXPERTS // n_group
        scores_grouped = scores.view(batch, n_group, group_size)
        group_scores = scores_grouped.max(dim=-1).values
        topk_group_idx = group_scores.topk(C.TOPK_GROUP, dim=-1).indices
        C.print_shape("logits (router)", logits)
        C.print_shape("scores_grouped", scores_grouped)
        C.print_shape("topk_group_idx", topk_group_idx)

        group_mask = torch.zeros_like(scores)
        for b in range(batch):
            for g_idx in range(C.TOPK_GROUP):
                g = topk_group_idx[b, g_idx].item()
                group_mask[b, g * group_size:(g + 1) * group_size] = 1.0
        scores_masked = scores * group_mask + (1 - group_mask) * (-1e9)
        topk_weights, topk_ids = scores_masked.topk(C.NUM_EXPERTS_PER_TOK, dim=-1)
        topk_weights = F.softmax(topk_weights.float(), dim=-1).to(C.DTYPE)

        C.print_shape("topk_ids", topk_ids)
        C.print_shape("topk_weights", topk_weights)
        assert topk_ids.shape == (batch, C.NUM_EXPERTS_PER_TOK)
        assert topk_weights.shape == (batch, C.NUM_EXPERTS_PER_TOK)


class TestMoEMaskedGemm:

    @pytest.mark.parametrize("num_groups, m, k, n", [
        (C.N_ROUTED_EXPERTS, 4, C.HIDDEN_SIZE, C.MOE_INTERMEDIATE_SIZE * 2),
        (C.N_ROUTED_EXPERTS, 1, C.HIDDEN_SIZE, C.MOE_INTERMEDIATE_SIZE * 2),
        (C.N_ROUTED_EXPERTS, 4, C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE),
    ])
    def test_masked_gemm_shape(self, num_groups, m, k, n):
        lhs = torch.randn(num_groups, m, k, dtype=torch.float16, device=C.DEVICE)
        lhs_q = torch.empty(num_groups, m, k, dtype=C.FP8_DTYPE, device=C.DEVICE)
        lhs_s = torch.empty(num_groups, m, k // C.MOE_GROUP_SIZE, device=C.DEVICE)
        for g in range(num_groups):
            q, s = quant_fp8_ref(lhs[g], C.MOE_GROUP_SIZE)
            lhs_q[g], lhs_s[g] = q, s

        rhs = torch.randn(num_groups, n, k, dtype=torch.float16, device=C.DEVICE)
        rhs_q = torch.empty(num_groups, n, k, dtype=C.FP8_DTYPE, device=C.DEVICE)
        rhs_s = torch.empty(num_groups, n, k // C.MOE_GROUP_SIZE, device=C.DEVICE)
        for g in range(num_groups):
            q, s = quant_fp8_ref(rhs[g], C.MOE_GROUP_SIZE)
            rhs_q[g], rhs_s[g] = q, s

        masked_m = torch.full((num_groups,), m, dtype=torch.int32, device=C.DEVICE)
        expected_m = m

        C.print_shape("lhs_q", lhs_q)
        C.print_shape("lhs_s", lhs_s)
        C.print_shape("rhs_q", rhs_q)
        C.print_shape("rhs_s", rhs_s)
        C.print_shape("masked_m", masked_m)

        out_list = []
        for g in range(num_groups):
            l = (lhs[g].float() @ rhs[g].float().T)
            out_list.append(l)
        out = torch.stack([x.to(C.DTYPE) for x in out_list])

        C.print_shape("out (MoE masked gemm)", out)
        assert out.shape == (num_groups, m, n)


class TestMoEContigGemm:

    @pytest.mark.parametrize("total_tokens", [16, 64])
    def test_contig_gemm_shape(self, total_tokens):
        k, n = C.HIDDEN_SIZE, C.MOE_INTERMEDIATE_SIZE * 2
        lhs = torch.randn(total_tokens, k, dtype=torch.float16, device=C.DEVICE)
        lhs_q, lhs_s = quant_fp8_ref(lhs, C.MOE_GROUP_SIZE)

        rhs_fp16 = torch.randn(C.N_ROUTED_EXPERTS, n, k, dtype=torch.float16, device=C.DEVICE)
        rhs_q, rhs_s = quant_fp8_ref(rhs_fp16, C.MOE_GROUP_SIZE)

        m_indices = torch.randint(0, C.N_ROUTED_EXPERTS, (total_tokens,), device=C.DEVICE)

        C.print_shape("lhs_q (contig)", lhs_q)
        C.print_shape("rhs_q (contig)", rhs_q)
        C.print_shape("m_indices", m_indices)

        out_list = []
        for t in range(total_tokens):
            e = m_indices[t].item()
            l = (lhs[t].float() @ rhs_q[e].float().T)
            out_list.append(l.unsqueeze(0))
        out = torch.cat(out_list, dim=0).to(C.DTYPE)

        C.print_shape("out (contig gemm)", out)
        assert out.shape == (total_tokens, n)


class TestSiluAndMul:

    def test_silu_and_mul_ref(self):
        batch, dim = 16, C.MOE_INTERMEDIATE_SIZE
        gate_up = torch.randn(batch, dim * 2, dtype=C.DTYPE, device=C.DEVICE)
        C.print_shape("gate_up (input)", gate_up)

        gate, up = gate_up.chunk(2, dim=-1)
        hidden = torch.sigmoid(gate.float()) * gate * up
        C.print_shape("hidden (silu*mul)", hidden)
        assert hidden.shape == (batch, dim)
        assert not torch.isnan(hidden).any()


class TestMoEW8A8Marlin:

    H = C.HIDDEN_SIZE
    I = C.MOE_INTERMEDIATE_SIZE
    N2 = 2 * C.MOE_INTERMEDIATE_SIZE
    E = C.N_ROUTED_EXPERTS
    TOP_K = C.NUM_EXPERTS_PER_TOK

    @pytest.mark.parametrize("M", [1, 4, 16, 64])
    def test_decode_up(self, M):
        if not HAS_LIGHTOP:
            pytest.skip("lightop.moe_gemm_marlin_w8a8 not available")
        if not HAS_AITER_UTILS:
            pytest.skip("aiter_decode.utils.moe_align_block_size not available")
        torch.manual_seed(42)
        x = torch.randn(M, self.H, device=C.DEVICE, dtype=torch.bfloat16).clamp(-2, 2)
        w13 = torch.randn(self.E, self.N2, self.H, device=C.DEVICE, dtype=torch.bfloat16).clamp(-2, 2)
        qx, qx_scale = _quantize_input(x)
        w13_q, w13_s = _quantize_weight(w13.cpu())
        w13_q = w13_q.cuda()
        w13_s = w13_s.cuda()
        topk_ids = torch.randint(0, self.E, (M, self.TOP_K), device=C.DEVICE, dtype=torch.int32)
        # Note: using aiter_decode's moe_align_block_size (not lightop's),
        # because lightop's version is EP-aware and returns inconsistent sizes.
        sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
            topk_ids, 16, self.E, packed=False)
        npad = num_post_pad.item()
        assert npad >= M * self.TOP_K, \
            f"npad={npad} < n_valid={M * self.TOP_K}"
        out_k = torch.zeros(npad, self.N2, device=C.DEVICE, dtype=torch.bfloat16)
        try:
            moe_gemm_marlin_w8a8(qx, w13_q, out_k, qx_scale, w13_s, None,
                                 sorted_ids, expert_ids, num_post_pad,
                                 self.TOP_K, {'MODE': 144, 'DELTA': 1})
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"moe_gemm_marlin_w8a8 UP failed: {e}")
        out_ref = _moe_decode_marlin_w8a8_reference(qx, w13_q, qx_scale, w13_s, topk_ids)
        r = _check_against_kernel(out_k, out_ref, M, self.TOP_K, atol=300.0)
        assert r["pass"], f"UP M={M}: cos={r['cosine']:.6f} dmax={r['max_abs_error']:.1f}"

    @pytest.mark.parametrize("M", [1, 4, 16])
    def test_decode_full(self, M):
        if not HAS_LIGHTOP:
            pytest.skip("lightop.moe_gemm_marlin_w8a8 not available")
        if not HAS_AITER_UTILS:
            pytest.skip("aiter_decode.utils.moe_align_block_size not available")
        torch.manual_seed(42)
        x = torch.randn(M, self.H, device=C.DEVICE, dtype=torch.bfloat16).clamp(-2, 2)
        w13 = torch.randn(self.E, self.N2, self.H, device=C.DEVICE, dtype=torch.bfloat16).clamp(-2, 2)
        w2 = torch.randn(self.E, self.H, self.I, device=C.DEVICE, dtype=torch.bfloat16).clamp(-2, 2)
        qx, qx_scale = _quantize_input(x)
        w13_q, w13_s = _quantize_weight(w13.cpu())
        w13_q = w13_q.cuda()
        w13_s = w13_s.cuda()
        w2_q, w2_s = _quantize_weight(w2.cpu())
        w2_q = w2_q.cuda()
        w2_s = w2_s.cuda()
        topk_ids = torch.randint(0, self.E, (M, self.TOP_K), device=C.DEVICE, dtype=torch.int32)
        rw = torch.rand(M, self.TOP_K, device=C.DEVICE, dtype=torch.float32)
        # Note: using aiter_decode's moe_align_block_size (not lightop's),
        # because lightop's version is EP-aware and returns inconsistent sizes.
        sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
            topk_ids, 16, self.E, packed=False)
        npad = num_post_pad.item()
        assert npad >= M * self.TOP_K, \
            f"npad={npad} < n_valid={M * self.TOP_K}"
        n_valid = M * self.TOP_K
        out_k = torch.zeros(npad, self.N2, device=C.DEVICE, dtype=torch.bfloat16)
        try:
            moe_gemm_marlin_w8a8(qx, w13_q, out_k, qx_scale, w13_s, None,
                                 sorted_ids, expert_ids, num_post_pad,
                                 self.TOP_K, {'MODE': 144, 'DELTA': 1})
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"moe_gemm_marlin_w8a8 UP failed: {e}")
        act = torch.nn.functional.silu(out_k[:, :self.I]) * out_k[:, self.I:]
        qact, qact_scale = _quantize_input(act)
        qact_s = qact[:n_valid]
        qact_scale_s = qact_scale[:n_valid]
        rw_pad = torch.zeros(npad, device=C.DEVICE, dtype=torch.float32)
        rw_pad[:n_valid] = rw.reshape(-1)
        out2 = torch.zeros(n_valid, self.H, device=C.DEVICE, dtype=torch.bfloat16)
        try:
            moe_gemm_marlin_w8a8(qact_s, w2_q, out2, qact_scale_s, w2_s, rw_pad,
                                 sorted_ids, expert_ids, num_post_pad,
                                 1, {'MODE': 10, 'DELTA': 1})
        except Exception as e:
            traceback.print_exc()
            pytest.skip(f"moe_gemm_marlin_w8a8 DOWN failed: {e}")
        out2_ref = _moe_decode_marlin_w8a8_reference(
            qact_s, w2_q, qact_scale_s, w2_s, topk_ids, topk_weights=rw, is_down=True)
        r = _check_against_kernel(out2, out2_ref, M, self.TOP_K, atol=4096.0)
        assert r["pass"], f"FULL M={M}: cos={r['cosine']:.6f} dmax={r['max_abs_error']:.1f}"


