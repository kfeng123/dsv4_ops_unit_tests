import pytest
import torch
import torch.nn.functional as F
from utils import model_config as C
from utils.test_helpers import quant_fp8_ref


pytestmark = [pytest.mark.moe]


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


