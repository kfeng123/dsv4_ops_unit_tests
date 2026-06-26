import pytest
import torch
from utils import model_config as C
from utils.test_helpers import quant_fp8_ref


pytestmark = [pytest.mark.deepgemm]

quant_group_size = C.ATTENTION_GROUP_SIZE


def per_token_group_quant_ref(x, group_size=quant_group_size):
    orig_shape = x.shape
    k = orig_shape[-1]
    num_groups = k // group_size
    x_view = x.view(*orig_shape[:-1], num_groups, group_size)
    abs_max = x_view.abs().amax(dim=-1, keepdim=True)
    scale = abs_max / 448.0
    scale = scale.clamp(min=1e-12)
    x_q = (x_view / scale).to(C.FP8_DTYPE)
    x_q = x_q.reshape(orig_shape)
    scale = scale.squeeze(-1)
    return x_q, scale


class TestPerTokenGroupQuant:

    @pytest.mark.parametrize("n_heads, m", [(64, 1), (64, 128), (8, 256)])
    def test_quant_shape(self, n_heads, m):
        k_dim = C.HEAD_DIM
        x = torch.randn(n_heads, m, k_dim, dtype=torch.float16, device=C.DEVICE)
        C.print_shape("x (input)", x)

        x_q, x_s = per_token_group_quant_ref(x)
        C.print_shape("x_q (fp8 quantized)", x_q)
        C.print_shape("x_s (scale)", x_s)

        assert x_q.shape == (n_heads, m, k_dim)
        assert x_q.dtype == C.FP8_DTYPE
        assert x_s.shape == (n_heads, m, k_dim // quant_group_size)

    def test_quant_varlen(self):
        n_heads, m, k_dim = 4, 8, C.HEAD_DIM
        x = torch.randn(n_heads, m, k_dim, dtype=torch.float16, device=C.DEVICE)
        masked_m = torch.tensor([2, 4, 6, 8], device=C.DEVICE)
        x_q, x_s = per_token_group_quant_ref(x)
        C.print_shape("x_q (varlen quantized)", x_q)
        C.print_shape("masked_m (tokens per group)", masked_m)
        assert x_q.shape == (n_heads, m, k_dim)


class TestGroupedGemmNtF8F8BF16Masked:

    def ref_grouped_gemm_bf16(self, lhs_q, lhs_s, rhs_q, rhs_s, masked_m):
        num_groups = lhs_q.shape[0]
        out_list = []
        k = lhs_q.shape[-1]
        gs = k // lhs_s.shape[-1]
        for g in range(num_groups):
            mm = masked_m[g].item()
            l_s = lhs_q[g, :mm].float().view(mm, -1, gs)
            l_sc = lhs_s[g, :mm].float().unsqueeze(-1)
            l_dq = (l_s * l_sc).reshape(mm, k)
            r_s = rhs_q[g].float().view(rhs_q.shape[-2], -1, gs)
            r_sc = rhs_s[g].float().unsqueeze(-1)
            r_dq = (r_s * r_sc).reshape(rhs_q.shape[-2], k)
            out_list.append(l_dq @ r_dq.T)
        return torch.stack([x.to(C.DTYPE) for x in out_list])

    @pytest.mark.parametrize("num_groups, m, k, n", [
        (64, 128, C.Q_LORA_RANK, C.HEAD_DIM),
        (64, 1, C.Q_LORA_RANK, C.HEAD_DIM),
        (8, 128, C.HIDDEN_SIZE // 8, C.O_LORA_RANK),
        (8, 1, C.HIDDEN_SIZE // 8, C.O_LORA_RANK),
    ])
    def test_masked_gemm_shapes(self, num_groups, m, k, n):
        lhs_fp16 = torch.randn(num_groups, m, k, dtype=torch.float16, device=C.DEVICE)
        lhs_q, lhs_s = quant_fp8_ref(lhs_fp16, quant_group_size)
        rhs_fp16 = torch.randn(num_groups, n, k, dtype=torch.float16, device=C.DEVICE)
        rhs_q, rhs_s = quant_fp8_ref(rhs_fp16, quant_group_size)
        masked_m = torch.full((num_groups,), m, dtype=torch.int32, device=C.DEVICE)
        expected_m = m

        C.print_shape("lhs_q", lhs_q)
        C.print_shape("lhs_s", lhs_s)
        C.print_shape("rhs_q", rhs_q)
        C.print_shape("rhs_s", rhs_s)
        C.print_shape("masked_m", masked_m)

        out = self.ref_grouped_gemm_bf16(lhs_q, lhs_s, rhs_q, rhs_s, masked_m)

        C.print_shape("out (grouped gemm result)", out)
        assert out.shape == (num_groups, m, n)
        assert not torch.isnan(out).any()


class TestTf32HcPrenormGemm:

    @pytest.mark.parametrize("batch", [1, 64])
    def test_hc_gemm(self, batch):
        x = torch.randn(batch, C.HIDDEN_SIZE, dtype=torch.float32, device=C.DEVICE)
        hc_weight = torch.randn(C.HC_DIM, C.HIDDEN_SIZE, dtype=torch.float32, device=C.DEVICE)
        sqr_sum = torch.ones(batch, C.HC_DIM, dtype=torch.float32, device=C.DEVICE)

        C.print_shape("x (HC input)", x)
        C.print_shape("hc_weight", hc_weight)

        out = x @ hc_weight.T

        C.print_shape("out (HC result)", out)
        assert out.shape == (batch, C.HC_DIM)
