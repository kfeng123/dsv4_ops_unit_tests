import pytest
import torch
import torch.nn.functional as F
from utils import model_config as C
from utils.test_helpers import make_ffn_input, quant_fp8_ref


pytestmark = [pytest.mark.ffn]


def ref_gate_up_down(x, gate_weight, up_weight, down_weight):
    gate = F.linear(x, gate_weight)
    up = F.linear(x, up_weight)
    hidden = F.silu(gate) * up
    out = F.linear(hidden, down_weight)
    return out


class TestDenseFFNGemm:

    @pytest.mark.parametrize("batch", [1, 4, 128])
    def test_bf16_gemm(self, batch):
        x = make_ffn_input(batch)
        gate_w = torch.randn(C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE,
                             dtype=C.DTYPE, device=C.DEVICE)
        up_w = torch.randn(C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE,
                           dtype=C.DTYPE, device=C.DEVICE)
        down_w = torch.randn(C.HIDDEN_SIZE, C.MOE_INTERMEDIATE_SIZE,
                             dtype=C.DTYPE, device=C.DEVICE)
        C.print_shape("x (input)", x)
        C.print_shape("gate_weight", gate_w)
        C.print_shape("up_weight", up_w)
        C.print_shape("down_weight", down_w)

        out = ref_gate_up_down(x, gate_w, up_w, down_w)

        C.print_shape("out (output)", out)
        assert out.shape == (batch, C.HIDDEN_SIZE)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("batch", [1, 64])
    def test_fp8_gemm(self, batch):
        x = make_ffn_input(batch)
        gate_w = torch.randn(C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE,
                             dtype=torch.float16, device=C.DEVICE)
        C.print_shape("x (input fp16)", x)

        x_q, x_s = quant_fp8_ref(x, C.FFN_GROUP_SIZE)
        w_q, w_s = quant_fp8_ref(gate_w.T.contiguous(), C.FFN_GROUP_SIZE)
        C.print_shape("x_q (fp8 input)", x_q)
        C.print_shape("x_s (scale)", x_s)

        out_ref = F.linear(x.float(), gate_w.float())
        xs = x_s.unsqueeze(-1)
        ws = w_s.unsqueeze(-1)
        x_g = x_q.float().view(*x_q.shape[:-1], -1, C.FFN_GROUP_SIZE)
        w_g = w_q.float().view(w_q.shape[0], -1, C.FFN_GROUP_SIZE)
        x_dq = (x_g * xs).reshape(x_q.shape)
        w_dq = (w_g * ws).reshape(w_q.shape)
        out_q = x_dq @ w_dq
        C.print_shape("out_q (fp8 gemm)", out_q)
        C.print_shape("out_ref (bf16 gemm)", out_ref)

        assert out_q.shape == out_ref.shape
        assert torch.allclose(out_q, out_ref, atol=15.0, rtol=0.15), \
            f"fp8 gemm precision mismatch: maxdiff={ (out_q - out_ref).abs().max().item():.4f}"

    def test_shared_expert_gemm(self):
        batch = 16
        x = torch.randn(batch, C.HIDDEN_SIZE, dtype=C.DTYPE, device=C.DEVICE)
        gate_up_w = torch.randn(2 * C.MOE_INTERMEDIATE_SIZE, C.HIDDEN_SIZE,
                                dtype=C.DTYPE, device=C.DEVICE)
        down_w = torch.randn(C.HIDDEN_SIZE, C.MOE_INTERMEDIATE_SIZE,
                             dtype=C.DTYPE, device=C.DEVICE)
        C.print_shape("x (shared expert input)", x)
        C.print_shape("gate_up_w (merged)", gate_up_w)

        gate_up = F.linear(x, gate_up_w)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        out = F.linear(hidden, down_w)
        C.print_shape("out (shared expert output)", out)
        assert out.shape == (batch, C.HIDDEN_SIZE)
