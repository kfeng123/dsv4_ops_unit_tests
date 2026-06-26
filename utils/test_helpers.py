import torch
from . import model_config as C


def make_ffn_input(batch, hidden_size=C.HIDDEN_SIZE, dtype=C.DTYPE, device=C.DEVICE):
    return torch.randn(batch, hidden_size, dtype=dtype, device=device)


def quant_fp8_ref(x, group_size=128):
    x = x.float()
    m = x.shape[-1] // group_size
    x_reshaped = x.view(*x.shape[:-1], m, group_size)
    abs_max = x_reshaped.abs().amax(dim=-1, keepdim=True)
    scale = abs_max / 448.0
    scale = scale.clamp(min=1e-12)
    x_q = (x_reshaped / scale).to(C.FP8_DTYPE)
    x_q = x_q.reshape(*x.shape)
    scale = scale.squeeze(-1)
    return x_q, scale
