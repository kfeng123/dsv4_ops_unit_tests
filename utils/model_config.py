import torch

HIDDEN_SIZE = 4096
NUM_ATTENTION_HEADS = 64
NUM_KV_HEADS = 1
HEAD_DIM = 512
QK_ROPE_HEAD_DIM = 64
KV_CACHE_DIM = HEAD_DIM + QK_ROPE_HEAD_DIM  # 576
Q_LORA_RANK = 1024
O_LORA_RANK = 1024
O_GROUPS = 8
N_ROUTED_EXPERTS = 256
N_SHARED_EXPERTS = 1
NUM_EXPERTS_PER_TOK = 6
MOE_INTERMEDIATE_SIZE = 2048
N_GROUP = 8
TOPK_GROUP = 8
HC_MULT = 4
HC_DIM = HC_MULT * HIDDEN_SIZE
INDEX_N_HEADS = 64
INDEX_HEAD_DIM = 128
INDEX_TOPK = 512
SLIDING_WINDOW = 128
VOCAB_SIZE = 129280

ATTENTION_GROUP_SIZE = 128
MOE_GROUP_SIZE = 128
FFN_GROUP_SIZE = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
FP8_DTYPE = torch.float8_e4m3fn

HAS_DEEPGEMM = False
HAS_DEEPGEMM_KERNEL = False
HAS_SGLANG_JIT = False
HAS_FLASH_MLA = False

try:
    import deepgemm
    HAS_DEEPGEMM = True
    if torch.cuda.is_available():
        try:
            a = torch.zeros(1, 128, dtype=torch.float16, device="cuda")
            b = torch.zeros(1, 128, dtype=torch.float16, device="cuda")
            a_q = a.to(torch.float8_e4m3fn)
            b_q = b.to(torch.float8_e4m3fn)
            out = torch.zeros(1, 1, dtype=torch.bfloat16, device="cuda")
            deepgemm.fp8_gemm((a_q, torch.tensor(1.0, device="cuda")),
                              (b_q, torch.tensor(1.0, device="cuda")), out)
            HAS_DEEPGEMM_KERNEL = True
        except Exception:
            HAS_DEEPGEMM_KERNEL = False
except ImportError:
    pass

try:
    import flash_mla
    HAS_FLASH_MLA = True
except ImportError:
    pass

try:
    from sglang.jit_kernel.deepseek_v4 import fused_rope
    HAS_SGLANG_JIT = True
except ImportError:
    pass

def print_shape(name, tensor):
    print(f"  [SHAPE] {name}: {tuple(tensor.shape)}")
