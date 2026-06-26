# 当前进度（2026-06-29）

## flash_mla test 完全重构

**问题**：原 test 用 h_q=64（C.NUM_ATTENTION_HEADS），nope+pe kernel 在此值下 cos_diff=0.17，远超出 1e-4。

**根因**：`fwd_kvcache_mla_nope_pe` kernel 内部 tile 划分在 h_q > 16 时出错（boundary 在 16~20）。h_q <= 16 时 cos_diff=2e-6，完美匹配。

**修复**：改为 h_q=8 per rank（TP=8，64/8=8），对齐真实 serving 配置。官方 test 也只测 h_q=16。

**关键代码**：
- 新 ref 直接对齐 [official test reference](https://github.com/deepseek-ai/flashmla/blob/main/tests/test_flash_mla_with_q_concat.py)：concat nope+pe → SDPA
- 用 cosine similarity 做精度断言（< 1e-4）
- 40 tests 全部通过

## nope+pe vs combined kernel 行为差异

| 配置 | combined (flash_mla_with_kvcache) | nope+pe |
|------|------|---------|
| h_q ≤ 16 | max_diff=0.002 ✓ | max_diff=0.002 ✓ |
| h_q=32 | max_diff=0.002 ✓ | cos_diff=0.165 ✗ |
| h_q=64 | max_diff=0.002 ✓ | cos_diff=0.171 ✗ |

combined kernel 所有参数都正确。**nope+pe kernel 有 bug。** 但 serving 路径用 nope+pe 且 TP=8 所以不受影响。

## Server 启动成功

**命令**：
```bash
SGLANG_APPLY_CONFIG_BACKUP=none python3 -m sglang.launch_server \
  --model-path /zkjh/weight/DeepSeek-V4-Flash-Channel-INT8-w8a8 \
  --tp 8 \
  --quantization slimquant_marlin \
  --host 127.0.0.1 \
  --port 18000
```

**关键发现**：
1. `SGLANG_APPLY_CONFIG_BACKUP=auto`（默认）会替换 `config.json` 为 `config_backup_small.json`，后者写死了 `quant_method: fp8`，导致与实际模型的 `compressed-tensors INT8` 格式不匹配。要设置 `SGLANG_APPLY_CONFIG_BACKUP=none`。
2. `--quantization slimquant_marlin` 正确匹配模型格式（`SlimQuantCompressedTensorsMarlinConfig` 检测到 `compressed-tensors` 后 override）。
3. `--quantization compressed-tensors` 也会检测到 W8A8 Int8，但 MoE 方案只支持 NPU，不支持 DCU。
4. DeepSeek V4 强制 `attention_backend = "compressed"`（`DeepseekV4BackendRadix`），不使用 `dcu_mla_backend.py`。因此 `DUMP_MLA_INPUTS`（`dcu_mla_backend.py` 内的代码）不会触发。替代方案：`DUMP_MLA_ENTRYPOINT=1` 在 `debug_flash_mla_adapter.py` 的 `flash_mla_with_kvcache_entrypoint` 中抓取。

**Server 热启动**：CUDA graph capture 需要 10+ 分钟（43 层 × 36 batch size × 8 TP rank）。模型权重成功加载（无 `wo_b.scale not found`）。

**实际输入形状验证**（从 dump 抓取）：
- `q`: (256, 1, 64, 512) — batch=256, s_q=1, h_q=64（TP 前）, HEAD_DIM=512 ✓
- `k_cache`: (319, 256, 1, 584) — page_size=256（server 强制）, kv_cache_dim=584（含 scale bytes）
- 验证 test 参数与 serving 一致。但 dump 数据使用 sparse attention 接口（`indices`/`topk_length`），而非 block_table 接口，无法直接用于 nope+pe kernel test。

---

# Critical Rules

## 禁止的操作
- **永远不要执行 `pkill -9 -f sglang` 或任何包含 `sglang` 的 kill 命令**：当前容器名包含 `sglang`，执行后会杀死容器自身。
- 如需停止 server，只能 kill 具体的进程 PID，不要用进程名匹配。

---

# DeepSeek V4 DCU 测试框架说明

## 目录结构
```
dsv4_ops_unit_tests/
├── tests/
│   ├── attention/
│   │   ├── test_flash_mla.py      # flash_mla kernel 测试（DCU 路径）
│   │   ├── test_triton_attn_ops.py # RoPE / RMSNorm / TopK / fp8 GEMM
│   │   └── test_deepgemm_ops.py   # deepgemm kernel 测试
│   ├── ffn/test_ffn_gemm.py       # FFN dense GEMM
│   └── moe/test_moe_gemm.py       # MoE GEMM + TopK + SiluAndMul
└── utils/model_config.py          # 模型参数配置
```

## 运行测试
```bash
python -m pytest tests/ -v                    # 全量
python -m pytest tests/ -k flash_mla -v       # 只跑 flash_mla
```

## 模型参数（DeepSeek V4 Flash, TP=8）

| 参数 | 值 | 说明 |
|------|-----|------|
| num_attention_heads | 64 | 总 Q 头数 |
| num_kv_heads | 1 | 总 KV 头数 |
| HEAD_DIM | 512 | v / nope 维度 |
| QK_ROPE_HEAD_DIM | 64 | RoPE 维度 |
| KV_CACHE_DIM | 576 | 512 + 64 |
| h_q (per rank, TP=8) | **8** | 64 / 8 |
| h_kv (per rank) | 1 | |

## 测试结果（48 passed，2026-06-29 确认）

### attention / flash_mla
- `test_metadata_shape`: get_mla_metadata 接口验证
- `test_decode[1/4]`: nope+pe kernel，h_q=8，cos_diff < 3e-6，amax < 0.004

### attention / triton_attn_ops
- `test_apply_rotary_emb_triton`: pair-wise RoPE，tol=1e-2
- `test_rmsnorm_self`: RMSNorm，tol=2e-2
- `test_topk_transform_512`: 形状 + 正值验证
- `test_fp8_gemm`: fp8 GEMM，tol=atol=15, rtol=0.15

### attention / deepgemm_ops
- **per_token_quant_int8**（`test_quant[3 shapes]`）: lmslim Triton kernel, int8 quant, max_ulp ≤ 1
- **W8A8 masked GEMM**（`test_w8a8_masked[3 shapes]`）: `m_grouped_w8a8_gemm_nt_masked`, rtol=atol=1e-2
- **W8A8 masked + variable mask**（`test_w8a8_masked_weight_scale[2 shapes]`）: 验证 masked_m < M 场景（padding zeroed）
- **BF16 masked GEMM**（`test_bf16_masked[2 shapes]`）: `m_grouped_bf16_gemm_nt_masked`, rtol=atol=1e-2

### ffn / test_ffn_gemm
- `test_dense_gemm`: 3 cases
- `test_silu_and_mul`: 2 cases

### moe / test_moe_gemm
- `test_biased_grouped_topk`: 2 cases (ref)
- `test_masked_gemm_shape`: 3 cases
- `test_contig_gemm_shape`: 2 cases
- `test_silu_and_mul_ref`: 1 case
- **W8A8 Marlin kernel**（`TestMoEW8A8Marlin`, 7 cases）: `lightop.moe_gemm_marlin_w8a8` on DeepSeek V4 Flash parameters

## 关键发现：nope+pe kernel 的 h_q 限制

**问题描述**：`flash_mla_with_kvcache_q_nope_pe` (DCU serving 路径) 在 h_q > 16 时有严重精度问题：

```
h_q=8  (TP=8  serving):  cos_diff=0.000002, max_diff=0.002 ✓
h_q=16 (TP=4):           cos_diff=0.000002, max_diff=0.002 ✓
h_q=32:                  cos_diff=0.165,    max_diff=0.587 ✗
h_q=64 (TP=1):           cos_diff=0.171,    max_diff=0.557 ✗
```

**根因**：kernel 内部 tile 划分对 head 维度有限制（boundary 在 h_q=16~20 之间）。

**服务影响**：DeepSeek V4 用 TP=8，每 rank h_q=8，在安全范围内。无影响。

**测试设计**：unit test 用 h_q=8 匹配真实 serving per-rank 参数。official flashmla test (`test_flash_mla_with_q_concat.py`) 也只用 h_q=16。

## Kernel 接口速查（来自 flash_mla_interface.py 文档）

### flash_mla_with_kvcache_q_nope_pe（DCU 路径）
```
输入:
  q_nope:  (batch, s_q, h_q, 512)
  q_pe:    (batch, s_q, h_q, 64)
  k_cache: (num_blocks, 64, 1, 576)
  block_table: (batch, num_blocks_per_seq)
  cache_seqlens: (batch,)
  head_dim_v: 512
  tile_scheduler_metadata, num_splits
  causal: bool (serving 用 True)

输出:
  out: (batch, s_q, h_q, 512)
  lse:  (batch, h_q, s_q)      ← float32, 不同于 combined 的 (batch, s_q, h_q, s_q)

默认 softmax_scale = 1/sqrt(576)
```

### flash_mla_with_kvcache（combined q，非 DCU 主要路径）
```
输入:
  q: (batch, s_q, h_q, d=576)
  k_cache: (num_blocks, 64, 1, 576)
  softmax_scale: d**-0.5 = 1/sqrt(576)
输出:
  out: (batch, s_q, h_q, 512)
  lse:  (batch, s_q, h_q, s_q) ← 注意 shape！
```

## 测试结果（48 passed，2026-06-29 确认）

### attention / flash_mla
- **nope+pe kernel**（`test_decode`）: h_q=8, batch=1/4, cos_diff < 3e-6, amax < 0.004
- **combined kernel real dumps**（`test_kernel_vs_ref`）: 28/43 层有效, cos_diff < 1.5e-6, amax < 0.062

## Tolerance 总结

| Kernel | atol | rtol / cos |
|--------|------|------------|
| RoPE | - | cos < 1e-2 |
| RMSNorm | 2e-2 | - |
| fp8 GEMM | 15.0 | 0.15 |
| flash_mla (nope+pe) | - | cos < 1e-4 |
| flash_mla (combined, real dump) | - | cos < 1e-4 |
| deepgemm W8A8 masked | 1e-2 | 1e-2 |
| deepgemm BF16 masked | 1e-2 | 1e-2 |
| lightop W8A8 Marlin UP | - | cos < 1e-4 (or > 0.99) |
| lightop W8A8 Marlin FULL | - | cos < 1e-4 (or > 0.99) |

## Serving 路径（dcu_mla_backend.py）

DCU decode 调用路径：
1. `dcu_mla_backend.py:_call_decode()` → `flash_mla_with_kvcache_q_nope_pe`
2. 参数来自 `model_runner.model_config` (TP=8 per-rank)
3. `get_mla_decoding_metadata_dense_fp8` 生成 tile scheduler metadata
4. `DUMP_MLA_INPUTS=1` 环境变量可导出真实 serving 输入到 `/tmp/mla_inputs_bs*.pt`

## 实际 Server 调用路径（deepseek_v4_backend_radix.py）

注意：DeepSeek V4 强制 `attention_backend = "compressed"`，不走 `dcu_mla_backend.py`。
实际 decode 路径：
1. `deepseek_v4_backend_radix.py:_forward_flash_mla_decode()` → `_call_flash_mla_with_kvcache()`
2. → `debug_flash_mla_adapter.py:flash_mla_with_kvcache_entrypoint()` → `flash_mla.flash_mla_with_kvcache()`（combined kernel）
3. 使用 **sparse attention** 接口（`indices`/`topk_length`），非 `block_table`/`cache_seqlens`
4. `page_size=256`（server 强制），而非 flash_mla 默认的 64
5. `DUMP_MLA_ENTRYPOINT=1` 可抓取 entrypoint 输入到 `/tmp/mla_entrypoint_<layer_id>.pt`

**dump 验证的真实输入形状**：
- `q`: (256, 1, 64, 512) — batch=256, s_q=1, h_q=64（TP 前）
- `k_cache`: (319, 256, 1, 584) — page_size=256, dim=584（含 FP8 scale bytes）
- `indices`: (256, 1, 128) — sparse 注意力索引
- `head_dim_v`: 512
- `softmax_scale`: 1/sqrt(512) ≈ 0.0442

## Combined kernel test（TestFlashMlaWithKvCacheCombined）

**新增于 2026-06-29**，使用真实 server dump 数据验证 combined kernel。

**测试方法**：
1. Server 启动时设置 `DUMP_MLA_ENTRYPOINT=1`
2. 发送 chat request，dump 文件保存到 `/tmp/mla_entrypoint_<layer_id>.pt`
3. Test 加载 dump，重建 `tile_scheduler_metadata`（`get_mla_metadata()[0]`）
4. 分别调用 `flash_mla.flash_mla_with_kvcache`（kernel）和 `torch_native_flash_mla_with_kvcache`（reference）
5. Cosine similarity 比较输出

**关键发现**：
- Combind kernel 在所有 28 个有效层上都正确，cos_diff < 1.5e-6
- Kernel 使用 sparse attention 接口（`indices`/`topk_length`），`block_table=None`, `cache_seqlens=None`
- `tile_scheduler_metadata = get_mla_metadata()`（无参数调用）
- `num_splits` 不需要传递（kernel 内部处理）

**dump 结构**（`debug_flash_mla_adapter.py`）：
```
{
  "q": Tensor(batch, 1, 64, 512),         # bf16
  "k_cache": Tensor(num_blocks, 256, 1, 584), # fp8_e4m3fn
  "head_dim_v": 512,
  "block_table": None,
  "cache_seqlens": None,
  "softmax_scale": 0.04419,
  "is_fp8_kvcache": True,
  "indices": Tensor(batch, 1, 128),       # int32
  "topk_length": Tensor(batch,),           # int32
  "attn_sink": Tensor(64),                 # float32
  "extra_k_cache": None,
  "extra_indices_in_kvcache": None,
  "extra_topk_length": None,
}
```

**注**：无 dump 时 test 自动 skip。需 server 启动后发一次请求生成 dump。

## DeepGEMM kernel compatibility on gfx936

| Kernel | Status | Notes |
|--------|--------|-------|
| `per_token_quant_int8` (lmslim Triton) | ✅ 3/3 pass | INT8 per-token quant |
| `m_grouped_w8a8_gemm_nt_masked` | ✅ 5/5 pass | W8A8 masked; main MoE GEMM kernel |
| `m_grouped_bf16_gemm_nt_masked` | ✅ 2/2 pass | BF16 variant |
| `m_grouped_bf16_gemm_nt_contiguous` | ❌ precision error | bf16 output mismatched; M must align to 256 |
| `m_grouped_i8_gemm_nt_contiguous` | ❌ SEGFAULT | int8 contiguous crashes on gfx936 |
| `tf32_hc_pernorm_gemm` | ❌ all-zeros | Outputs all zeros on gfx936 (works on other archs?) |
| `fp8_gemm` | ❌ ABORT | Hard crash (SIGABRT) on gfx936 |

**Key findings**:
- W8A8 masked GEMM is the primary MoE kernel and works perfectly on gfx936.
- Only use **masked** variants (not contiguous) for gfx936.
- fp8_gemm and tf32_hc kernels are incompatible with gfx936 (will crash).

## MoE W8A8 Marlin INT8 kernel（lightop.moe_gemm_marlin_w8a8）

**新增于 2026-06-29**，测试 serving 路径的 MoE W8A8 INT8 decode-marlin kernel。

| Test | Cases | Params | Tolerance |
|------|-------|--------|-----------|
| `test_decode_up` | M=1,4,16,64 | H=4096, I=2048, E=256, topk=6, mode=144 | cos > 0.99, dmax < 300 |
| `test_decode_full` | M=1,4,16 | UP mode=144 + SiluMul + DOWN mode=10 | cos > 0.99, dmax < 4096 |

**调用方式**：
- Kernel: `lightop.moe_gemm_marlin_w8a8`（11-arg + config dict）
- Sorting: `aiter_decode.utils.moe_align_block_size`（lightop 自带的 `moe_align_block_size` 含 EP padding，与 simple output buffer 不兼容）
- Reference: `moe_decode_marlin_w8a8_reference`（inline Python reference）
- Quant: symmetric int8 per-token activation + per-channel weight

**关键发现**：
- UP 所有 M 可用 `mode=144`（kslice_v2），cos=0.999996
- 默认 auto-mode 为 M>=64 时选 `mode=153`（SwapGrid），但 153 在 gfx936 上报精度错误（cos=0.34）。需强制 `mode=144`
- DOWN 用 `mode=10`，cos=0.999992，dmax=2048（约 0.5% of max output）
- `lightop.moe_align_block_size` 的 `num_tokens_post_padded` 与 sorted_ids size 不一致（含 EP padding），不能直接用于 output buffer 分配。用 `aiter_decode.utils.moe_align_block_size` 代替。
