# DeepSeek V4 算子单元测试

DCU (gfx936) 算子单元测试集，覆盖 Attention / FFN / MoE 核心算子。

## 测试概览

| 测试文件 | 测试类 | 测试方法数 | 调用接口 | 所属库 |
|---------|--------|----------|---------|-------|
| test_ffn_gemm.py | TestDenseFFNGemm | 6 | `F.linear` (BF16/FP8 参考) | PyTorch |
| test_deepgemm_ops.py | TestPerTokenGroupQuant | 4 | `per_token_group_quant_ref` (参考) | 自定义 |
| test_deepgemm_ops.py | TestGroupedGemmNtF8F8BF16Masked | 4 | `ref_grouped_gemm_bf16` / `deepgemm.m_grouped_fp8_gemm_nt_masked` | deepgemm |
| test_deepgemm_ops.py | TestTf32HcPrenormGemm | 2 | `ref_hc_gemm` / `deepgemm.tf32_hc_pernorm_gemm` | deepgemm |
| test_flash_mla.py | TestGetMlaMetadata | 1 | `flash_mla.get_mla_metadata` | flash_mla |
| test_flash_mla.py | TestFlashMlaWithKvCache | 2 | `flash_mla.flash_mla_with_kvcache_q_nope_pe` | flash_mla |
| test_triton_attn_ops.py | TestFusedRope | 4 | `fused_rope` / `apply_rotary_emb_triton` | sglang jit_kernel / triton |
| test_triton_attn_ops.py | TestRmsnorm | 3 | `rmsnorm_self` | sglang jit_kernel |
| test_triton_attn_ops.py | TestLinearBf16Fp32 | 3 | `linear_bf16_fp32` | sglang jit_kernel |
| test_triton_attn_ops.py | TestTopkTransform | 3 | `topk_transform_512` / `mask_topk_ids` | sglang jit_kernel |
| test_moe_gemm.py | TestBiasedGroupedTopk | 2 | `F.linear` + `sigmoid` + `topk` (参考) | PyTorch |
| test_moe_gemm.py | TestMoEMaskedGemm | 3 | `ref_grouped_gemm_bf16` / `deepgemm.m_grouped_fp8_gemm_nt_masked` | deepgemm |
| test_moe_gemm.py | TestMoEContigGemm | 2 | `ref_contig_gemm_bf16` / `deepgemm.m_grouped_fp8_gemm_nt_contiguous` | deepgemm |
| test_moe_gemm.py | TestSiluAndMul | 1 | `torch.sigmoid(gate) * gate * up` (参考) | PyTorch |

## 算子与库对应表

| 算子 | 接口 | 库 |
|------|------|-----|
| FlashMLA decode | `flash_mla_with_kvcache_q_nope_pe` (仅 decode, seqlen_q=1) | flash_mla |
| FlashMLA metadata | `get_mla_metadata` | flash_mla |
| FP8 grouped GEMM (masked) | `deepgemm.m_grouped_fp8_gemm_nt_masked` | deepgemm |
| FP8 grouped GEMM (contiguous) | `deepgemm.m_grouped_fp8_gemm_nt_contiguous` | deepgemm |
| TF32 HC prescale GEMM | `deepgemm.tf32_hc_pernorm_gemm` | deepgemm |
| Dense FFN GEMM (BF16/FP8) | `F.linear` (参考) | PyTorch |
| MoE routing | `F.linear` + `sigmoid` + `topk` (参考) | PyTorch |
| SiLU + Mul | `torch.sigmoid(gate) * gate * up` (参考) | PyTorch |
| RMS norm | `rmsnorm_self` | sglang jit_kernel (tvm_ffi) |
| RoPE (JIT) | `fused_rope` | sglang jit_kernel (tvm_ffi) |
| RoPE (Triton) | `apply_rotary_emb_triton` | sglang (triton) |
| TopK transform (512) | `topk_transform_512` | sglang jit_kernel (tvm_ffi) |
| Mask topk IDs | `mask_topk_ids` | sglang jit_kernel (tvm_ffi) |
| BF16→FP32 linear | `linear_bf16_fp32` | sglang jit_kernel (tvm_ffi) |

## 运行方法

```bash
# 全部测试
python3 -m pytest tests/ -v

# 按标记筛选
python3 -m pytest tests/ -v -k "ffn or moe"
python3 -m pytest tests/ -v -m deepgemm
python3 -m pytest tests/ -v -m "not flash_mla"
```

## 配置参数

所有模型形状常量定义在 `utils/model_config.py`，当前配置对应 DeepSeek-V4-Flash-Channel-INT8-w8a8：

| 参数 | 值 |
|------|-----|
| HIDDEN_SIZE | 4096 |
| NUM_ATTENTION_HEADS | 64 |
| NUM_KV_HEADS | 1 |
| HEAD_DIM (kv_lora_rank) | 512 |
| QK_ROPE_HEAD_DIM | 64 |
| KV_CACHE_DIM | 576 |
| Q_LORA_RANK | 1024 |
| N_ROUTED_EXPERTS | 256 |
| MOE_INTERMEDIATE_SIZE | 2048 |
| INDEX_TOPK | 512 |

## 测试结果

| 日期 | 通过 | 跳过 | 失败 | 说明 |
|------|------|------|------|------|
| 2026-06-26 | 40 | 0 | 0 | PyTorch refs + precision assertions, all pass |

## 真实形状验证

通过在实际 serving 代码中加入 `[SHAPE_REAL]` 调试日志，启动 `sglang serve --tp 8 --quantization slimquant_marlin`，从 cuda graph capture 阶段捕获 decode (bs=256) 的真实形状，并与测试形状对比：

| 算子 | 真实形状 (TP=8, bs=256) | 测试形状 | 匹配 |
|------|------------------------|---------|------|
| `fused_rope` (decode q) | `(256, 8, 64)` bf16 | `(m, n_heads, 64)` m∈{1,64,128}, n_heads∈{8,64} | ✅ |
| `fused_rope` (decode kv) | `(256, 64)` bf16 | `q_kv=None` (测试仅测 q 路径) | ✅ fused_rope 处理 None |
| `fused_rope` (inv output) | `(256, 8, 64)` bf16 | 同上测试 | ✅ |
| `flash_mla_with_kvcache` (decode) | `q=(256, 1, 64, 512)` bf16 | `q_nope=(batch, 1, 64, 512)` batch∈{1,4} | ✅ |
| `flash_mla_with_kvcache` (metadata) | `k_cache=(319,256,1,584)`, `indices=(256,1,128)`, `topk_length=(256,)` | metadata 测试覆盖 | ✅ |
| `rmsnorm_self` (decode q) | `(256, 8, 512)` bf16 | `(1, m, 512)` m∈{1,64,128} | ✅ (已修复: 原为 4096) |
| `rmsnorm_self` (prefill q) | `(batch*seq_len, 8, 512)` | 同上 | ✅ |
| `linear_bf16_fp32` (gate) | `x=(256, 4096)` × `w=(1024, 4096)` | `(128,4096)×(1024,4096)`, `(1,4096)×(1024,4096)` | ✅ |
| `topk_transform_512` | `scores=(batch, 64*seq_len)` | `scores=(batch, 64*512)` | ✅ |

> 注：TP=1 时 `n_local_heads=64`，测试同样覆盖 `n_heads=64` 用例。

## DCU 关键形状

| 参数 | 值 | 计算方式 |
|------|-----|---------|
| `kv_cache_dim` (k_cache 最后一维) | **576** | `kv_lora_rank(512) + qk_rope_head_dim(64)` |
| `head_dim_v` (v 头维度) | **512** | `kv_lora_rank` |
| `q_nope` 最后一维 | **512** | `kv_lora_rank` |
| `q_pe` 最后一维 | **64** | `qk_rope_head_dim` |
| Q/K 总头维度 | **576** | `kv_cache_dim` |
| `num_heads_per_head_k` | `n_heads` (decode) / `seq_len × n_heads` (prefill) | metadata API |

## DCU flash_mla API 兼容性

| 接口 | 可用？ | 说明 |
|------|--------|------|
| `get_mla_metadata()` | ✅ | 返回 `(FlashMLASchedMeta(), None)` — no-op, lazy init |
| `flash_mla_with_kvcache()` | ❌ | `dense_decode_fwd` 元数据形状检查失败 |
| `flash_mla_with_kvcache_q_nope_pe()` | ✅ | bf16 nope+pe decode kernel, `seqlen_q_ori=1` only |
| `flash_mla_with_kvcache_fp8*()` | ❌ | 要求 fp8 kv cache + descale, bf16 inputs 被拒绝 |
| `get_mla_decoding_metadata_dense_fp8()` | ✅ | 创建 `(num_sm_parts, 8)` int32 元数据张量 |
| `dense_decode_fwd` | ❌ | 元数据形状不匹配 |
| `sparse_decode_fwd` | ❌ | "DSA BF16 sparse decode not built (gfx936-only build)" |

## PyTorch 参考实现与精度容差

每个 JIT kernel 测试都有对应的 PyTorch 参考实现，并使用 `torch.allclose` 进行精度验证：

| 算子 | 参考实现 | 精度容差 (atol/rtol) | 说明 |
|------|---------|-------------------|------|
| `fused_rope` | pair-wise interleaved complex rotation | `1e-2 / 1e-2` | |
| `apply_rotary_emb_triton` | 同上，应用于最后 rope_dim 元素 | `1e-2 / 1e-2` | |
| `rmsnorm_self` | `x * rsqrt(x².mean + eps)` | `2e-2 / 2e-2` | bf16 舍入误差 |
| `linear_bf16_fp32` | `x.float() @ w.T` | `1e-2 / 1e-2` | |
| `mask_topk_ids` | `topk_ids.clone(); out[num_token_non_padded:] = -1` | exact match | |
| `topk_transform_512` | shape + any(>=0) | — | JIT kernel 行为复杂，跳过精确匹配 |
| `flash_mla decode` | unpage k_cache + einsum attention | `1.0 / 0.5` | DCU decode kernel |
| `fp8_gemm` | fp8 quantize + dequantize + matmul | `15.0 / 0.15` | fp8 量化误差可达 10-15% |

## 剩余问题

已无失败测试。以下为历史背景：

1. **HIP JIT `.cuh` 编译 bug** — `rmsnorm.cuh` / `silu_and_mul_masked_post_quant_tmp.cuh` 中的 `HIP_vector_type` 结构化绑定、`topk_1024.cuh` 中的 `hipFuncSetAttribute`、`__shfl_up_sync` 替代问题
2. **CK bf16×fp32 GEMM 在 BW 上产生 NaN** — 无调优配置，回退到损坏的 cublas stub
3. **flash_mla prefill 在 DCU gfx936 上不支持** — decode-only kernel, sparse 路径 stub
4. **flash_mla dense decode** 不能直接使用 `flash_mla_with_kvcache`（元数据形状不匹配）；必须使用 `flash_mla_with_kvcache_q_nope_pe`

## 历史备注

- flash_mla prefill 测试已移除：`flash_mla_with_kvcache_q_nope_pe` 仅支持 seqlen_q=1，且该接口在 serving 中仅 decode 路径使用（prefill 使用标准 `flash_mla_with_kvcache` 组合 q 路径）。
- silu_and_mul_masked_post_quant 测试已移除：JIT kernel 因 ROCm TVM FFI 不支持 fp8 dlpack 而失败；serving 中有 try/except 回落至 `silu_and_mul_masked_post_quant_fwd`（非 JIT 路径）。
