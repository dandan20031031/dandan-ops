# 基准与复现

运行库只读取 `dandan_ops/profiles/` 的离线路由；不会导入 benchmark，也不会运行时调优。
原始测量报告不再随仓库分发（已归档到项目外），本文件只保留结论表格和可重复的入口；
新报告默认写入忽略的 `build/benchmarks/`。历史报告中的 source hash 对应测量时的代码，
本文档整理不代表新的性能测量。

## 可重复使用的入口

```powershell
python -m benchmarks.bench_hgemm --help
python -m benchmarks.bench_grouped_gemm --experts 16 --n 1024 --k 1024
python -m benchmarks.bench_qwen3_gemm --config ../myvllm/models/Qwen3-0.6B/config.json
python scripts/select_gemm_routes.py build/benchmarks/bench_qwen3_gemm.json --output dandan_ops/profiles/qwen3_sm120_cu128.json
python -m benchmarks.bench_flash_inference --shapes 128x128 1x1024
python -m benchmarks.bench_flash_inference --D 256 --dtype bfloat16 --Hkv 4 --shapes 128x128 1x1024
python -m benchmarks.bench_attention_layouts --D 256 --dtype bfloat16
python -m benchmarks.bench_elementwise --shapes 1x1024 8x1024 32x4096
```

HGEMM 提供独立矩阵形状对照及共用计时函数；Qwen3 GEMM 按真实配置推导投影形状，用于离线校准。
Grouped GEMM benchmark 以预打包 BF16 输入，比较自定义 Grouped GEMM、逐专家 PyTorch Linear 和逐专家 CUDA GEMM。CUDA Graph 计时包含 tile 元数据生成。
结果按有效 FLOPs（`2 × sum(M_e) × N × K`）计算算子 MFU，分母为测试用时乘以 dense BF16
Tensor Core FP32 累加峰值。RTX 5080 的分母按附录 B 取 112.6 TFLOPS。
[NVIDIA RTX Blackwell 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)
输出同时报告相对逐专家 Linear 的速度比。可传入同配置的历史报告 `--baseline`，计算相对上一版的速度比。
MFU 的分子只统计有效行，tile 填充和调度开销计入实测用时。
只有设备、GPU 架构、PyTorch/CUDA、dtype、布局和精确形状匹配时才使用 profile。
应在目标机器重新校准后更新；不要把选择 PyTorch 路由写成自写 GEMM 超过 cuBLAS。

引擎侧的 Graph decode 基准随引擎仓库维护；本库不再包含对应的脚本或测量数据。

## 当前小算子与 Attention 结果

2026-10-25，RTX 5080/SM120、Windows、PyTorch 2.9.1+cu128、CUDA 12.8。
FP16 `[8,1024]`，11 轮打乱顺序、16 calls/Graph，GPU 中位数 μs：

| 算子 | 自写 CUDA | 未融合 PyTorch |
|---|---:|---:|
| RMSNorm | 2.13 | 9.71 |
| 残差 + RMSNorm | 2.51 | 10.64 |
| SiLU × Mul | 1.47 | 2.35 |

这是重复输入/warm cache 的 Graph GPU 时间；普通 eager 摊销 wall time 在 JSON 中单独记录。
计时包含正常输出和布局转换，排除 capture、校验、H2D、模型和调度。
这些实现复用引擎已有融合算法，不能将相对未融合 PyTorch 的倍率当作新的端到端收益。

Attention 的 B=1/Hq=16/Hkv=8/D=128、FP16 causal 对照，Graph GPU 中位数 μs：

| Q/K | 自写 CUDA | 自动 SDPA（math） | 强制 cuDNN |
|---|---:|---:|---:|
| 128/128 | 9.98 | 40.94 | 7.54 |
| 1/1024，start=1023 | 24.29 | 53.34 | 5.75 |

本机 Flash SDPA 未编译；cuDNN 在两组测试中更快，不能只用 math 基线宣称超过成熟 Attention 实现。
benchmark 在计时外用 profiler 确认自动后端、探测强制后端；可用替代路径分别验证和计时。
暂未仅凭这两组形状修改运行时 Attention 选路。

2026-10-26 的 Attention 扩展增加 D64/128/256、FP16/BF16、滑窗、softcap、packed prefill 和
直接分页 decode。新入口 `bench_attention_layouts` 对比 packed kernel 与逐序列 SDPA，以及
直接分页 kernel 与 gather 后 SDPA；后者包含 gather GPU 工作。以上旧 D128 数据保持历史含义，
不能作为新接口或完整模型的性能结论。新测量默认写入忽略的 `build/benchmarks/`，包含源码哈希。

## 2026-12-10 NCU 剖析与两轮内核优化

在 RTX 5080（SM120、84 SMs、PyTorch 2.9.1+cu128）上使用 Nsight Compute (`ncu --set basic`)
对全库 36 组代表算子进行硬件指标剖析后，完成了两轮纯内核优化（不改变公开接口、契约版本仍为 4，
全部 566 项 `pytest` 用例通过，含 `w4a16_gemm_mma` 的零容差 `atol=0, rtol=0` 对拍）：

1. **`sample` (greedy argmax)**：原实现 1 block/row（`[8, 151936]` 仅占 8/84 SM，DRAM 3.4%）。
   改为两阶段 Split-K + 16B 向量化加载，NCU 纯核耗时从 `218.66 μs` 降至 `11.13 μs`（**19.6×**），
   Graph 基准 `[8, 151936]` 从 `106.27 μs`（0.29×）降至 `4.62 μs`（**2.81× vs `torch.argmax`**）。
2. **`rope`**：原实现每次调用产生 2 次 `cos/sin` FP32 转换拷贝 + Q/K 两次独立 launch（共 4 kernel）。
   改为融合 Q+K 单 kernel（`rope_qk_vec4_kernel`）并原生支持 FP16/BF16 `cos/sin` 与 8B 向量化，
   Graph 基准从 `5.58 μs` 降至 `1.49 μs`（**11.41× vs PyTorch**）。
3. **Norm / Softmax 家族**：
   - `rms_norm` / `residual_rms_norm`（`fused_lowp.cuh`）：新增 16B `Vec8` 单遍寄存器缓存路径（`D≤4096`），
     Graph 基准分别由 `4.11/6.81 μs` 降至 `2.00/2.24 μs`。
   - `rms_norm_zero_centered` / `rms_norm_gated`（`fused_qwen36.cuh`）：将 16B 向量化覆盖从 `D≤2048`
     扩展到 `D≤4096` 及任意对齐大维度，并改用低精度寄存器缓存降低寄存器压力。
   - `layer_norm` / `softmax`（FP32）：改为 `float4` 单遍寄存器缓存 + warp shuffle 归约，
     Graph 基准分别由 `7.00/3.99 μs` 降至 `2.81/2.31 μs`，均反超 `F.layer_norm` / `torch.softmax`。
4. **W4A16 & Grouped W4A16**：
   - `load_tile_w4a16` 改为 16B `uint4` 写 SMEM 且 `group_size=128` 使用位移代替除法；
   - `w4a16_gemm_mma` 对小 `M≤64` 改用 `BM=16/32, BN=32`（翻倍 CTA 数、减半 SMEM、保持 K 累加顺序与 `hgemm` 比特级一致），
     `M=64` Graph 基准从 `111.98 μs` 降至 `24.93 μs`（**4.49×**）；
   - `w4a16_gemv_block` 与 `grouped_w4a16_gemv_kernel` 增加 16B 激活向量化加载并外提 `scale`/`zero` 运算，
     `grouped_gemm_w4a16`（`M/e=1`）从 `16.90 μs` 降至 `11.67 μs`（**1.45×**），`M/e=32` 降至 `30.82 μs`。
5. **MoE Combine & GDN Recurrent**：
   - `moe_combine` 增加 SMEM 缓存 `top_k` 路由表与 16B `Vec8` 向量化读写，从 `2.98 μs` 降至 `2.15 μs`。
   - `gdn_recurrent` 将 64 KB 状态矩阵移出动态共享内存并按 32 列切分（`grid=(B*Hv, D/32)`），提升小 batch decode 的 SM 占用率与网格并行度。

### 端到端收益（mini-engine / Qwen3.6-35B-A3B GPTQ-Int4）

在 RTX 5080、2,560 专家槽、冷缓存起跑、预热后两轮无插桩实测中（对比 2026-11-28 基线，输出 token 100% 一致）：
- **普通 Graph Decode (`decode_graph`)**：TPOT 从 `36.80 ms/tok` 降至 **`31.19 ms/tok`**（**-15.2%**，吞吐 +18.0%）；
- **MTP + Graph Decode (`decode_mtp_graph`)**：TPOT 从 `25.24 ms/tok` 降至 **`23.17 ms/tok`**（**-8.2%**，吞吐 +8.9%）。

## 验证范围

回归测试包含 CPU/reference、数值契约、未对齐/尾块、stream 和 CUDA Graph。
当前完整回归计数见 [README](../README.md#性能与验证)，Attention 专项测试和 sanitizer 范围见
[Attention 验证](ATTENTION.md#接入范围与复现)。
小型 Qwen3 FP16/BF16 prefill 和三步缓存 decode 的 logits 在容差内、argmax 一致。
GPU wheel 在独立安装目标及新进程中验证；复现命令见 [贡献说明](../CONTRIBUTING.md)。
可选引擎辅助函数优先检查分版本构建目录中的扩展，并核对当前 bindings 的导出接口；
接口缺失或 Python ABI 不兼容的旧二进制不会绑定到引擎。无兼容构建时明确报错，不触发 JIT。

小算子 memcheck 为 59 passed、0 errors；推理 racecheck 为 53 passed、0 errors、0 warnings。
包含梯度回退时，Compute Sanitizer 13.3 对 PyTorch 2.9.1/cu128 的
`layer_norm_grad_input_kernel_vectorized` 报告两条告警，与本库推理 kernel 分开记录。
原始日志已包含在清理前 ZIP 的 `build/` 中。

```powershell
compute-sanitizer --tool memcheck --error-exitcode 99 python -m pytest tests/test_elementwise.py -q -k "not cpu"
compute-sanitizer --tool racecheck --error-exitcode 99 python -m pytest tests/test_elementwise.py -q -k "not cpu and not autograd"
```
