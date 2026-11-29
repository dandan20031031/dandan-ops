# dandan_ops

[![CPU tests](https://github.com/dandan20031031/dandan-ops/actions/workflows/tests.yml/badge.svg)](https://github.com/dandan20031031/dandan-ops/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向模型推理的 PyTorch CUDA 算子库，提供 BF16/FP16 GEMM、INT4 W4A16、
MoE、GQA Attention、Gated DeltaNet（GDN）和融合小算子。公开接口提供显式后端选择，
数值约定和基准复现入口随源码维护。

本库是我的推理引擎 **mini-engine（myvllm）** 的计算算子后端，已用于 Qwen3-0.6B
和 Qwen3.6-35B-A3B GPTQ INT4 的文本推理。引擎通过 `mini_engine/ops.py` 接入本库，
调用 GEMM、归一化、RoPE、Attention 和采样，并在 Qwen3.6 路径调用 W4A16、MoE 和
Gated DeltaNet 算子。模型前向编排、请求调度、KV 页管理及写入、专家权重搬运和 CUDA Graph
由引擎负责。参见 [mini-engine 仓库](https://github.com/dandan20031031/myvllm-mini-engine)
与 [算子契约](https://github.com/dandan20031031/myvllm-mini-engine/blob/main/reports/OPERATOR_CONTRACT.md)。

**当前实机验证：RTX 5080 / SM120，Windows，Python 3.13.9，PyTorch 2.9.1+cu128，
CUDA Toolkit 12.8，Visual Studio 2022 MSVC 14.44。** Linux 和其他 GPU 尚未实机验证。
自定义 CUDA 路径面向 forward inference；支持条件以各 API 为准。

[查看算子性能表与对比图](#性能与验证)

## 功能

| 功能 | 实现与边界 |
|---|---|
| BF16/FP16 GEMM | `mma.sync` / `ldmatrix` / `cp.async`，尾块屏蔽；原生 Linear `[N,K]` 权重布局 |
| TMA GEMM | TMA + mbarrier 流水线，FP32 累加、按输入 dtype 写回；当前验证 SM120 |
| MoE | BF16 Grouped GEMM、SwiGLU 专家 FFN、top-k 路由及归一化、token 重排与 FP32 加权汇总 |
| Attention | FP16/BF16、D64/128/256、GQA，支持 dense、packed prefill 和分页 KV decode，以及 causal、滑窗和 softcap |
| DSA / sparse MLA | DSA indexer、sparse MLA prefill 与 decode |
| Norm / Softmax | FP16/BF16/FP32 RMSNorm，FP32 LayerNorm/Softmax；梯度需求回退 PyTorch |
| 融合小算子 | FP16/BF16 残差 + RMSNorm、SiLU × Mul；Qwen3.6 zero-centered/gated RMSNorm、sigmoid × Mul；明确舍入约定，不修改输入 |
| 数据算子 | `embedding`、`residual_add`、`rope`（split-half，支持 partial rotary 与位置偏移） |
| 采样 | GPU 内 `sample`（greedy，可进 CUDA Graph）；temperature/top-k/top-p 走 PyTorch 参考 |
| INT4 W4A16 | BF16 激活、INT4 权重，支持 `QuantizedLinear`、GPTQ 转换和按专家缓存 slot 间接寻址的 Grouped GEMM |
| GDN | BF16 因果卷积、recurrent decode 和 chunked prefill，原地更新卷积与 FP32 recurrent state |
| 能力查询 | `capabilities()` 返回 JSON，当前扩展契约版本为 4 |
| 后端选择 | `auto` 与显式后端，49 条 FP16 GEMM 离线路由匹配设备、工具链版本和精确形状 |

分页 Attention decode 直接读取物理 KV 页，页的分配、写入和请求归属由引擎负责。
变长 prefill 使用 packed 布局。接口形状和 Graph metadata 更新约定见 [Attention 接入说明](docs/ATTENTION.md)。
Qwen3.6 的模型生成与连续批处理验证记录见 [引擎验证与性能](https://github.com/dandan20031031/myvllm-mini-engine#验证与性能)。

## 安装

```bash
git clone https://github.com/dandan20031031/dandan-ops.git
cd dandan-ops
```

扩展在安装时编译，import 不触发 JIT。
PyTorch 的 CUDA 版本需与本地 Toolkit 匹配；当前验证组合为 cu128 / CUDA 12.8。
从旧版本源码更新后需要重新编译扩展，以匹配契约版本 4。

### Windows / RTX 5080

安装 Python、CUDA Toolkit 12.8 和 VS2022 C++ Build Tools 后，在 PowerShell 中运行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
$env:CUDA_HOME = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$env:TORCH_CUDA_ARCH_LIST = '12.0'
python -m pip install -e '.[dev]' --no-build-isolation
python -m pytest -q
```

`setup.py` 会初始化 VS2022 x64 环境。可用 `DANDAN_CUDA_HOME` 指定 Toolkit，
用 `DANDAN_CUDA_DRIVER_LIB` 指定包含 `cuda.lib` 的目录；默认会查找已安装 Toolkit。
构建时可用 `TORCH_CUDA_ARCH_LIST` 指定目标，例如 `8.0;9.0;12.0`。
现有 TMA 后端的运行时范围仍为 SM120；不同架构的构建和实机验证见 [架构扩展](docs/DEVELOPMENT.md#架构扩展)。
已有本地 myvllm 工具链时，也可运行 `scripts/build_for_myvllm.ps1 -EngineRoot ../myvllm`。

### CPU / reference 开发

无需 CUDA 扩展即可使用 CPU fallback。在装好 PyTorch、setuptools、wheel 后：

```bash
DANDAN_BUILD_CUDA=0 python -m pip install -e '.[dev]' --no-build-isolation
python -m pytest -q
```

PowerShell 使用 `$env:DANDAN_BUILD_CUDA='0'` 设置同一开关。GPU 专项测试会跳过。
CPU CI 不代表 CUDA 构建或性能已经跨平台验证。

## 使用

```python
import torch
import dandan_ops as ops

device = 'cuda' if torch.cuda.is_available() else 'cpu'
x = torch.randn(8, 1024, device=device, dtype=torch.bfloat16)
weight = torch.randn(2048, 1024, device=device, dtype=torch.bfloat16)

# Linear 原生布局：x=[M,K]，weight=[N,K]，输出=[M,N]。
y = ops.gemm(x, weight, weight_transposed=True, backend='auto')
print(ops.gemm_execution_info(x, weight, weight_transposed=True))

```

```python
# Grouped GEMM 输入按专家连续存放。这里每个专家处理 4 行。
expert_weight = torch.randn(2, 2048, 1024, device=device, dtype=x.dtype)
offsets = torch.tensor([0, 4, 8], device=device, dtype=torch.int32)
grouped = ops.grouped_gemm(x, expert_weight, offsets)

# BF16 SwiGLU MoE，接收上游 top-k 专家 ID 和路由权重。
gate_up = torch.randn(2, 1024, 1024, device=device, dtype=x.dtype)
down = torch.randn(2, 1024, 512, device=device, dtype=x.dtype)
ids = torch.tensor([[0, 1]] * x.shape[0], device=device)
scores = torch.full(ids.shape, 0.5, device=device)
moe_output = ops.moe_ffn(x, gate_up, down, ids, scores)
```

```python
q = torch.randn(1, 16, 128, 128, device='cuda', dtype=torch.bfloat16)
k = torch.randn(1, 8, 128, 128, device='cuda', dtype=torch.bfloat16)
v = torch.randn_like(k)
out = ops.flash_attention(q, k, v, causal=True, backend='auto')

# suffix/decode 的绝对起点：query i 可见 key <= query_start+i。
decode = ops.flash_attention(q[:, :, :1].contiguous(), k, v,
                             causal=True, query_start=127)
```

`auto` 按支持条件和匹配的离线 profile 选择；显式 `cuda` 遇到不支持的输入会报错。
性能表不匹配当前 GPU/PyTorch/CUDA 时不会套用旧设备的路由。
各 API 的 shape、dtype、stride、scale 和 fallback 规则见 [完整技术说明](docs/DEVELOPMENT.md)。

Norm/Softmax 和融合小算子支持同样的 `auto/cuda/torch` 后端选择：

```python
weight = torch.ones(x.shape[-1], device=x.device, dtype=x.dtype)
print(ops.elementwise_execution_info("rms_norm", x, weight))
normalized, summed = ops.residual_rms_norm(x, torch.zeros_like(x), weight)
activated = ops.silu_and_mul(normalized, summed)
```

低精度 RMSNorm 用 FP32 归约，LayerNorm 使用中心化方差，需梯度时回退 PyTorch。
执行信息会说明后端、回退原因及输入复制；Attention 通过 `flash_attention_execution_info`
查询。数值、空输入、布局和发布验证约定见 [小算子接口](docs/DEVELOPMENT.md#normsoftmax-与融合小算子)。

### W4A16 与 GDN

- `w4a16_gemm` 使用 BF16 激活和打包的 INT4 权重。CUDA 对 M≤8 使用 GEMV，
  对 8<M≤256 使用融合反量化与 MMA，更大的 M 分块反量化后调用 BF16 GEMM。
  `from_gptq` 转换常规分组 GPTQ 权重，当前范围为无 activation reorder 的布局。
- `moe_router_topk` 提供专家 ID 和归一化权重，`moe_permute` 和 `moe_combine` 负责 token 重排和输出汇总。
  `grouped_gemm_w4a16` 读取 GPU 常驻权重 slot，调用方负责专家权重的搬运和缓存管理。
- `GDNState` 分配 BF16 卷积状态与 FP32 recurrent state。
  `gdn_conv_update` 和 `gdn_recurrent` 原地更新 decode 状态，CUDA 测试覆盖 Graph replay。
  `gdn_causal_conv` 支持 packed 变长卷积，`gdn_chunk_prefill` 通过 PyTorch 张量运算和矩阵乘更新 recurrent state。
  后者的 packed 路径在主机端读取序列边界，需要在 CUDA Graph 外运行。

## 性能与验证

以下为 2026-11-29 在 Windows / RTX 5080（SM120）、PyTorch 2.9.1+cu128 上的实测，CUDA 算子源码为提交 d4a0d17。
测量期间 GPU 还有其他负载，延迟会随系统负载波动。
表格覆盖公开计算算子的代表形状，也列出 INT4 权重转换的耗时。能力查询、独立校验接口、plan 构建和
状态初始化在计时范围之外。

![RTX 5080 算子性能对照，1× 为基准，数值越大表示相对各自对照越快](docs/assets/operator-performance.png)

Graph 表记录 CUDA event 测得的单次调用时间，重复使用相同输入，每次 replay 执行 16 次调用，
取 21 轮的中位数。计时涵盖算子内的 GPU 工作。输入和 metadata 准备、Graph capture、Python
调度及模型生成在计时范围之外。加速比为 **对照耗时 ÷ 算子耗时**。W4A16 的 BF16 对照使用预先
反量化的权重，分页 Attention 的对照计入 KV gather。— 表示仅测量表中给定的执行路径。

### GEMM、W4A16 与 MoE

| 算子 | 输入与执行路径 | 耗时（μs） | 对照 | 对照（μs） | 加速比 |
|---|---|---:|---|---:|---:|
| `gemm` | M/N/K=128/2048/2048, BF16, cp.async | 43.28 | F.linear | 22.27 | 0.51× |
| `gemm` | M/N/K=128/2048/2048, BF16, TMA | 29.08 | F.linear | 22.32 | 0.77× |
| `w4a16_gemm` | M/N/K=1/1024/2048, BF16, g=128, GEMV | 3.47 | BF16 Linear（预反量化） | 5.25 | 1.52× |
| `w4a16_gemm` | M/N/K=2/1024/2048, BF16, g=128, GEMV | 4.75 | BF16 Linear（预反量化） | 8.98 | 1.89× |
| `w4a16_gemm` | M/N/K=64/1024/2048, BF16, g=128, 融合 MMA | 111.98 | BF16 Linear（预反量化） | 10.14 | 0.09× |
| `w4a16_gemm` | M/N/K=512/1024/2048, BF16, g=128, 反量化 + GEMM | 104.92 | BF16 Linear（预反量化） | 32.28 | 0.31× |
| `QuantizedLinear` | M/N/K=1/1024/2048, BF16, g=128, 无 bias | 3.46 | BF16 Linear（预反量化） | 5.27 | 1.52× |
| `grouped_gemm` | E=16, M/e=16, N/K=1024/1024, BF16 | 16.74 | 逐专家 F.linear | 187.43 | 11.20× |
| `grouped_gemm_w4a16` | E=16, M/e=1, N/K=1024/1024, BF16, g=128 | 16.90 | 逐专家 BF16 Linear（预反量化） | 156.34 | 9.25× |
| `grouped_gemm_w4a16` | E=16, M/e=32, N/K=1024/1024, BF16, g=128 | 1353.79 | 逐专家 BF16 Linear（预反量化） | 203.84 | 0.15× |
| `moe_router_topk` | T=128, E=256, top-k=8, FP32 | 7.22 | PyTorch softmax + top-k | 13.44 | 1.86× |
| `moe_permute` | T=64, E=16, top-k=8, K=1024, BF16 | 4.49 | PyTorch 稳定排序 | 47.03 | 10.48× |
| `moe_combine` | T=64, E=16, top-k=8, K=1024, BF16 | 2.98 | PyTorch gather + 加权求和 | 12.35 | 4.15× |
| `moe_ffn` | T=64, E=16, top-k=8, K=1024, BF16, H=512 | 51.64 | PyTorch 重排 + 逐专家 Linear | 570.12 | 11.04× |

### Attention、DSA 与 sparse MLA

| 算子 | 输入与执行路径 | 耗时（μs） | 对照 | 对照（μs） | 加速比 |
|---|---|---:|---|---:|---:|
| `flash_attention` | B=1, Hq/Hkv=16/4, D=128, Q/K=128/128, BF16 | 9.07 | cuDNN SDPA | 5.53 | 0.61× |
| `flash_attention` | B=1, Hq/Hkv=16/4, D=128, Q/K=1/1024, BF16 | 25.33 | cuDNN SDPA | 5.21 | 0.21× |
| `flash_attention_varlen` | Hq/Hkv=16/4, D=256, Q=(1,17,129), K=(17,65,257), BF16 | 28.95 | 逐序列 math SDPA | 191.46 | 6.61× |
| `paged_attention` | B=3, Hq/Hkv=16/4, D=256, K=(512,4096,8192), page=16, BF16 | 73.20 | 分页 gather + 逐序列 math SDPA | 2272.05 | 31.04× |
| `dsa_indexer` | B=1, Q/K=1/4096, H=64, D=128, top-k=2048, BF16，BMM + CUDA 评分归约 + top-k | 41.20 | — | — | — |
| `sparse_mla_prefill` | B=1, Q/K=16/4096, H=128, D=576, top-k=2048, BF16 | 425.52 | Gather + BF16 BMM | 536.31 | 1.26× |
| `sparse_mla_decode` | B=1, Q/K=1/4096, H=128, D=576, top-k=2048, page=16, BF16 | 23.67 | Gather + BF16 BMM | 39.30 | 1.66× |

### Norm、融合、数据与采样

| 算子 | 输入与执行路径 | 耗时（μs） | 对照 | 对照（μs） | 加速比 |
|---|---|---:|---|---:|---:|
| `softmax` | `[32,4096]` FP32 | 3.99 | torch.softmax | 2.73 | 0.69× |
| `rms_norm` | `[32,4096]` BF16 | 4.11 | PyTorch 参考 | 15.09 | 3.67× |
| `layer_norm` | `[32,4096]` FP32 | 7.00 | F.layer_norm | 5.63 | 0.80× |
| `batch_norm_infer` | `[32,4096]` FP32 | 3.81 | PyTorch 逐元素乘加 | 2.91 | 0.76× |
| `residual_rms_norm` | `[32,4096]` BF16 | 6.81 | PyTorch 参考 | 15.97 | 2.34× |
| `silu_and_mul` | `[32,4096]` BF16 | 1.65 | PyTorch 参考 | 2.56 | 1.55× |
| `rms_norm_zero_centered` | `[32,4096]` BF16 | 2.44 | PyTorch 参考 | 17.00 | 6.96× |
| `residual_rms_norm_zero_centered` | `[32,4096]` BF16 | 4.82 | PyTorch 参考 | 17.82 | 3.70× |
| `rms_norm_gated` | `[32,4096]` BF16 | 4.87 | PyTorch 参考 | 22.02 | 4.52× |
| `sigmoid_mul` | `[32,4096]` BF16 | 1.77 | PyTorch 参考 | 2.65 | 1.49× |
| `residual_add` | `[32,4096]` BF16 | 1.50 | torch.add | 1.39 | 0.93× |
| `embedding` | `[32768,2048]`, 32 IDs, BF16 | 2.31 | F.embedding | 2.31 | 1.00× |
| `rope` | T=32, Hq/Hkv=16/8, D=128, BF16 | 5.58 | PyTorch 参考 | 17.39 | 3.12× |
| `sample` | `[8,151936]` FP32, greedy | 106.27 | torch.argmax | 31.10 | 0.29× |
| `sample` | `[8,151936]` FP32, temperature=0.8, top-k=50，PyTorch | 273.73 | — | — | — |

### Gated DeltaNet

| 算子 | 输入与执行路径 | 耗时（μs） | 对照 | 对照（μs） | 加速比 |
|---|---|---:|---|---:|---:|
| `gdn_conv_update` | B=4, C=8192, kernel=4, BF16 | 1.99 | PyTorch 单步卷积 | 8.31 | 4.17× |
| `gdn_causal_conv` | T=(96,160), C=8192, kernel=4, BF16 | 19.85 | 逐序列 F.conv1d | 107.01 | 5.39× |
| `gdn_recurrent` | B=4, Hk/Hv=16/32, D=128, BF16 + FP32 状态 | 20.97 | PyTorch recurrent | 78.33 | 3.73× |
| `gdn_chunk_prefill` | B=1, T=128, Hk/Hv=16/32, D=128, chunk=64, BF16 + FP32 状态，PyTorch / cuBLAS | 343.36 | — | — | — |

### Eager 同步耗时

每次调用后同步 GPU，取 21 次墙钟时间的中位数，包含 Python 调度和该路径内的同步。

| 算子 | 输入与执行路径 | 耗时（μs） |
|---|---|---:|
| `pack_int4` | `[1024,2048]` uint8 | 429.90 |
| `unpack_int4` | `[1024,256]` int32 | 213.60 |
| `dequantize_int4` | N/K=1024/2048, g=128, 输出 FP32 | 3441.10 |
| `from_gptq` | N/K=1024/2048, g=128, FP16 scales | 1140.00 |
| `gdn_chunk_prefill` | T=(64,64), Hk/Hv=16/32, D=128, chunk=64, BF16 + FP32 状态，packed，PyTorch / cuBLAS | 3005.00 |

### 复现与回归

```powershell
python -m benchmarks.bench_operator_overview
python -m pytest -q
```

基准明细写入 `build/benchmarks/operator_overview.json`，更多用例见 [基准与复现](docs/BENCHMARKS.md)。
运行时后端路由表位于 `dandan_ops/profiles/`。

本次 Windows / RTX 5080 全量回归为 **565 passed，无 skipped**，包含扩展文件发现测试。
Attention 测试与 sanitizer 验证范围见 [接入说明](docs/ATTENTION.md)。
已有 CUDA 测试覆盖尾块、未对齐输入、非默认 stream、CUDA Graph、数值契约、KV 隔离和异常恢复，
以及 Norm/Softmax 数值回归、梯度回退和 FP16/BF16 融合。
小型 Qwen3 prefill 与三步缓存 decode 也在覆盖范围内。构建和 wheel 验证命令见 [贡献说明](CONTRIBUTING.md)。

## 文件保留原则

`dandan_ops/`、`include/`、安装配置和许可证是功能与构建所需文件。
`tests/` 是长期回归测试，负责防止后续修改重新引入数值、Graph 和内存边界问题；
`benchmarks/` 与 `scripts/` 用于校准和复现，运行库不导入它们。
源码安装包不包含测试、benchmark、历史报告或开发文档。

新测量默认输出到忽略的 `build/benchmarks/`。`build/`、缓存、编译临时文件和日志
可在进程退出后清理；本机正在使用的 `dandan_ops/_C` 扩展应保留，删除后需重新编译。
旧测量、旧文档和清理前的构建产物已保存在项目外的本地 ZIP 归档中。

## 后续接入

算子库后续计划包括分页 KV 写入接口、分页多 query prefill 和设备端非 greedy 采样。
已有算子契约和接入边界见 [开发说明](docs/DEVELOPMENT.md#常用算子补充评估)。

## 项目结构

```text
dandan-ops/
├── dandan_ops/              Python 运行库
│   ├── csrc/                扩展入口和各算子族的 device launcher
│   ├── profiles/            运行时后端路由表
│   ├── functional.py        函数接口
│   ├── attention/           dense / packed / paged / MLA attention
│   │   ├── api.py           公开入口
│   │   ├── spec.py          输入校验与后端路由
│   │   ├── plan.py          varlen / paged metadata plan
│   │   ├── reference.py     SDPA 与 MLA 参考实现
│   │   └── indexer.py       DSA indexer 与 sparse MLA
│   ├── elementwise.py       Norm、Softmax 与融合小算子
│   ├── data.py              embedding / residual_add / rope
│   ├── sampling.py          greedy 采样与参考实现
│   ├── quantization.py      INT4 打包与校验
│   ├── quantized_linear.py  W4A16 Linear 与参考实现
│   ├── gdn.py               GDN decode、prefill 与状态
│   ├── capabilities.py      能力查询 JSON
│   └── moe.py               Grouped GEMM、路由与 MoE FFN
├── include/dandan_ops/      CUDA kernel 实现
│   ├── arch/                架构原语（mma / cp.async / TMA / mbarrier）
│   ├── detail/              共用数值约定
│   ├── elementwise/kernel/  逐元素与逐行算子（含 embedding / rope）
│   ├── sampling/kernel/     归约算子（argmax）
│   └── attention/ gemm/ moe/ gdn/  其余算子族
├── benchmarks/              benchmark 脚本（报告写入忽略的 build/benchmarks/）
├── tests/                   数值、边界与 Graph 测试
├── scripts/                 构建、路由选择、wheel 验证
├── docs/                    接口约定与基准说明
├── AGENTS.md                架构开发规则（改代码前必读）
├── .github/workflows/       CI
├── setup.py
├── pyproject.toml
└── LICENSE
```

从仓库根目录通过 `python -m benchmarks.bench_qwen3_gemm ...` 运行基准；
各入口见 [基准说明](docs/BENCHMARKS.md)。
新增算子、新增架构、测试与构建规则见 [AGENTS.md](AGENTS.md)（同时保留
[架构扩展](docs/DEVELOPMENT.md#架构扩展) 的层表说明）。

欢迎带上 GPU、PyTorch/CUDA 版本、shape、后端与最小复现提交 Issue 或 Pull Request。
贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证与来源

[MIT License](LICENSE)。kernel 源自作者的 CUDA 实验并适配为独立库；来源文件、依赖和
未分发内容见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
