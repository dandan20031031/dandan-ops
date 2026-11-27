# 接口与实现约定

架构开发规则（分层、算子归属、契约版本、测试矩阵）集中在 [AGENTS.md](../AGENTS.md)；
本文件保留逐模块的 API、数值与接入细节。

当前安装方法和验证环境见 [README](../README.md)，性能数据与复现命令集中在
[基准说明](BENCHMARKS.md)。本文件保留当前 API、数值与接入约定；逐轮实验日志已归档。

## 架构扩展

原生代码按算子族分为 `gemm`、`attention`、`elementwise`、`sampling`、`moe` 和 `gdn`，并共用两个跨族层。分层参考
[CUTLASS 3.x 的 Device 和 Kernel 接口](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/gemm_api_3x.md)。

| 层 | 位置 | 职责 |
|---|---|---|
| Python API 和分发 | `dandan_ops/functional.py`、`attention/`、`elementwise.py`、`data.py`、`sampling.py`、`moe.py`、`quantization.py` | 根据 dtype、shape、设备和后端请求选择路径。GEMM 通过 `_dispatch.py` 读取与设备及工具链匹配的离线路由；attention 的校验与路由集中在 `attention/spec.py`。 |
| Device launcher | `dandan_ops/csrc/<算子族>/device/` | 注册 PyTorch 算子、校验输入，并在当前 CUDA stream 上启动 kernel。 |
| Kernel | `include/dandan_ops/<算子族>/kernel/` | CUDA 线程映射、访存、同步、计算和写回。tile 形状、线程数和动态共享内存由 kernel 头内的配置结构体（`Sm80Tile`、`Sm120TmaGemm`）统一给出，launcher 只读取这些常量，不再手算或用宏。 |
| 架构原语 | `include/dandan_ops/arch/` | ldmatrix、`mma.sync`、swizzle、cp.async、mbarrier、TMA 和 tensor map 描述符的唯一落点。`arch.h` 的 `DANDAN_ARCH_HAS_SM90_TMA` 是唯一判断指令可用性的地方，kernel 内部不再测试 `__CUDA_ARCH__`。 |
| 数值约定 | `include/dandan_ops/detail/numeric.h` | FP32 到 FP16/BF16 的舍入、`as_float` 和寄存器内打包，避免各族各写一份转换。 |

例如，BF16/FP16 GEMM 的通用 launcher 在 `gemm/device/hgemm.cu`，其
`sm80_mma_pipeline.cuh` 以 SM80 为最低目标并复用 `arch/mma_sm80.cuh`。现有 SM120 TMA 路径由
`gemm/device/hgemm_sm120.cu` 和 `sm120_tma_mma.cuh` 组成，后者的 TMA 描述符与 mbarrier 分别来自
`arch/copy_sm120.cuh` 和 `arch/barrier.h`。kernel 头之间不互相 include：新增实现只依赖
`arch/` 与 `detail/`，不会把某个算子族变成另一个族的依赖。

给 H20 新增 WGMMA 时，在 `arch/` 增加 `mma_sm90.cuh` 承载 WGMMA/TMA 原语，在 GEMM 家族增加
`sm90_wgmma.cuh` 的配置与 kernel body，再由 launcher 实例化并加入 `setup.py` 的编译单元。
WGMMA 需要 `sm_90a` 编译目标，普通 `9.0` 目标适用于现有通用 kernel 的构建。
先用现有正确性用例及同卡基准验证，再将适用形状加入自动分发。

## 常用算子补充评估

2026-11-25 按「作为 myvllm 的 layer 后端」重新评估。引擎侧契约名、签名和
`CONTRACT_VERSION` 由 `mini_engine/ops.py` 维护，本库按现有分层提供实现：

| 状态 | 算子 | 说明 |
|---|---|---|
| 已提供 | `embedding`、`residual_add`、`rope` | 见下节契约；rope 为 split-half，支持 partial rotary |
| 已提供 | `sample`（greedy） | GPU 内两阶段 argmax，可进 CUDA Graph；temperature/top-k/top-p 走 PyTorch 参考 |
| 已提供 | `pack_int4`、`from_gptq`、`QuantizedLinear` | 支持 BF16 激活的 W4A16 CUDA 路径和反量化参考 |
| 已提供 | Qwen3.6 MoE / GDN | top-k 路由、token 重排与汇总、专家 slot W4A16、GDN decode 配合原地状态更新，以及 chunked prefill |
| 待实现 | `kv_write_paged` / `kv_write_slots` / `kv_write_batch` | 分页 KV 写入，布局 `[pages, block_size, kv_heads, head_dim]`；引擎已校验 slot 唯一性 |
| 待实现 | `attention_prefill_paged` | packed query 直接读分页历史（chunked/suffix prefill），metadata 为 int64 |
| 待实现 | temperature/top-k/top-p 采样 | 需要 device RNG 状态才能进图，否则只能在图外调用 |

本轮不再把“新算子”塞进已有族的 if 链：保持形状的算子进 `elementwise` 族
（`include/dandan_ops/elementwise/kernel/`），按行归约的算子进新的 `sampling` 族
（`include/dandan_ops/sampling/kernel/`），量化格式留在 `quantization.py` 与后续的
`QuantizedLinear` 内，避免跨族依赖。

## 数据、采样与量化契约

- `embedding(weight, ids)`：`weight=[rows, dim]` FP16/BF16/FP32，`ids` int32/int64，
  输出 `[tokens, dim]`。越界 id 在设备端断言，不做 D2H 校验。
- `residual_add(x, residual)`：shape 与 dtype 必须一致，支持 FP16/BF16/FP32。
- `rope(q, k, cos, sin, rotary_dim=None)`：q/k 为 `[tokens, heads, head_dim]`，
  `cos/sin` 为 `[tokens, rotary_dim/2]`（FP32 表，CUDA 路径每次调用转换一次）。
  split-half 布局；`rotary_dim < head_dim` 时未旋转区逐位复制；返回新张量。
- `sample(logits, temperature=0, top_k=0, top_p=1)`：CUDA 只做 greedy，并列取最小下标、
  NaN 优先，返回 int64 且留在 GPU；其余参数走 PyTorch 参考。
- `pack_int4` / `QuantizedLinear`：每 8 个连续 K 打包进一个 int32（低 nibble 在前），
  每组一个 scale/zero，`zero=8` 表示对称。BF16 CUDA 支持 `QuantizedLinear(…, backend="cuda")`。
- `capabilities()` 返回 JSON 能力表；新增或变更接口时把
  `include/dandan_ops/version.h` 的 `kContractVersion` 加一。扩展加载时用
  `dandan_ops_contract_version()` 校验，当前值为 4。

对照成熟推理库：[FlashInfer RoPE](https://docs.flashinfer.ai/api/rope.html)、
[sampling](https://docs.flashinfer.ai/api/sampling.html)、[norm](https://docs.flashinfer.ai/api/norm.html)。
每个补充项独立验证后再接入模型，分别报告单算子与真实 decode 结果。
沿用现有模块和测试目录，不为每个小功能新建文档或发布脚本。

## 普通 GEMM：复用原 HGEMM

```python
import torch
import dandan_ops as ops

x = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

# 推荐 Linear 权重布局：weight=[N,K]，无需每次转置/拷贝
out = ops.gemm(x, weight, weight_transposed=True)
# 标准矩阵接口：b=[K,N]；自定义后端可能需要一次布局转换
out = ops.gemm(x, weight.t())

# 显式对照
v8 = ops.gemm(x, weight, weight_transposed=True, backend="cuda")
v10 = ops.gemm(x, weight, weight_transposed=True, backend="tma")
reference = ops.gemm(x, weight, weight_transposed=True, backend="torch")
```

返回 `[M,N]`，dtype 与输入一致。`weight_transposed=True` 指传入 B 的转置，即 Linear 原生的 `[N,K]` 存储。
`backend="auto"`：CPU/其他 dtype/需要 autograd 时回退 PyTorch。CUDA 低精度推理优先匹配同 dtype 的离线性能表。
匹配条件包括 GPU 型号、SM、PyTorch/CUDA 版本、精确 M/N/K，以及连续 `[M,K]` / `[N,K]` 布局。
匹配时可选择 PyTorch/cuBLAS、V8 或 TMA；未命中时保留原有规则：SM120 且
`M%128=0, N%64=0, K%64=0` 选 V10 TMA，其余选 V8 衍生流水线。
显式 `cuda/tma` 不支持当前配置时会报错，不静默换后端。

```python
print(ops.gemm_execution_info(x, weight, weight_transposed=True))
# implementation: torch / cuda / tma；reason 会说明离线 profile 或默认规则。
```

- V8 衍生版保留原 128B swizzle、ldmatrix fragment 映射、mma.sync.m16n8k16、
  FP32 累加和两级 cp.async。新增尾块屏蔽和 BF16/FP16 epilogue；`M<=32` 时 warp 沿 N 方向划分，
  改善 decode/小 prefill 的利用率。原版大 tile 是 128×64×64。
- V10 从原 `hgemm_v10_tma.cu` 提取，保留 TMA、mbarrier、L2 superblock 和 FP32 累加，
  现在 epilogue 直接按输入 dtype 写回，去掉完整 FP32 输出缓冲区和独立转换 kernel。
- 当前没有 split-K、bias/activation epilogue 融合，也没有承诺超过 cuBLAS。

## Inference Attention

提供 dense Attention、packed 变长 prefill，以及直接读取分页 KV 的单 token decode。
三条自研 CUDA 路径支持 FP16/BF16、D64/D128/D256、GQA、causal、滑动窗口与 logit softcap，
使用 FP32 累加；需梯度或不支持的输入由 `auto` 回退 PyTorch，严格 `cuda` 报错。

- `flash_attention(q,k,v,...)`：dense `[B,H,N,D]`，保留原有 `query_start` 调用兼容。
- `flash_attention_varlen(q,k,v,plan,...)`：packed `[total_tokens,H,D]`，prepare CPU 长度与起点。
- `paged_attention(q,k_cache,v_cache,plan,...)`：Q 为 `[B,Hq,D]`，cache 为 `[pages,page_size,Hkv,D]`。
- `window_size=W` 含当前 token 和 W−1 个历史 token，限 causal；`softcap=c` 在 mask/softmax 前
  对缩放 logits 做 `c*tanh(logits/c)`。默认 `None` 关闭相应选项。
- 对应 `*_execution_info` 提供后端、回退原因和输入复制情况。

Plan 在 capture 外校验 CPU metadata，forward 只检查 shape/版本，不扫描 GPU 数据或 D2H 同步。
分页 plan 支持固定地址的 `update()` 和 Graph replay；空请求输出零，缓存只读。
KV 写入、分配、所有权和 stream 顺序由引擎负责。尚未实现分页多 query prefill 或 MLA，
也未替换 myvllm 当前模型路径；dense/packed 的可用性不等于整模型支持。

完整 shape、数值契约、调用示例、Graph 生命周期和接入边界见 [Attention 接口](ATTENTION.md)。

## BF16 Grouped GEMM 与 MoE FFN

`grouped_gemm(x, weight, expert_offsets)` 使用 BF16 `x[T,K]`、`weight[E,N,K]`
和同设备的 int32 `expert_offsets[E+1]`。偏移从 0 开始，到 T 结束，允许重复值表示空专家。
输出为 BF16 `[T,N]`。CUDA 后端使用 SM80+ Tensor Core，以 FP32 累加后写回 BF16。

CUDA 调度将各专家的输出 tile 数做前缀和，再让每个 CTA 按 grid stride 处理全局 tile。
CTA 通过行 tile 前缀和定位专家。完整行块使用 `32 × 64 × 64` tile，剩余不超过 16 行时
使用 `16 × 64 × 64` tile，两者复用普通 GEMM 的流水线。
SM120 上，权重尺寸在 L2 容量内、平均每专家至少 64 行、K/N 对齐并能填满两批 CTA 时，
可选用 `32 × 128 × 64` tile、两级 TMA 和独立 producer warp。
A 和权重分别使用同一份覆盖完整张量的 TMA 描述符，路由只修改 tile 坐标。
mbarrier 管理缓冲区的读写，CTA 跨 tile 复用流水阶段，BF16 写回使用成对存储。

偏移值在设备上校验，CUDA 违规输入触发异步设备断言。CUDA Graph replay 可在固定形状和
地址下使用更新后的偏移。PyTorch 后端提供逐专家参考与 autograd。

`moe_ffn(x, gate_up_weight, down_weight, expert_ids, routing_weights)` 接收 BF16
`x[T,K]`、`gate_up_weight[E,2H,K]`、`down_weight[E,K,H]`，以及 `[T,top_k]`
专家 ID 和路由权重。ID 可为 int32/int64，必须在 `[0,E)`。算子按专家打包输入，
执行两次 Grouped GEMM，中间应用 SwiGLU，最后恢复 token 顺序并以 FP32 加权求和，
返回 BF16 `[T,K]`。调用方负责专家选择及路由权重归一化。

## Norm/Softmax 与融合小算子

Small operators use `backend="auto"`, `"cuda"` or `"torch"`. Existing positional
arguments remain compatible. `auto` selects a supported CUDA inference kernel
and falls back to PyTorch for gradient requirements, unsupported dtypes or a
missing extension. `cuda` rejects unsupported inputs; it never silently falls
back. `torch` forces the reference path.

| API | Public input | Custom CUDA types |
|---|---|---|
| `softmax(x, dim=-1)` | PyTorch-compatible floating tensor/dim | FP32 `[M,N]`, last dimension; arbitrary N |
| `rms_norm(x, weight, eps=1e-5)` | `x=[...,D]`, `weight=[D]` | FP16/BF16; FP32 requires D divisible by 4 |
| `layer_norm(x, weight, bias, eps=1e-5)` | `x=[...,D]`, weight/bias `[D]` | FP32 |
| `batch_norm_infer(x, a, b)` | `x=[...,D]`, a/b `[D]`; affine inference transform | FP32 |
| `residual_rms_norm(x, residual, weight, eps=1e-5)` | matching x/residual `[...,D]`, weight `[D]` | FP16/BF16 |
| `silu_and_mul(gate, up)` | matching shape and dtype | FP16/BF16 |

All tensors in an operation must share a device. CUDA requires matching
dtypes; mixed weight/activation dtypes use the PyTorch path where supported.
BF16 CUDA requires SM80+. Only RTX 5080/SM120 has been validated locally.
Normalized D must be positive; empty leading dimensions return empty outputs.
Softmax also permits empty columns. Epsilon must be finite, nonnegative and
representable in FP32. CUDA indexing is bounded to signed 32-bit sizes.

### Numeric contracts

- FP16/BF16 RMSNorm computes squared values, reduction and normalization in
  FP32, casts the normalized activation back to the input dtype, then multiplies
  by weight. This preserves Qwen3's rounding point and avoids FP16 square
  overflow. FP64 reference inputs retain FP64 computation.
- `residual_rms_norm` returns `(normalized, summed)`. Addition rounds to the
  input dtype before the RMSNorm reduction. Both outputs are fresh tensors;
  inputs are not mutated or aliased by the outputs.
- `silu_and_mul` rounds the SiLU result to the activation dtype before multiplying
  by `up`, matching separate eager `F.silu(gate) * up` operations.
- FP32 CUDA LayerNorm computes centered squared differences after the mean,
  avoiding cancellation in `E[x²] - E[x]²`. It may differ slightly from the
  PyTorch FP32 result; adversarial offset tests also compare against FP64.
- CUDA reduction order can change low bits. Cross-backend bitwise identity is
  not promised. Tests check both tensor error and small-model logits/tokens.
- A gradient requirement on any input/weight selects PyTorch in `auto` mode.
  Raw CUDA entry points reject gradient-enabled inputs. Under `no_grad` or
  `inference_mode`, parameters may retain `requires_grad=True`.

### Layout and diagnostics

```python
import dandan_ops as ops

info = ops.elementwise_execution_info("rms_norm", x, weight, backend="auto")
normalized, summed = ops.residual_rms_norm(x, residual, weight, backend="cuda")
activated = ops.silu_and_mul(gate, up, backend="cuda")
```

The report includes `requested_backend`, `implementation`, `reason`, and
`input_copies` (zero-based positional tensor indices). The latter describes
explicit input copies, not outputs or PyTorch-internal temporaries. Strided
inputs are copied to contiguous storage; an already-contiguous but unaligned
FP32 RMSNorm view is cloned to obtain 16-byte alignment. Low-precision kernels
accept offset views and use scalar access when vector alignment is unavailable.
Public Norm wrappers flatten leading dimensions and restore the original shape.

`gemm_execution_info` and `flash_attention_execution_info` also expose `input_copies`.
All diagnostics inspect metadata only and do not scan tensor values or time
kernels. CUDA Graph capture is covered; this does not imply `torch.compile`
or FakeTensor support.
