# 开发规则（协助本仓库的 agent 先读这里）

本文件是**架构契约**，不是教程。改代码前先读完；如果代码与本文件冲突，
以代码为准，并在同一次改动里更新本文件。

项目定位：面向推理的 PyTorch CUDA 算子库，作为 `myvllm` 推理引擎的 **layer 后端**。
只承诺 forward inference；需要 autograd 时回退 PyTorch 参考实现。

---

## 1. 分层与目录

```
dandan_ops/                     Python 运行库（公开 API + 分发 + 参考实现）
├── functional.py               gemm
├── elementwise.py              norm / softmax / 融合小算子
├── data.py                     embedding / residual_add / rope
├── sampling.py                 sample（greedy）
├── moe.py                      grouped_gemm / moe_ffn
├── quantization.py             INT4 打包与校验
├── quantized_linear.py         QuantizedLinear 契约
├── capabilities.py             capabilities() JSON
├── attention/                  api / spec / plan / reference / indexer
└── csrc/<族>/device/*.cu       launcher：校验 + 注册 + 启动 kernel

include/dandan_ops/
├── arch/                       架构原语（mma / cp.async / TMA / mbarrier / PTX 辅助）
├── detail/                     数值约定（FP32↔FP16/BF16、pack_pair）
├── <族>/kernel/*.cuh           __global__ 与设备侧实现
└── version.h                   kContractVersion（唯一的契约版本）
```

| 层 | 允许做什么 | 禁止做什么 |
|---|---|---|
| Python API | 元数据校验、后端选路、参考实现、plan | 在 forward 里做 D2H / `.tolist()` / 计时 / 改全局状态 |
| launcher (`csrc/`) | 校验 Tensor、`CUDAGuard`、取当前 stream、启动 kernel、`TORCH_LIBRARY_*` 注册 | 写 `__global__`、做算法实现、静默降级后端 |
| kernel (`include/`) | 线程映射、访存、同步、计算、写回 | include 其他算子族、读 `__CUDA_ARCH__`、依赖 ATen 头 |
| `arch/` | 指令与架构判断的唯一落点 | 放业务逻辑 |
| `detail/` | 数值转换、寄存器打包 | 放 kernel 或状态 |

**kernel 头之间不互相 include。** 需要复用就下沉到 `arch/` 或 `detail/`。

---

## 2. 新算子放哪个族

先按语义选族，不要按“文件方便”选：

| 语义 | 族 | 例子 |
|---|---|---|
| 保持形状的逐元素 / 逐行算子 | `elementwise` | norm、silu、residual_add、rope、embedding |
| 按行归约成标量 | `sampling` | argmax、top-k（RNG 采样也归这里） |
| 矩阵乘 / 专家 GEMM | `gemm` | linear、grouped_gemm |
| 分页 KV 布局、attention | `attention` | paged decode、paged prefill、KV 写入 |
| 权重格式、打包、反量化 | `quantization.py` | pack_int4、QuantizedLinear |

新族只有在**语义确实不同**时才加（`sampling` 就是这么来的），并在本文件登记。

---

## 3. Kernel 规则（`include/dandan_ops/`）

1. 只依赖 `arch/` 与 `detail/`；不 include `elementwise/`、`gemm/` 等别的族。
2. 形状、线程数、共享内存用**配置结构体**（`Sm80Tile`、`Sm120TmaGemm` 的做法），
   不要用 `#define` + `#undef`，也不要在 launcher 里重算一遍。
3. `__CUDA_ARCH__` 只在 `arch/arch.h` 出现一次，用 `DANDAN_ARCH_HAS_SM90_TMA`。
   需要整函数门控时用 `#if DANDAN_ARCH_HAS_SM90_TMA`，不要用 `if`。
4. 向量化访存前确认**基址和行 stride 都对齐**（16B 向量要求两者都是 16 的倍数），
   否则走标量分支。历史 bug：embedding 对 `dim=70` 的 FP16 行用 `int4` 导致 misaligned。
5. 设备端才能知道的值（token id、slot、offset）用 `arch::kernel_assert` 校验，
   **不要**为了校验做 D2H。
6. 默认不修改输入、返回新张量；如果必须原地，在 Python docstring 和本文档写清。
7. CUDA scalar 指针用 `reinterpret_cast<const T*>(tensor.const_data_ptr())`；
   `const_data_ptr<half>()` 在 Windows 上会链接失败。
8. 非模板 `__device__` 函数放共享头时必须 `__forceinline__`（或 `static`），
   否则多个 TU include 会 `LNK2005`。

---

## 4. Launcher 规则（`dandan_ops/csrc/<族>/device/`）

- 一个 TU 负责一个族的一类算子；函数顺序固定为：`TORCH_CHECK` 校验 → `CUDAGuard` →
  取 `getCurrentCUDAStream()` → 启动 → `C10_CUDA_KERNEL_LAUNCH_CHECK()`。
- 不写 `__global__`。kernel 属于 `include/`；launcher 里出现 kernel 视为结构错误。
- 严格后端：`backend="cuda"` 不支持时 `TORCH_CHECK`/`ValueError` 报错，**不静默回退**。
- 每个算子两条注册：`m.def("name(...) -> ...")` 与 `m.impl("name", &fn)`；
  schema 名与 Python 公开名一致。
- 需要新编译单元时同步 `setup.py` 的 `sources`，否则不会被编进去。

---

## 5. Python 规则

- 每个公开算子必须有 `backend="auto"|"cuda"|"torch"`：
  - `auto`：支持则走 CUDA，否则回退 `torch` 参考；
  - `cuda`：不支持就抛错，不降级；
  - `torch`：强制参考实现。
- `*_execution_info` 只读元数据，返回
  `{"requested_backend", "implementation", "reason", "input_copies"}`。
- **plan 与 metadata 区分**：跨 capture 复用、地址固定的放 `plan`（`VarlenAttentionPlan`、
  `PagedAttentionPlan`）；每次调用都变的 device 张量（slot_mapping、positions）走参数。
- 参考实现放本模块的 `_reference` 或 `attention/reference.py`，不要在 API 文件里写长算法。
- 不跨模块 import 私有函数（历史上 `dsa.py` 直接 import `attention._integer`，已纠正）；
  共用校验放 `attention/spec.py`、`data.py` 内部。
- `dandan_ops/__init__.py` 的导入与 `__all__` 手工维护，新增算子必须同时更新。

---

## 6. 契约与版本

- `include/dandan_ops/version.h` 的 `kContractVersion` 是唯一版本。
  **新增接口 = +1**；已有接口语义变更 = +1 且引擎拒绝旧版；纯性能优化不变。
- `capabilities()`（`dandan_ops/capabilities.py`）返回 JSON；新增能力要同步更新。
- 引擎启动会调用 `torch.ops.dandan_ops.w4a16_contract_version()` 并比对
  `mini_engine/ops.py` 的 `CONTRACT_VERSION`（当前 2）。
- 引擎侧契约（`mini_engine/ops.py` 的 `_ALIASES` / `_SIGNATURES`）：

| 契约 | 本库实现 | 签名 |
|---|---|---|
| `linear` | `gemm` | `gemm(x, weight, weight_transposed=True, backend=...)` |
| `embedding` | `embedding` | `embedding(weight, ids)` |
| `rms_norm` | `rms_norm` | `rms_norm(x, weight, eps)` |
| `residual_add` | `residual_add` | `residual_add(x, residual)` |
| `residual_rms_norm` | `residual_rms_norm` | `(x, residual, weight, eps) -> (norm, summed)` |
| `silu_and_mul` | `silu_and_mul` | `(gate, up) -> [tokens, hidden]` |
| `rope` | `rope` | `(q, k, cos, sin, layout=...) -> (q, k)`；本库用 `rotary_dim=` |
| `kv_write_paged` | 待实现 | `(k_cache, v_cache, block_ids, offset, k, v, block_size)` |
| `kv_write_slots` | 待实现 | `(k_cache, v_cache, slots, k, v)` |
| `kv_write_batch` | 待实现 | `(k_cache, v_cache, block_tables, positions, k, v, block_size)` |
| `attention_prefill_dense` | `flash_attention` | `(q, k, v, causal, query_start, backend)` |
| `attention_prefill_paged` | 待实现 | `(q, k, v, k_cache, v_cache, cu_seqlens_q, query_starts, block_tables, context_lens, block_size)` |
| `attention_decode_paged` | `paged_attention` | 目前要求 plan；引擎传 raw metadata，需加兼容重载 |
| `sample` | `sample` | `(logits, temperature, top_k, top_p) -> int64 [rows]` |

---

## 7. 构建

标准路径（正常环境）：

```bash
python -m pip install -e '.[dev]' --no-build-isolation
```

本机（Windows + 精简 CUDA 12.8 + 沙箱）的注意事项：

- `DANDAN_CUDA_HOME` 指向包含 `nvcc` 的 toolkit；`TORCH_CUDA_ARCH_LIST=12.0`。
- 该 toolkit 缺少 `cusparse.h`，而 `ATen/cuda/*` 会包含它，需要追加系统头：
  `NVCC_APPEND_FLAGS='-I "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\include"'`
- ninja 在沙箱里会在第一个 `cl.exe` 之后挂起，改用
  `python scripts/build_no_ninja.py --force`（强制 distutils 后端；`--force` 用于绕过头文件依赖缺失）。
- 构建约 2 分钟；改 `.cuh` 后必须 `--force`，否则 distutils 会复用旧对象。

**新增架构（SM90/SM100）之前必须先解决**：`setup.py` 只有一个 extension 和一套
`TORCH_CUDA_ARCH_LIST`，无法给单个 TU 指定 `sm_90a`。步骤见下。

---

## 8. 测试

每个新算子至少覆盖四类：

1. **数值对拍**：CUDA 输出 vs `backend="torch"` 参考（或 PyTorch API），容差写清；
2. **边界**：空输入、尾块/非整宽度、非连续输入、越界/非法 dtype 的报错；
3. **路由**：`*_execution_info` 的 `implementation`/`reason` 正确；
4. **Graph**（涉及 decode 的算子）：capture + replay 后结果一致。

规则：

- 文件按族命名：`tests/test_<family>_...py`；CPU 可跑的用例不要加 `cuda_only`。
- 公开 API 的冒烟用例放 `tests/test_dandan_ops_api.py`。
- 当前基线：Windows / RTX 5080 上 **566 passed，无 skipped**，含扩展文件发现测试。
- 正常运行 `python -m pytest -q`。本机沙箱临时目录受限时使用：

```powershell
python -m pytest -q -p no:cacheprovider -p no:tmpdir -p dsh_tmpdir_shim `
  --ignore=tests\test_extension_discovery.py
```

（`dsh_tmpdir_shim` 只存在于本机沙箱的 `build/`，用于绕开 pytest 临时目录清理；不要在提交里引用它。）

---

## 9. 新增一个算子的标准流程

1. 查第 2 节确定族；查第 6 节确认是否已有引擎契约名。
2. 写 `include/dandan_ops/<族>/kernel/<op>.cuh`（配置结构体 + kernel + 必要的 device 辅助）。
3. 写/扩展 `dandan_ops/csrc/<族>/device/<op>.cu`：校验、`m.def`、`m.impl`。
4. 若新增 TU，更新 `setup.py` 的 `sources`。
5. 写 Python 入口与 `*_execution_info`；导出到 `dandan_ops/__init__.py`。
6. 更新 `dandan_ops/capabilities.py`；接口有增减则 `kContractVersion` +1。
7. 写测试（第 8 节四类）。
8. 更新 `README.md`（功能表/项目结构）与 `docs/DEVELOPMENT.md`（层表/契约）。
9. `--force` 全量构建 → 全量测试 → 只提交相关文件。

提交信息用 `feat:` / `refactor:` / `fix:`，正文说明**契约变化**与验证数字。

---

## 10. 新增一个架构（例如 H20 / SM90）

1. 先在 `arch/` 加原语（`mma_sm90.cuh`、TMA 复用 `copy_sm120.cuh` 的 host 描述符思路），
   并在 `arch/arch.h` 加一个 `DANDAN_ARCH_HAS_*` 宏。
2. 在对应族加 kernel（如 `gemm/kernel/sm90_wgmma.cuh`），launcher 单独一个 TU。
3. **构建系统要先支持 per-TU `-gencode`（`sm_90a`）**；否则一个 WGMMA kernel 会迫使所有 TU
   按 `90a` 编译，或无法通过 ptxas。
4. launcher 里按运行期 device 属性选路，Python 通过 `execution_info` 暴露。
5. 用同卡基准与现有正确性用例验证后再加入 `auto`。

---

## 11. 禁止事项（会直接打回）

- 在 kernel 里读 `__CUDA_ARCH__`，或在 `arch/` 之外判断架构。
- kernel 头 include 别的算子族。
- launcher 里写 `__global__`，或把算法逻辑塞进 launcher。
- `backend="cuda"` 不支持时静默回退 torch。
- 在 forward 路径做 D2H（`.item()`、`.tolist()`、`.cpu()`）或 `cudaDeviceSynchronize()`。
- 为通过测试而放宽校验、改容差、或删除已有断言。
- 未更新契约版本/`capabilities()` 就新增公开接口。
- 把临时脚本、benchmark 输出、`build/` 产物提交进仓库。

---

## 12. 当前状态（改代码前先核对）

已实现：GEMM（cp.async + SM120 TMA）、grouped GEMM/MoE、dense/packed/paged attention、
DSA indexer + sparse MLA、Norm/Softmax/融合小算子、embedding/residual_add/rope、
greedy sample、INT4 打包与 `QuantizedLinear` 契约、`capabilities()`。
Qwen3.6（qwen3_5_moe）小算子：zero-centered RMSNorm（`(1+weight)`、FP32 乘完 round）、
residual 融合变体、gated RMSNorm（norm×weight×SiLU）、sigmoid_mul；16B 向量化 +
小 D warp-per-row，DRAM-bound MBU 达本机流式天花板（~73%，对照 torch clone ~75%）。
Qwen3.6 MoE：`moe_router_topk`（softmax top-8 重归一化）、`moe_permute`/`moe_combine`
（O(n) dispatch + FP32 加权）、`moe_ffn` 重排。W4A16：`w4a16_gemm`（decode GEMV +
prefill 反量化+GEMM）、`grouped_gemm_w4a16`（slot 间接寻址，CPU offload）、
`QuantizedLinear` CUDA、`from_gptq` 转换。GDN（新族）：`gdn_conv_update`、
`gdn_recurrent`（FP32 state 原地、l2norm/beta/g 融合、GVA）、`gdn_causal_conv`（varlen）、
`gdn_chunk_prefill`（chunk64 UT transform，cuBLAS matmul）、`GDNState`。
当前 packed chunk prefill 在主机上读取 `cu_seqlens`，需要在 CUDA Graph 外运行。

待实现（按优先级）：

1. `kv_write_paged` / `kv_write_slots` / `kv_write_batch` + `paged_attention` 原始 metadata 重载；
2. `attention_prefill_paged`（packed query 读分页历史，int64 metadata）；
3. temperature/top-k/top-p 采样（需要 device RNG 才能进图）；
4. W4A16 dense 大 M 的 Marlin 式融合 mma 与 decode M=2 双行复用反量化；grouped W4A16 已实现 prefill MMA（avg M≥16 分流，BM=32 tile 调优后实测 gate_up ~15×/down ~21× 加速 vs GEMV）+ decode GEMV 预计算 row_slot 去二分查找；
5. GDN chunk_prefill 的全融合 CUDA kernel（当前 matmul 走 cuBLAS）；
6. 引擎线对接：`_ALIASES` 扩契约、GPTQ loader、ExpertCacheManager、`CONTRACT_VERSION` 对齐到 4。
