# 09b - CPU 后端内核（ggml-cpu）

> 定位：09 讲 CUDA；但绝大多数人第一次跑 llama.cpp 是在 CPU 上。本篇讲 CPU 后端如何把一张图变成多线程计算：任务切分、`vec_dot`、量化激活、repack、BLAS。
> 前置：00d C1（访存 vs 算力）、C6（线程池）、06 §7（量化点积）、07（后端调度）。
> 衔接：读完本篇回 02/04 理解"decode 为什么是访存受限"；对照 09 看同一 `mul_mat` 在 GPU 上的四种策略；读 08b §5 看 repack buffer 如何在加载时选中。
> 日期：2026-12-07 | 状态：完成

---

## 0. CPU 后端在整体中的位置

`ggml-cpu` 实现 `ggml_backend_i`：调度器（07）把图切成段，每段交给一个后端；CPU 段的 `graph_compute` 逐个节点调用 `ggml_compute_forward_*`。

```mermaid
flowchart LR
    G["ggml_cgraph（拓扑序节点）"] --> S["ggml_backend_graph_compute"]
    S --> D["按 node->op switch"]
    D --> M["MUL_MAT -> ggml_compute_forward_mul_mat"]
    D --> N["NORM/ROPE/ATTN/... -> 各 forward"]
    D --> E["extra bufts（repack/AMX/...）<br/>优先尝试 compute_forward"]
```

优先级：`ggml_cpu_extra_compute_forward`（`ggml/src/ggml-cpu/traits.cpp:11-23`）先问所有 extra buffer type 能不能接管，不能才走内置实现。

---

## 1. 线程模型：threadpool 与 n_tasks

### 1.1 线程池

`ggml_threadpool`（`ggml/src/ggml-cpu/ggml-cpu.c:471-510`）：`n_threads` 个 worker，每个有 `ggml_compute_state`；节点之间用 `ggml_barrier` 同步（`:566`）。

### 1.2 每个节点开多少任务

`ggml_get_n_tasks(node, n_threads)`（`:2195-2455`）按 op 类型决定：

| op | n_tasks |
|----|---------|
| `MUL_MAT`（量化权重） | `n_threads`（按行切） |
| `RMS_NORM`/`ADD` 等逐元素 | `n_threads` |
| `ATTN` 类 | `MIN(n_threads, n_heads)`（按头切） |
| `CPY`/`DUP`/逐元素 `ADD` 等 | `n_threads` |
| `NONE` 等 | 1 |
| `CUSTOM` | `MIN(p.n_tasks, n_threads)` |

数字例子：4 线程、`MUL_MAT` 32 行 -> 每个任务处理 8 行；`ATTN` 有 2 个 KV 头 -> 只开 2 个任务。

```mermaid
flowchart TD
    A["节点 op"] --> B["ggml_get_n_tasks"]
    B --> C{"op 类型"}
    C -->|"MUL_MAT"| D["n_tasks = n_threads"]
    C -->|"ATTN"| E["n_tasks = MIN(n_threads, n_heads)"]
    C -->|"逐元素"| F["n_tasks = n_threads"]
    C -->|"NONE/CPY"| G["n_tasks = 1"]
    D --> H["任务 ith = 0..n_tasks-1<br/>线程池 worker 执行"]
```

---

## 2. `mul_mat` 的三条路径

`ggml_compute_forward_mul_mat`（`ggml-cpu.c:1245` 附近）按权重类型分派：

```mermaid
flowchart TD
    A["W x X"] --> B{"W.type"}
    B -->|"F32"| C["vec_dot_f32（或 BLAS 后端 sgemm）"]
    B -->|"F16"| D["vec_dot_f16"]
    B -->|"量化类型"| E["查 type_traits_cpu[W.type].vec_dot_type<br/>把 X 量化成该类型"]
    E --> F["逐行 vec_dot(W_row, X_q8)"]
```

类型表（`ggml-cpu.c:211-239` 的 `type_traits_cpu`）：

| 权重类型 | 激活搭档 `vec_dot_type` | `vec_dot` |
|----------|--------------------------|-----------|
| F32 | F32 | `ggml_vec_dot_f32` |
| F16 | F16 | `ggml_vec_dot_f16` |
| Q4_0 | Q8_0 | `ggml_vec_dot_q4_0_q8_0` |
| Q4_K | Q8_K | `ggml_vec_dot_q4_K_q8_K` |
| Q8_0 | Q8_0 | `ggml_vec_dot_q8_0_q8_0` |
| IQ4_NL | Q8_0 | `ggml_vec_dot_iq4_nl_q8_0` |

**关键点：激活也要量化**。量化点积要求两边同块格式（06 §7.2），所以每行 X 先 `from_float` 变成 Q8_0/Q8_K，再做整数点积。

```cpp
// ggml-cpu.c:1263-1265
enum ggml_type       vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
ggml_from_float_t    from_float   = type_traits_cpu[vec_dot_type].from_float;
int64_t              vec_dot_num_rows = type_traits_cpu[src0->type].nrows;
```

`nrows` 是 SIMD 一次处理的行数（如 ARM `__ARM_FEATURE_MATMUL_INT8` 时 Q4_0 为 2），影响切分粒度。

---

## 3. 任务切分：行切 vs 二维块

### 3.1 行切（`ggml-cpu.c:1327`）

```cpp
for (int64_t i11 = ith; i11 < ne11; i11 += nth) { ... }
```

第 `ith` 个任务处理输出行 `ith, ith+nth, ...`。简单、负载均衡好。

### 3.2 二维块切（`:1388-1404`）

```cpp
int chunk_size = 16;      // 某些类型为 64
int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;
if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
    // 块太少，退回按行切
} else {
    // 按二维块分配任务
}
```

数字例子：输出 32x32、`chunk_size=16` -> `nchunk0=nchunk1=2`，共 4 块；4 线程时 `4 < 4*4=16` 成立，退回按行切；若输出 256x256 -> 16x16=256 块，够分，按块切更利于缓存复用。

---

## 4. repack：把量化块重排成 SIMD 友好布局

### 4.1 是什么

原始 Q4_0 块是"每 32 个权重一组 scale+quants"。CPU SIMD 想一次算多行时，连续读取同一列的 4/8 个块更快。repack 把 4 或 8 个块交错（interleave）成新布局（`ggml/src/ggml-cpu/repack.cpp:34-82`）。

```
原始:   [blk0][blk1][blk2][blk3] ...
repack: [blk0..3 的 delta][交错后的 quants]   （4x4 / 8x8 等）
```

### 4.2 支持的格式与条件

`ggml_repack_get_optimal_repack_type`（`repack.cpp:4528-4571`）：

- Q4_0：4x4/4x8/8x8；
- Q4_K/Q5_K/Q6_K：8x4/8x8；
- Q2_K、IQ4_NL、MXFP4、Q8_0 等。

dispatch 条件（`repack.cpp:4773-4810`）：

```
op 是 MUL_MAT 且权重 2D / MUL_MAT_ID 且权重 3D
且权重 buffer 的 buft == CPU_REPACK
且 ggml_repack_get_optimal_repack_type(权重) 非空
且激活是 host buffer、类型 F32（Q8_0 激活尚未启用，代码里注释掉了）
```

### 4.3 如何进入 repack buffer

1. 加载时 CPU 设备的 extra bufts 包含 `CPU_REPACK`（`ggml/src/ggml-cpu/ggml-cpu.cpp:64-67`、`:76-86`）；
2. 08b §5.2 的 `make_cpu_buft_list` 把 extra buft 加入候选；
3. 权重张量若落在 `CPU_REPACK`，加载器调用 `init_tensor` 设置 `tensor->extra` 为对应的 tensor_traits（`repack.cpp:4727`）；
4. 计算时 `ggml_cpu_extra_compute_forward` 通过 `tensor_traits->compute_forward` 接管。

`--no-extra-bufts` 会禁用这些 buffer（08b）。

### 4.4 与 LoRA 的关系

LoRA 加载时如果 base 张量在 repack buft，adapter 会回退到普通 CPU buffer（17 §2.3、`src/llama-adapter.cpp:337-350`）——否则 LoRA 的普通布局和 repack 布局对不上。

---

## 5. BLAS：f32 矩阵乘的加速后端

BLAS 不是 `ggml-cpu` 内部的一条分支，而是**独立后端** `ggml/src/ggml-blas/ggml-blas.cpp`：

```cpp
// ggml-blas.cpp:141 / :206
cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ...);
```

- 只处理 f32 矩阵乘（权重量化后仍走 CPU 的 vec_dot）；
- 调度器（07）根据 `supports_op` 把 `MUL_MAT` 分给 BLAS 段；
- `n_batch >= 32` 时效果明显（`common.h:438-439` 的注释），小 batch 的 BLAS 调用开销大于收益；
- 这就是 00d C1 说的"prefill 算力受限、用大矩阵乘"的 CPU 版本。

---

## 6. 其他 CPU 加速层

`ggml-cpu.cpp:42-71` 注册的 extra bufts：

| 层 | 条件 | 作用 |
|----|------|------|
| AMX | `__AMX_INT8__ && __AVX512VNNI__` | Intel AMX 矩阵指令 |
| KleidiAI | `GGML_USE_CPU_KLEIDIAI` | ARM KleidiAI 内核 |
| SpacemiT | `GGML_USE_CPU_RISCV64_SPACEMIT` | RISC-V 向量扩展 |
| REPACK | `GGML_USE_CPU_REPACK` | 交错量化布局 |
| llamafile | 内置 | sgemm 小矩阵优化（`ggml-cpu/llamafile/`） |

它们都走同一个 `extra_buffer_type` 接口，计算时优先于内置实现。

---

## 7. 常见坑

| 现象 | 原因 | 定位 |
|------|------|------|
| 线程越多越慢 | 线程数超过物理核/内存带宽饱和 | 00d C1、`--threads` |
| 小 batch 走了 BLAS 反而慢 | BLAS 调用开销 | `common.h:438-439` |
| repack 没生效 | 没编译 `GGML_USE_CPU_REPACK` 或权重不在 CPU_REPACK | `ggml-cpu.cpp:64-67` |
| 量化模型 decode 很慢 | 访存受限（权重带宽） | 00d C1.2、06 |
| Q4_K 激活量化开销大 | 每行 X 先 to Q8_K | §2 |
| LoRA + repack 精度/布局异常 | LoRA 回退 CPU 普通 buffer | 17 §2.3 |
| 多 NUMA 节点负载不均 | `ggml_is_numa()` 时退回按行切 | §3.2 |

---

## 8. 学习路径

1. 用 `--threads 4` 跑一个小模型，开 `LLAMA_LOG_DEBUG` 观察每层耗时；
2. 对照 §2 的表，确认你模型的量化类型对应哪种 `vec_dot_type`；
3. 读 `ggml_compute_forward_mul_mat` 的切分逻辑，用 §3 的 256x256 例子手算任务分配；
4. 检查构建日志里是否启用了 `GGML_USE_CPU_REPACK`/KleidiAI/AMX；
5. 对照 09 的 GPU matmul 四策略，理解"同一 mul_mat 在 CPU/GPU 的两种优化哲学"。
