# 精读：KV cache 管理（llama-kv-cache.cpp）

> 日期：2026-08-13 | 核心文件：`src/llama-kv-cache.cpp`（2632 行）、`src/llama-kv-cells.h`（535 行）
> 2026-08-17 修订：扩充为初学者详细版（显存计算例子等）
> 2026-08-27 修订：3.3 节补全 unified/non-unified 的语义、演化史与取舍（seq vs stream、#14363/#16736）
> 2026-09-04 修订：第 2 节新增「KV cache 量化」小节
> 2026-12-08 补强：cell 状态迁移图、q8_0 逐块数值例
> 前置：已读 `01/02`，知道 attention 里 `cpy_k/cpy_v`(写) 与 `get_k/get_v`(读) 的图节点。
> 衔接：六种 memory 实现见 `04b`；多序列的 `seq_cp` 语义与 prompt cache 见 `16 §5`、`12b §4`；量化格式细节见 `06 §2`。

## 0. 为什么需要 KV cache：没有它会怎样？

Transformer 自回归生成时，每生成一个新 token，注意力都要看回**所有历史 token** 的 K 和 V。如果不缓存，就得把整段 prompt + 已生成部分再过一遍 transformer 前向，重新算一遍每层的 K、V。

用一个最小例子感受差距：已经生成了 `[t0, t1, t2]`，现在要生成 `t3`，再生成 `t4`。

```
没有 cache（每步全量重算）                有 cache（写新读旧）

step 1: 喂 [t0 t1 t2] -> t3              cache 状态: [K0 K1 K2 | V0 V1 V2]
        每层对 3 个 token 算 K/V           step 1: 只喂 t3 -> 算 K3 V3
        前向开销 O(n)                                 ↓ 写入 cache
        cache: [K0 K1 K2 K3 | V0 V1 V2 V3]
                                          attention: Q3 · [K0 K1 K2 K3] -> O(n)

step 2: 喂 [t0 t1 t2 t3] -> t4            step 2: 只喂 t4 -> 算 K4 V4
        每层对 4 个 token 算 K/V                     ↓ 写入 cache
        前向开销 O(n+1)                              cache: [K0..K4 | V0..V4]
        ...                                    attention: Q4 · [K0..K4] -> O(n+1)

生成 N 个 token 总开销 ≈ O(N^2)          生成 N 个 token 总开销 ≈ O(N)
```

差距本质：没有 cache 时**算过的 K/V 被扔掉**，下一步又得算；有 cache 时**算过的 K/V 留下**，下一步直接拿来用。核心思路就一句话：**「写新读旧」**。后面所有 cell / slot / stream / 回收的设计，都是围绕"怎么把这份 cache 在显存里管理好、复用好、回收好"展开的。

## 1. 作用

KV cache 是自回归推理的「记忆」：缓存每个历史 token 的 K/V，使生成新 token 时无需重算整段历史。
`llama_kv_cache` 类负责：**分配内存、按 slot/sequence 管理、读写张量、上下文回收**。

## 2. 显存占用：先算一笔账

KV cache 是推理时显存大头之一（另一个是权重），先弄清它的体积公式。

**每层每 token 的 K/V 字节数**（K 与 V 体积相同，合起来记）：

```
bytes_per_token_per_layer = 2 * n_head_kv * n_embd_head * sizeof(type)
                            ^    ^            ^            ^
                           K+V  KV 头数       每头维度      每元素字节
```

**总占用** = 上面这个值 × `n_layer` × `n_ctx` × `n_seq`（`n_seq` 是同时推理的 sequence 数，unified cache 下通常 1）。

实例：Qwen2.5-0.5B（`n_head_kv=2, n_embd_head=64, n_layer=24`），用 f16（2 字节）跑 `-c 4096`：

```
单层单 token：2 * 2 * 64 * 2  = 512 B
全部层单 token：512 * 24       = 12288 B ≈ 12 KB
4096 token 总共：12288 * 4096  = 50,331,648 B ≈ 48 MB
```

**为什么 GQA 省显存？** Qwen2.5-0.5B 的 `n_head=14` 但 `n_head_kv=2`（分组因子 7）。如果不用 GQA（即假设 `n_head_kv=n_head=14`），同一份计算变成：

```
单层单 token：2 * 14 * 64 * 2 = 3584 B
4096 token 总共：3584 * 24 * 4096 ≈ 336 MB
```

也就是 7 倍差距（336 MB vs 48 MB）。**KV cache 只存 `n_head_kv` 份**，Q 在 attention 时通过 repeat 拉成 `n_head` 份再算 -- 权重和 cache 都省了 7×。这就是现代 LLM 几乎都上 GQA 的原因。

#### 补充：更进一步，MLA 与 GQA 有什么区别？

两者都是"想省 KV cache"，但**作用的对象维度完全不一样**：

| 维度 | GQA | MLA |
|---|---|---|
| 思路 | **头共享/分组**：`n_head` 个 Q 头分成 G 组，每组共享 1 个 KV 头 | **低秩压缩**：用下投影把 K/V 压成低维潜在向量 `c`，缓存 `c` 而非原始 K/V |
| 省的是什么 | **份数**（同一份 K 被多个 Q 头共享） | **每份的长度**（向量维度） |
| 位置 RoPE | 揉进 K 向量，随 K 一起存 | **位置解耦**：主体维与位置无关 + 一根小 `k^R` 参与旋转 |
| V 怎么来 | V 头各自存 | 不单独缓存 V，attention 时从潜在向量用上投影重建 |

- 一句话：**GQA 靠"多个 Q 共享一个 KV 头"减少存几份；MLA 靠"把 K/V 压进一个低秩潜在向量"减少每个 token 存多大。** 两者是**不同维度、可叠加**的优化，不是互斥。
- MLA 是 DeepSeek-V2 首次提出的（注意：**不是 MoE**，两者毫无关系——MoE 是"稀疏专家网络"，MLA 是"压缩的注意力缓存"）。
- 代码落点就是 3.1 节提到的 `llama_kv_cache_dsa`（DSA = DeepSeek Attention），它内部用 `kv_mla` / `kv_lid` 两份 `llama_kv_cache`（`llama-kv-cache-dsa.h:79-80`）为"解耦位置部分 + 压缩主体"服务。是否走 MLA 由模型在 GGUF 里的架构决定。

> 源码里这个大小由 `size_k_bytes()` / `size_v_bytes()`（`llama-kv-cache.cpp:1806` / `:1816`）实际统计；构造函数末尾 `LLAMA_LOG_INFO(... KV buffer size ...)`（`:303`）和总览行（`:313`）会打印实际 MiB，可以对着 `llama-server` 启动日志验证上面的手算。

#### 补充：KV cache 也能量化（-ctk / -ctv）

§2 的账还能再压：K/V 张量不必用 f16 存，llama.cpp 允许给 K、V 分别指定量化类型。

- **开关**：`-ctk q8_0` / `-ctv q8_0`（`--cache-type-k/-v`，`common/arg.cpp:2050-2074`），默认 F16（`llama-context.cpp:3472-3473`）。
- **允许类型**：F32/F16/BF16/Q8_0/Q4_0/Q4_1/IQ4_NL/Q5_0/Q5_1（`common/arg.cpp:352-362`）。注意全是「朴素格式」阵营——没有 K/IQ 系列，原因见下。

**机制与权重量化的对照**（权重量化详见 `06` 笔记）：

| | 权重量化（离线，`06`） | KV cache 量化（在线） |
|---|---|---|
| 时机 | llama-quantize 跑一次 | 每个 token 写入时现做 |
| 入口 | `llama_model_quantize()` | K/V 张量创建时就用量化类型（`llama-kv-cache.cpp:245-246`，§2 公式里的 `sizeof(type)` 换成 `ggml_row_size` 即可），写入走 `ggml_set_rows`（`:1323`/`:1358`，即 6.1 节的写路径）边写边量化 |
| block 布局 | `06` §2 的格式 | 完全同款（32 一块 + fp16 scale），复用同一套 ggml 量化基建 |
| 读出 | matmul 内核 vec_dot（`06` §7） | K 完全同款：attention 里 Q 对 K 每行做点积 = mul_mat，量化块直接进 vec_dot 内核 |
| 校准 | 可选 imatrix | 无——逐 token 现算，没有离线校准的机会 |

为什么没有 K/IQ 系列：KV 量化发生在运行时逐行写入，走不了离线校准；格点越复杂内核解包越贵，而 cache 读写发生在**每个 token 每层**，用最简单、所有后端都有最深优化的格式最划算。

**q8_0 逐块数值例**（块大小 32，block 结构 = 1 个 fp16 scale `d` + 32 个 int8）。设某个 K 向量的前 32 个分量里 `max|x| = 0.812`：

```
d = max|x| / 127 = 0.812 / 127 = 0.006394
写入时：q_i = clamp(round(x_i / d), -127, 127)     （ggml 的 from_float）
读出时：x_i' = q_i * d
```

抽 4 个分量算：

| 原值 x | `x/d` | `round` 后 q | 反量化 x' | 误差 |
|---|---|---|---|---|
| 0.120 | 18.77 | 19 | 0.1215 | +0.0015 |
| -0.340 | -53.18 | -53 | -0.3389 | +0.0011 |
| 0.005 | 0.78 | 1 | 0.0064 | +0.0014 |
| 0.800 | 125.1 | 125 | 0.7993 | -0.0007 |

每块 32 个值占 `32 * 1 + 2 = 34` 字节，而 f16 同样 32 个值占 64 字节 -> `34/32*8 = 8.5 bpw`。最大绝对误差不超过 `d/2 ≈ 0.0032`，即约 0.4% 的相对量级（相对 `max|x|` 而言）。这就是「q8_0 近乎无损」的来源：一个 scale 把整块压进 int8 的量程，误差被限制在半个格以内。

写入路径的落地：`cpy_k` 生成的 `ggml_set_rows` 目标张量是量化类型时，CPU 后端在 `ggml_compute_forward_set_rows_f32`（`ggml/src/ggml-cpu/ops.cpp:4984-5030`）里取 `ggml_get_type_traits_cpu(dst->type)->from_float`，把 f32 源行直接量化写进目标行——所以确实不存在「先存 f32 再转」的中间态。

**两条硬约束**（都已在源码核实）：

1. **量化 V 必须 Flash Attention**：非 FA 时启动直接报错（`llama-context.cpp:403`、`:3546-3549`）。机制原因：K 的读出是「Q 对 K 每行点积」= mul_mat，量化友好；V 的读出是「注意力权重对 V 行加权求和」，不是 vec_dot，非 FA 路径需要 f32 的 V，只有 FA 内核能在块级反量化。
2. **FA + 量化 V 还要求 `n_embd_head_v` 能被该类型 block size 整除**（`:3535-3543`），如 q4_0 的 block 是 32，Qwen2.5-0.5B 的 `n_embd_head=64` 恰好满足。

另外，量化 K/V 时会自动启用 **attn_rot（Hadamard 旋转）**：写入前对 head 维做旋转、压平离群值以降低量化误差（判定与生成 `llama-kv-cache.cpp:333-348`/`:356-371`，构图输入 `:1408-1444`，源自 PR #21038），可用环境变量 `LLAMA_ATTN_ROT_DISABLE` 关闭。

**账怎么变小**（沿用本节 Qwen2.5-0.5B、4096 ctx、f16 时 48 MB 的例子）：

```
q8_0（8.5 bpw）: 48 * 8.5/16 = 25.5 MB   <- 体积减半、近乎无损，首选
q5_0（5.5 bpw）: 48 * 5.5/16 = 16.5 MB
q4_0（4.5 bpw）: 48 * 4.5/16 = 13.5 MB   <- K 常可接受，V 更敏感
```

经验法则：q8_0 几乎白拿；4-bit 先试 K（K 误差影响注意力打分，经 softmax 后相互牵制），V 的误差直接进入输出残差流、不被归一化稀释，所以更敏感，须配 FA + attn_rot 实测。与 GQA/MLA 的关系：**GQA 省「份数」、MLA 省「每份的维度」、量化省「每元素的 bit」**——作用在不同维度，可叠加。

## 3. 核心概念：cell / slot / sequence / stream

### 3.0 先搞清整体结构：数据层 + 元数据层

在读具体字段之前，必须先明白 `llama_kv_cache` 内部是**两层分离**的：

> **记法约定**：本笔记涉及 ggml 张量维度时一律用**花括号** `{a, b, c}` 表示 `ne[]`（ggml 顺序，`ne[0]` 是最内层、内存连续维），用**中括号** `[il]`、`[i]` 表示 C 数组/vector 的下标访问——两者长得像但方向相反，C 数组声明 `int x[A][B]` 里 A 是最外层，而 `ne = {A, B}` 里 A 是最内层。

```
llama_kv_cache
 |
 |__ layers[il] (数据层)         每个 transformer 层一对 K/V 张量
 |   layers[il].k : ggml_tensor, ne = {n_embd_gqa, kv_size, n_stream}  <- 实际数值
 |   layers[il].v : ggml_tensor, ne = {n_embd_gqa, kv_size, n_stream}  <- 实际数值
 |
 |__ v_cells[s] (元数据层)       每个 stream 一个 llama_kv_cells
 |   v_cells[s].pos[i]     : 第 i 号 cell 的 token 位置     <- 簿记
 |   v_cells[s].seq[i]     : 第 i 号 cell 被哪些 sequence 占 <- 簿记
 |   v_cells[s].used       : 哪些下标非空                   <- 簿记
```

**两者的关系靠「cell 下标」桥接**：cell `i` 是一个逻辑位置编号（0 ~ kv_size-1），它在元数据层是 `v_cells[s].pos[i]` / `v_cells[s].seq[i]`，在数据层是 `layers[*].k` (和 `.v`) 张量在 stream `s` 里的第 `i` 行。也就是说：

> cell `i` 的**数值**在 `layers[il].k` 张量中 stream `s` 的第 `i` 行（即偏移 `s*kv_size + i` 处），它的**归属信息**（谁占的、pos 是几）在 `v_cells[s]` 的第 `i` 项。

先强调一句最容易混的：**cell 下标和 pos 是两套坐标系**。cell 下标是"这块缓存里第几个格子"的物理槽位编号（0 ~ kv_size-1），pos 是"这个 token 在对话里排第几位"的逻辑位置。拿 3.0 节例子的前半段看：

```
cell 下标 i:  0    1    2    3    4    5    6    7     <- 槽位编号（存储坐标系）
pos[i]:      10   11   12   -1   -1   -1   -1   -1    <- token 位置（模型坐标系）
```

两者靠映射关联：`find_slot` 决定"pos=10 的 token 放进 cell 0"，此后元数据层记下 `pos[0] = 10`，数据层把它的 K 向量写进张量第 0 行。之后 attention 想读 pos=11 的历史时，先查元数据反找到"它在 cell 1"，再去取张量第 1 行。

为什么必须分开两个编号？因为 **pos 会变、槽位不会搬**：

- 滑窗删除后，cache 里剩的是 pos=5,6,7... 的 token，但它们还待在原来的 cell 里不动；
- cell 复用：cell 0 的旧 token 被淘汰后，新的 token（可能 pos=50）直接覆盖写进同一个 cell 0；
- K-shift（第 7 节）本质就是在批量修正这套映射关系（每个 cell 的 pos 加/减一个偏移）。

这做了职责分离：
- **数据层**只管"这个位置存了什么向量"——纯大块张量，由 ggml 后端管理显存/偏移，读写走计算图（`cpy_k`/`get_k` 等图节点）。
- **元数据层**只管"这个位置归谁、是空的还是占的、pos 是几"——纯 host 端 STL 容器，不带 ggml 张量，CPU 上的 O(1) 或 O(log n) 操作。

`find_slot` 查元数据找空位，`apply_ubatch` 更新元数据标记占用，`cpy_k`/`cpy_v` 往数据层张量写值，`get_k`/`get_v` 从数据层张量读视图——所有操作的分工都基于这个分离。`v_cells` 的类型是 `llama_kv_cells_vec`（`llama-kv-cells.h:535`），就是 `std::vector<llama_kv_cells>`，在构造函数 `:156` 处按 `n_stream` 分配，每个 stream 一份。

#### 用一个具体例子把两层摊开看

设 `n_embd_gqa = 4`（好画图，真实模型是几千）、`kv_size = 8`、单层单 stream。喂给模型一个 batch：**3 个 token，都是 seq s0，pos 分别为 10、11、12**（不是从 0 开始很关键——pos 是模型坐标系的 token 位置，cell 下标是 cache 存储槽位编号，两者本来就是两码事）。`find_slot` 从 head 游标找到空闲 cell 0~2，之后：

**元数据层 `v_cells[s]`——CPU 端的 STL 容器，记录"槽位的归属账本"：**

```
used   = {0, 1, 2}          // 只有 0~2 被占
pos    = [10, 11, 12, -1, -1, -1, -1, -1]
                          // cell 0 存的是 pos=10 的 token，cell 3 还是空的
seq[0] = {s0}  seq[1] = {s0}  seq[2] = {s0}   // 其余 bitset 为空
```

注意这里面**没有一个浮点数**——它不关心 K/V 向量的内容是什么。

**数据层 `layers[il].k` / `.v`——GPU 显存里的一大块连续 buffer，记录"每个槽位存的向量值"：**

```
shape `{n_embd_gqa=4, kv_size=8, n_stream=1}`（ggml ne 顺序，ne[0]=n_embd_gqa 连续），按行存：

row 0:  k(pos=10 的那个 token) = [0.23, -1.7, 0.05, 8.9]   <- cpy_k 写进来的
row 1:  k(pos=11 的那个 token) = [-0.6, 0.01, 2.3, -5.1]   <- cpy_k 写进来的
row 2:  k(pos=12 的那个 token) = [1.1,  0.9, -0.02, 0.7]   <- cpy_k 写进来的
row 3~7: 垃圾值（上次遗留下的旧数据）
                                       // row 3 明明还有残留值，
                                       // 但元数据说它是空的 -> 就是空的
```

注意这张表里**没有任何"这是谁的、pos 是几"的信息**——ggml 只认 shape 和字节偏移。

**桥接规则**：cell 下标 `i` 同时是元数据的下标和数据层的行号。attention 读 pos=11 的历史 K 时，先在元数据层反查到"pos 11 在 cell 1"，再去数据层取 `layers[il].k` 的第 1 行；写入也对称——落到哪个 cell 由元数据决定（`apply_ubatch` 先记好账），数值由计算图的 `cpy_k` 按同一行号写进显存。

这个例子还能看出两层分离带来的两个现象：
- **cell 3 有脏值但有效**：张量是复用的 buffer，回收只清元数据（`pos[i] = -1`、`used.erase(i)`），不清显存。下次有新 token 分到 cell 3 时直接整个覆盖写。
- **swap 两个 cell 只需要动元数据吗？不行**——数据层的向量值不会跟着搬（搬显存太贵），所以"重排/滑窗"要么靠改 pos 元数据 + 对 K 做 K-shift 重算（第 7 节），要么干脆保持物理行不动、逻辑上记着新的对应关系。

搞清了这个大图，下面表格里的概念就和源码对得上了：

| 概念 | 含义 | 源码对应 |
|---|---|---|
| **cell** | cache 的最小单元，一个位置放一组 K/V | `llama_kv_cells`（`llama-kv-cells.h:32`）里的一个下标 `i` |
| **slot** | 一个 sequence 一次 ubatch 占用的 cell 集合（通常连续） | `slot_info.idxs[s]`（`llama-kv-cache.h:34`） |
| **sequence** | 一条独立对话/推理流，由 `llama_seq_id` 标识 | `seq[i]`（`bitset<LLAMA_MAX_SEQ>`，`llama-kv-cells.h:489`） |
| **stream** | 可并行处理的独立缓存流（一份独立 K/V 张量） | `n_stream`，构造函数 `:98` |
| **head** | 每个 stream 当前「写入游标」位置，找空 cell 的起点 | `v_heads[s]`（`llama-kv-cache.h:267`） |

### 3.1 总体视角：`llama_kv_cache` 在整个推理流程里的位置

上面把类的内部拆清了，但还要回答一个更靠前的问题：**谁持有它、谁驱动它、什么时机动它**。在当代代码里，cache 不是被上层 API 直接调用的，而是隔了一层 **memory 抽象**。完整链条如下：

```
llama_context
   │ owns std::unique_ptr<llama_memory_i> memory      (llama-context.cpp:464)
   │     dense 常规模型  -> new llama_kv_cache(...)    (llama-model.cpp:2209)
   │     MLA / 混合架构  -> llama_kv_cache_dsa / llama_memory_hybrid / ...
   │
   │ 每次 decode 时：
   │   1) memory->init_batch(...) -> 一个 llama_kv_cache_context   (llama-kv-cache.cpp:711)
   │         └─ 内部：
   │            balloc.split_*(n_ubatch) 把大 batch 切成若干 ubatch      (:720)
   │            prepare(ubatches) -> 对每个 ubatch 跑 find_slot 找空位   (:760)
   │            产出 { sinfos, ubatches } 塞进 context                 (:741)
   │         （只"规划"验证装不装得下，此时还没真写 cache；装不下返回
   │            FAILED_PREPARE 让上层缩短 batch 重试，见 llama-context.cpp:1779-1800）
   │
   │   2) do {                                        (llama-context.cpp:1821)
   │        ubatch = mctx->get_ubatch()                    取当前子批
   │        mctx->apply() -> kv->apply_ubatch(sinfo,ubatch) 真正落元数据 (:2546)
   │        process_ubatch -> model.build_graph(gparams)  构图用到 get_k/get_v/cpy_k/cpy_v
   │        res->set_inputs(&ubatch)                      从 host 填 k_idxs/v_idxs 等数值
   │        计算 / 取 logits
   │      } while (mctx->next())                          切到下一个 ubatch
```

几个要点：

- **谁是持有者**：`llama_kv_cache` 不再被 decode 代码直接触碰。`llama_context` 持有抽象的 `llama_memory_i`（`llama-memory.h:73`），dense 模型创建时给它的就是 `llama_kv_cache` 实例（`llama-model.cpp:2209`）。这样 LLM 的「记忆」可以整体替换成别的实现（MLA 用 `llama_kv_cache_dsa`、复用窗口用 `llama_kv_cache_iswa`、混合架构用 `llama_memory_hybrid`），解码主循环一行都不用改。

- **驱动者是一个窄接口的"状态机"**：`init_batch` 返回的 `llama_kv_cache_context`（`llama-kv-cache.cpp:2489`）实现了 `llama_memory_context_i`（`llama-memory.h:51-67`），只暴露 `apply()` / `next()` / `get_ubatch()` 三个极窄方法。decode 主循环对这个接口的类型一无所知，只是机械地「逐个 ubatch 应用、往前走」。本节和第 4 节讨论的 `find_slot` / `apply_ubatch` / `update` 全部被封在这层接口后面。

- **规划与落盘解耦**：`init_batch` 阶段是**只读规划**——`prepare`（`:760`）对每个 ubatch 只跑 `find_slot` 找空位、把旧 cells 状态压栈、最后**再恢复**（`:807`）。相当于先"试座"确认 batch 放得下，**真正写 cache 要等 `apply()`** 才发生。这就是 `llama-server` 收到超长请求时能快速返回"slot 装不下"而非跑到一半崩掉的原因。

- **batch 之前的"还债"通道**：decode 主循环开头先 `memory_update(false)`（`llama-context.cpp:1765`）-> `init_update` -> `kv->update(lctx, do_shift, sc_info)`（`:2541`）。它把上一轮积压的、不适合在每条 ubatch 里做的事集中处理：context 滑窗产生的 `has_shift` 触发 K-shift 重算（第 7 节），以及跨 stream 的 `seq_cp` 真实数据拷贝。

- **与 attention 图的接线**：`build_graph` 收到的 `gparams.mctx` 就是这个 context（`llama-graph.h` 里 `llm_graph_input` 保存着对它的引用）。每层注意力通过它调 `get_k/get_v`（读历史视图）和 `cpy_k/cpy_v`（写新 token），算出的 k_idxs/v_idxs 再经 `set_inputs` 从 host 填进图——这就是第 6 节要展开的读/写路径。

> 与第 4 节的对照：第 4 节讲的是「一个 batch 在 cache 内部的生命周期」（分配->写入->读取->回收），本节讲的是「cache 在 decode 整体骨架里被谁、以什么节奏调用」——一个向内看、一个向外看。

### 3.2 数据结构：`llama_kv_cells`

上面说的元数据层就是 `llama_kv_cells`。它的关键字段（`llama-kv-cells.h:459-499`）：

```cpp
bool                          has_shift;   // :459  pos 是否被 seq_add/seq_div 改过，待 K-shift 重算
std::set<uint32_t>            used;        // :462  哪些下标非空（O(log n) 查最小/最大）
std::vector<llama_pos>        pos;         // :464  每个下标对应的 token 位置（-1 表示空）
std::vector<llama_kv_cell_ext> ext;        // :467  2D 位置（M-RoPE 用，如 Qwen2-VL）
std::vector<llama_pos>        shift;       // :484  累积 position 平移量（滑窗/缩放用）
std::bitset<LLAMA_MAX_SEQ>    seq[];       // :489  每个下标被哪些 sequence 占用（一 cell 可多 seq 共享）
std::map<llama_pos, int>      seq_pos[LLAMA_MAX_SEQ]; // :499 反向索引：seq -> 它在 cache 里的所有 pos
```

要点：
- `pos[i] == -1` 表示空 cell；`used` 集合与 `pos` 保持同步。
- **一个 cell 可以被多个 sequence 同时共享**（`seq[i]` 是 bitset）。典型场景：两条 sequence 共享同一段 prefix prompt，那段 prefix 只存一份 K/V。
- `seq_pos[s]`（`:499`）是反向索引，给 `seq_pos_min/max`（`:334` / `:349`）用，O(log n) 查某 sequence 在 cache 里的最小/最大位置 -- `find_slot` 判 SWA 淘汰时要用。

### 3.3 n_stream：unified 与 non-unified 的分水岭

构造函数初始化列表里这一行（`llama-kv-cache.cpp:98`）：

```cpp
n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max),
```

加上紧跟的断言（`:149`）：

```cpp
GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);
```

**先厘清 seq 和 stream 的分工**：seq（`llama_seq_id`）是 API 层的**逻辑身份**——一条推理流的归属标识，公开操作（prompt 写入、`seq_rm/cp/keep/add/div`）都认它，它不关心数据放在哪；stream 是 cache 内部的**物理分区**——一组独立的 cells 池（`v_cells[s]`）+ K/V 张量的第 `s` 个外层切片。两者靠 `seq_to_stream` 映射表桥接（`:162-167`）：unified 时所有 seq 都映射到 stream 0，哪个 cell 归谁由元数据 `cells.seq[i]` bitset 记账；non-unified 时 `seq_to_stream[s] = s` 一一对应。cache 内部所有按 seq 寻址的操作都先查这张表再落到具体池子（如 `v_cells[seq_to_stream[seq_id]]`，`:409`）。

于是两种模式的本质区别只有一条：**元数据层有几组独立的 cells**。

- **unified（单池）**：`n_stream = 1`，全部 sequence 共享同一份 K/V 张量与 cells 池，容量动态分配、cell 可被多 seq 共享（见 3.5 节 prefix 共享的例子）。
- **non-unified（逐流隔离）**：`n_stream = n_seq_max`，每个 sequence 一份独立的张量切片与 cells，KV 物理隔离、互不挤占。

两种模式二选一，所以有上面的断言。K/V 张量统一按 `ne = {n_embd_gqa, kv_size, n_stream}` 三维分配（`:245`/`:246`），unified 时第三维就是 1，退化为二维 `{n_embd_gqa, kv_size}`；此外每个 stream 还会预建好 2D 视图 `k_stream[s]`（offset 为 `s*k->nb[2]`，`:254-257`），即上文「数据层第 i 行」桥接的具体实现。

#### 补充：两种模式的效果差别

三个层面的答案完全不同：

| 层面 | 差别 |
|---|---|
| 数学正确性 | **零差别**——同样输入产出同样 logits，区别只是内存组织方式 |
| 单序列（`n_seq_max=1`） | **无感**——`n_stream` 都是 1，两模式退化为同一物，日常 CLI 用户感知不到这个开关 |
| 多序列并发服务 | 差别显现，但集中在**容量管理**而非计算速度 |

多序列场景逐项对比：

| 维度 | unified | non-unified |
|---|---|---|
| 容量分配 | 公共池动态分配，空闲 slot 的额度可被长上下文借用 | 静态切分 `n_ctx/n_seq_max`，用不完就是浪费 |
| 空闲 slot 清理 | 支持（`server-context.cpp:1681` 对 non-unified 直接 return） | 不支持 |
| 组批方式 | `split_simple`：token 可来自任意序列自由混批（`:722`） | `split_equal`：要求各流凑出等量 token 的规整形状 |
| KV fork | 共享 prefix 零成本 | 跨流 `seq_cp` 须真实拷贝（`:837` 的断言标明这是 non-unified 专属路径） |

性能上各有甜点区但幅度依赖后端与负载：大量共享前缀/动态配额 -> unified 占优；彼此独立的长序列高并发 -> 规整切片 + 连续访存，non-unified 可能更快。无法静态裁决，可用 `-kvu/-no-kvu` 开关配合 `batched-bench` 在自己的环境实测。

#### 补充：这个开关的演化史

- **2025-07 之前**：只有单池（unified 是唯一形态，当时还没有 stream 概念），靠 cell 元数据的 seq bitset 区分归属。
- **#14363「llama : add high-throughput mode」（2025-07）**：引入 multi-stream（迭代中参数名从 attn_streams -> kv_split -> kv_unified 反复改），并新增 `kv_unified` 参数。`common/common.h:558` 的默认值至今是 `false`——按原始设计意图，n_seq_max > 1 且各序列不共享大前缀时关掉 unified 性能更好。
- **#16736「server : support unified cache across slots」（2025-11）**：server 槽位收敛回 unified——slot 数为 auto 时强制开启（`tools/server/server.cpp:110-113`），并暴露 `-kvu/--no-kvu` 双向开关（`common/arg.cpp:1350-1357`）；perplexity 等单序列评测工具也强制 true。

所以今天的实际分工是：server 主路径 unified，multi-stream 变成保留的性能逃生通道，**而不是 unified 属于 legacy**——恰恰相反，老的单池代码已在重构中被多流基建吸收，unified 只是 `n_stream = 1` 的退化特例。

#### 补充：为什么不干脆删掉 non-unified？

直觉上 unified 明确省显存、性能也不差，应该只留一个。但「删除」省不了什么：`v_cells[s]` / `k_stream[s]` / `seq_to_stream` / `split_equal` 这些多流基建是两种模式共用的本体，真正能删的只有构造函数里的一个三元分支外加几处 `if (!kv_unified)`。要付出的代价却不小：改动公开 API 字段（`llama.h` 的 `kv_unified`）、失去按负载 A/B 实测的能力、收益远小于风险。项目对此类分歧的一贯做法是「改默认值 + 上层工具强制」，而非物理删码——server 已经完成这一步，flag 最终归宿大概是降级为高级选项，但在有用户报告非 unified 于其负载下更快之前，留着它是低成本选择。

### 3.4 head 游标：指向哪里，什么时候动

表格里的 head 值得单独展开。**head 不是指针，就是一个 `uint32_t` 的 cell 下标**（`std::vector<uint32_t> v_heads`，`llama-kv-cache.h:267`，每个 stream 一份）。它指向的是：**下次 `find_slot` 找空位时从哪个 cell 开始搜**。接着 3.0 节的例子说：

```
下标:    0    1    2    3    4    5    6    7
pos:     10   11   12   .    .    .    .    .
                          ^
                    v_heads[s] = 3（下一个空闲候选位）
```

head 在三个时机被移动：

1. **写入后往前推**——`apply_ubatch` 结尾把 head 移到本次占用区间的末尾（`llama-kv-cache.cpp:1176-1181`）：

```cpp
// move the head at the end of the slot
for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
    auto & head = v_heads[sinfo.strm[s]];
    head = sinfo.idxs[s].back() + 1;
}
```

上例写完 cell 0~2 后，head 从初始的 0 推进到 3。

2. **释放出空洞时往回拉**——`seq_rm` / `seq_keep` / `seq_add` 删掉一些 cell 后，如果被释放的下标比当前 head 还靠前，就把 head 拉回到那个新空洞（`llama-kv-cache.cpp:412-429`，三处模式相同）：

```cpp
// If we freed up a slot, set head to it so searching can start there.
if (new_head != cells.size() && new_head < head) {
    head = new_head;
}
```

目的是让 head 始终落在"最值得优先复用的空位"上。

3. **查找时的局部启发式**——`find_slot` 里取 `head_cur = v_heads[s]` 只是局部副本；如果 head 前面累积的空闲 cell 够多（`head_cur > cells.get_used() + 2*n_tokens`），干脆回卷到 0 开始搜，优先填满 cache 头部的碎片（`llama-kv-cache.cpp:1010-1016`）。搜索到尾部就绕回头部循环。

所以准确说：**head 指向"本轮追加写入之后、下一轮大概率可用的位置"**——unified 缓存顺序填词时它就是"写游标"（例子的 pos 也对得上），但它不保证指向的位置真的为空，真正的空/占判断每次都靠元数据层的 `pos[i] == -1` 现查。这也解释了上面表格里那句"找空 cell 的起点"——是搜索起点，不是承诺。

另外注意 `clear()` 会把所有 head 归零（`:382`），`seq_cp` 复制序列时连 head 也一起复制（`:545`）——head 本质上是元数据层的一部分，数据层张量对它一无所知。

### 3.5 串起来：两条序列，其中一条被回收

假设 `n_stream = 1, kv_size = 8`，两条 sequence `s0, s1` 同时推理。一开始 s0 写满 0~4，s1 复用前 2 个 prefix cell（共享 prompt）后写到 5~7：

```
下标:    0       1       2      3      4      5      6      7
pos:     0       1       2      3      4      5      6      7
seq[i]: {s0,s1} {s0,s1}  {s0}   {s0}   {s0}   {s1}   {s1}   {s1}
         └──共享 prefix──┘     └─s0 独占─┘    └──s1 独占──┘
```

现在 s0 上下文超限要滑窗，删掉 `s0` 的 pos [0, 2)：

- `seq_rm(s0, p0=0, p1=2)`（`:392`）：对 cell 0、1 调 `cells.seq_rm(i, s0)`（`llama-kv-cells.h:238`）。
- cell 0、1 同时被 s0 和 s1 占用，`seq_rm` 只清掉 s0 那一位，bitset 仍非空 -> cell **不**变空，K/V 张量里那两行**保留**（s1 还要用）。
- 如果之后 s1 也删了同一区间，bitset 才清零、cell 才真正回收进 `used` 集合外。

这就是「共享 prefix 省 cache」的实现本质：靠 bitset 多 sequence 标记 + 引用计数式的回收。

把单个 cell 的一生画成状态迁移（括号里是 `seq[i]` 位集的取值）：

```mermaid
stateDiagram-v2
    [*] --> Empty: 初始
    Empty --> S0: apply_ubatch 写 token<br/>seq={s0}
    S0 --> S0: 继续写 s0 的新 token
    S0 --> Shared: seq_cp(s0 -> s1)<br/>seq={s0,s1}
    Shared --> S1: seq_rm(..., s0)<br/>seq={s1}
    Shared --> S0: seq_rm(..., s1)<br/>seq={s0}
    S1 --> Empty: seq_rm(..., s1)<br/>位集清空
    S0 --> Empty: seq_rm(..., s0)
    Empty --> Recycled: find_slot 重新选中
    Recycled --> [*]
    note right of Shared: K/V 数据行只有一份<br/>两个 seq 读同一行
    note right of Empty: 只有位集为空才算真正空闲<br/>cells.is_empty(i)
```

三条规则对应三个动作：

| 动作 | bitset 变化 | K/V 数据行 | 典型场景 |
|---|---|---|---|
| `apply_ubatch` 写新 cell | 从空到 `{seq}` | 新写入 | 每轮 decode |
| `seq_cp(src, dst)` 同 bank | 加 dst 位（K/V 不动） | 仍一份 | prompt cache 复用、beam 分叉 |
| `seq_rm(seq, [p0,p1))` | 摘掉 seq 位；空了才回收 | 位集非空则保留 | 滑窗、请求结束 |

图中最反直觉的一条是 `Shared -> S1`：删掉 s0 后 cell **没有**变空，因为 s1 还在用。如果实现按「seq_id 单一归属」存 cell（比如每行只记一个 owner），这个 cell 要么被误删（s1 输出崩），要么得复制一份（丧失共享收益）。bitset 是同时支持「共享」与「引用计数回收」的最小结构。

## 4. 一次推理的 cache 生命周期

```
初始化   llama_kv_cache(...) :80   按 layer 创建 K/V 张量，分配 buffer
  │                                 (per-buft 建 ggml ctx，支持跨后端放置)
分配     find_slot(ubatch) :907    找个可用的 slot（空闲/可复用 cell）
  │
写入     apply_ubatch :1106         本次 batch 的 token 落到对应 cells
  │         └─ 构图里 cpy_k/cpy_v :1291/1326  -> ggml_set_rows 写进 cache 张量
  │
读取     (attention) get_k/get_v :1239/1259  -> ggml_view_4d 取整段历史 K/V 视图
  │
回收     update() :826 / seq_* 系列   上下文超限时回收最旧的 cell
```

#### 4.1 完整调用链：写新读旧

上面是高层视角。展开到函数级，一次 `llama_decode` 的 KV 相关路径是：

```text
llama_decode                      llama-context.cpp:4054
 `- ctx->decode                             :1680
    |- balloc->init 失败 -> -1              :1731
    |- memory_update(false)                 :1766   # 先处理挂起的 shift/copy
    |   `- init_update :768 -> mctx->apply :792
    |        `- kv->update :826              # 执行 copy / K-shift
    |- init_batch :1771                      # 切 ubatch
    |   `- split_simple/split_equal :722 -> prepare :760
    |        `- find_slot :778               # 只读预演，不改 cells
    |        `- apply_ubatch :801 -> 回滚 :807
    |- do { process_ubatch :1843
    |     |- mctx->apply :1305 -> apply_ubatch :2546   # 正式落元数据
    |     |- build_graph :1337 -> build_attn :2311
    |     |    |- cpy_k :2349 / cpy_v :2350   # 写 cache
    |     |    `- get_k :2356 / get_v :2357   # 读全量历史
    |     `- graph_compute
    |   } while (mctx->next())
    `- 失败: memory->seq_rm(...) :1865 -> 返回 2/-2/-3 :1868
```

| 函数(file:line) | 输入 | 输出/副作用 | 由谁调用 |
|---|---|---|---|
| find_slot (:907) | ubatch, cont | 返回 `slot_info{s0,s1,strm[],idxs[][]}`；const，不改 cells；失败返回空 `{}` | prepare :778 |
| apply_ubatch (:1106) | sinfo, ubatch | 写 cells 的 pos/seq/ext；无返回值；覆盖前 `rm` 旧 cell (:1137) | prepare :801（预演后回滚）、apply :2546（正式） |
| set_input_k_idxs (:1449) | dst, ubatch, sinfo | host 填 `k_idxs[s*size+i] = strm[s]*kv_size + idxs[s][i]` (:1460) | build_attn |
| cpy_k / cpy_v (:1291/:1326) | 当前 K/V, k_idxs | 返回 `ggml_set_rows` 节点，无 host 副作用 | build_attn :2349-2350 |
| get_k / get_v (:1239/:1259) | il, n_kv, sinfo | 返回只读 `view_4d`，不拷贝 | build_attn :2356-2357 |
| update (:826) | lctx, do_shift, sc_info | 执行 copy / K-shift，返回 updated(bool) | apply :2541 |
| decode (:1680) | batch | 0 成功 / 1 slot 不足 / 2 aborted / -2 初始化失败 / -3 计算失败 | llama_decode :4057 |

注意：当前源码没有 `llama_kv_cache_update` 这个 API，挂起的 shift/copy 走 `memory_update -> init_update -> kv->update`。

#### 4.2 实例：2 条 sequence 共享一个 ubatch

假设 unified cache（注意默认是 `kv_unified=false`）、kv_size=8、cache 初始为空，ubatch 含 3 个 token：seq0 的 pos 5/6、seq1 的 pos 3。

- find_slot：单 stream 下找 3 个连续空 cell -> `s0=s1=0`，`idxs[0]={0,1,2}`
- apply_ubatch：cell0 pos5 seq{0}、cell1 pos6 seq{0}、cell2 pos3 seq{1}
- set_input_k_idxs（unified，strm=0）：`k_idxs=[0,1,2]`
- get_k：`n_kv = min(8, max(256, PAD(3,256))) = 8`，返回 `[n_embd_head_k, n_head_kv, 8, 1]` 视图，只有 0..2 有效，其余由 kq_mask 屏蔽

```
cell idx:   0     1     2    3..7
pos:        5     6     3     -
seq:       {0}   {0}   {1}    -
k_idxs:   [0, 1, 2]
```

非 unified 时 seq0/seq1 各占一个 stream，`k_idxs = [cell_a, 8+cell_b]`；而且 `split_equal` 要求各 seq 的 token 数相等，题设的 3 个 token 需拆成两个 ubatch 才能跑。

#### 补充：ubatch 是什么？为什么能按 batch 算 QKV，更早的 token 怎么参与？

**ubatch = micro-batch（微批）**：一次真正送进计算图的那一小批 token。推理时可能一次喂了很大的 batch（`n_batch`），但受显存/对齐限制，一次图计算装不下，`split_simple/split_equal`（`llama-kv-cache.cpp:722`）把它切成若干份 `n_ubatch` 大小逐份跑，这一"份"就是 ubatch。每个 ubatch 的 token、pos、seq_id、output 都由 `llama_ubatch`（`llama-batch.h:15`）装载。

**为什么能按 batch 算 QKV？** 因为 QKV 投影是**逐 token、彼此独立**的：

```
k[t,:] = W_k · h[t,:]      (对每个 t)
```

`h[t,:]` 只取决于 token `t` 自己，不依赖别的 token。把一串 token 的 hidden 排成 `{n_embd, n_tokens}` 矩阵，一次 `mul_mat(W_k, h)` 就同时算完所有 token 的 K——token 数就是矩阵乘法的 batch 维（对应 `01` 笔记里 Q/K/V reshape 成 `{n_embd_head, n_head, n_tokens}` 的 `n_tokens`）。所以**同一 ubatch 所有 token 的 Q/K/V 是一次 GEMM 一起算的**，天生可批量。

**更早的 token 怎么参与？** 靠 cache，流程是交替的：
- 当前 ubatch 的 token：算 Q/K/V -> 新 K/V **写入 cache**（`cpy_k/cpy_v`）。
- 更早 token（来自之前的 ubatch/prompt）：K/V 早已算好**躺进 cache，不被重算**（重算就退回本笔记开头的 O(N²)）。
- 注意力：`Q_new · K_allᵀ`，`Q_new` 来自当前批，`K_all` 是 `get_k`（`:1239`）从 cache **读出的全部历史**（含当前批刚写的 + 更早缓存的）。

一句话：**投影是逐 token 独立可批量；只有注意力才需要看别的位置，而注意力读的是 cache 里已算好的 K/V。** 上面那个逐 ubatch 的 `do { ... } while(next())` 循环能成立，正是靠"写新读旧"这条主线。

## 5. find_slot：贪心找连续空闲 cell

`find_slot`（`:907`）的核心目标：为本次 ubatch 的 `n_tokens` 个 token，在每个用到的 stream 里找 **连续的** `n_tokens` 个可用 cell。简化伪代码：

```
head_cur = v_heads[stream]                       # 上次写完后的游标
if head_cur > used + 2*n_tokens:                 # 前面空太多 -> 从头开始找（:1014）
    head_cur = 0

n_test = cont ? n_tokens : 1                     # cont=true 需要连续 n_tokens 个
while n_tested < cells.size():
    for i in [0, n_test):
        idx = head_cur + i
        can_use = cells.is_empty(idx)            # 空的最优先
        if not can_use and cells.seq_count(idx) == 1:
            # 只被一个 seq 占 + 该 cell 已被 SWA 屏蔽 -> 可覆盖
            if is_masked_swa(pos_cell, seq_pos_max(seq_id_cell) + 1):
                can_use = true
        if can_use: idxs.push(idx) else break    # 不连续就跳出重来
    if idxs.size() == n_tokens: break
    idxs.clear(); head_cur += n_test             # 往后挪再试
```

**为什么必须连续？** 后面 `cpy_k` 用 `ggml_set_rows` 一次性把 `n_tokens` 行写进 cache 张量，`k_idxs` 是长度为 `n_tokens` 的一维数组（`:1385`），写入位置由数组下标顺序决定 -- 如果 cell 不连续，k_idxs 就得是不规则数组，而下游 attention 取 K 时也是按 `[0..n_kv)` 连续取（见下节 view_4d）。连续布局让「写」和「读」都能用最简单的 stride 算地址，避免 scatter/gather。`slot_info::is_contiguous()`（`llama-kv-cache.h:77`）就是用来快速判断是否连续的。

**SWA 复用**：上面 `is_masked_swa` 那条分支是滑窗注意力的优化 -- 某 cell 的 pos 已超出当前序列的 SWA 窗口，对 attention 不可见，那它的物理位置可以直接被新 token 覆盖，不必先 `seq_rm`。

## 6. 关键读/写路径（对齐 `02` 的 attention 备忘录）

### 6.1 写：`cpy_k` / `cpy_v`（`:1291` / `:1326`）

```cpp
// cpy_k 简化版（:1291）
k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, ...)  // 当前 token 的 K
return ggml_set_rows(ctx, k, k_cur, k_idxs);                  // 把 k_cur 每行写到 k 的 k_idxs[i] 行
```

- **为什么写 cache 也是图节点？** `ggml_set_rows` 是 ggml op，和 `ggml_mul_mat` 一样是计算图里的一个节点。这意味着它由后端 scheduler 调度执行（可在 GPU 上跑）、可参与复用图、可与前后 op 融合。把"写 cache"建模成图节点而不是 host 端 memcpy，是为了让 cache 写入和 attention 计算在同一张图里、由同一调度器安排，避免 host-device 来回拷。
- **`k_idxs` 怎么来？** 由 `build_input_k_idxs`（`:1382`）在构图阶段创建为一个 `ggml_set_input` 的 I64 一维张量（占位），真正填值是在 `set_input_k_idxs`（`:1449`）里 -- 那里把 `sinfo.idxs[s]`（`find_slot` 找到的 cell 下标）加上 stream 偏移 `s*kv_size` 写进去。也就是说，**下标是 host 端填的，但写入动作是 device 端做的**。

### 6.2 读：`get_k` / `get_v`（`:1239` / `:1259`）

```cpp
return ggml_view_4d(ctx, k,
    /* ne0 */ n_embd_head_k,                         // 每头维度
    /* ne1 */ n_head_kv,                             // KV 头数
    /* ne2 */ n_kv,                                  // 取多少个 token 位置
    /* ne3 */ ns,                                    // 多少个 stream (s1-s0+1)
    /* nb1 */ row_size(type, n_embd_head_k),         // 一个 head 的 stride
    /* nb2 */ row_size(type, n_embd_k_gqa),          // 一个 token 的 stride (跨所有 KV head)
    /* nb3 */ row_size(type, n_embd_k_gqa * kv_size),// 一个 stream 的 stride
    /* off  */ ... * sinfo.s0);                      // 起始 stream 偏移
```

四维含义：

| 维 | 大小 | 含义 |
|---|---|---|
| ne0 | `n_embd_head_k` | 单个 head 的特征维（Qwen2.5-0.5B 是 64） |
| ne1 | `n_head_kv` | KV 头数（GQA 下远小于 `n_head`，如 2） |
| ne2 | `n_kv` | 取的 token 数（padded 到 `max(n_pad, 256)` 的倍数，`get_n_kv` `:1223`） |
| ne3 | `ns = s1 - s0 + 1` | 涉及的 stream 数（unified 下通常 1） |

**为什么零拷贝可行？** `ggml_view_4d` 只构造一个新张量对象，`data` 指针指向原 `k` 张量的某段偏移，`nb[1..3]` 给出跨 head / 跨 token / 跨 stream 的 stride -- 不需要拷数据。之所以能这样，是因为 K/V 张量从构造（`:245` / `:246`）时就按 `ne = {n_embd_gqa, kv_size, n_stream}` 三维分配，head / token / stream 在内存里是规则 stride 的，任何子集都能用 stride 描述。

V 的逻辑分两套（`:1259`）：`v_trans == false`（FA 路径）走和 K 类似的 view_4d；`v_trans == true`（非 FA，V 在内存里转置存放）维度顺序变成 `{n_kv, n_head_kv, n_embd_head_v, ns}`，对应 `v_idxs` 也要按转置布局算偏移（`set_input_v_idxs` `:1480` 起的双重循环就是干这个的）。

## 7. 上下文回收：`seq_*` 系列

当上下文超限或要管理多 sequence，`update()`（`:826`）协调下列操作腾出空间：

| 函数 | 行号 | 作用 | 典型使用场景 |
|---|---|---|---|
| `seq_rm`   | `:392` | 删除某 sequence 在 `[p0, p1)` 位置的 cell | 上下文滑窗：删最旧一段再 `seq_add` 平移 |
| `seq_cp`   | `:460` | 把 src sequence 的 cell 标记也给 dst（同 stream 仅改 bitset；跨 stream 才真拷数据，`:515` 起排队到 `update` 里执行） | beam search 分叉、并行采样复制 prefix |
| `seq_keep` | `:552` | 只保留指定 sequence，其它全清 | beam search 收敛后只留最优那条 |
| `seq_add`  | `:579` | 把某 sequence 所有 cell 的 pos 加一个 shift | 滑窗后把剩余 token 平移回 0 附近 |
| `seq_div`  | `:629` | 把 pos 除以 d | 某些长上下文外推策略（如 POS 缩放） |

注意 `seq_add` / `seq_div` 只改 `pos[]` 元数据，**K/V 张量本体不动** -- 但 RoPE 是位置相关的，pos 变了 K 也得跟着重算，所以会置 `has_shift = true`（`llama-kv-cells.h:422` / `:455`），`update()` 检测到后调用 `build_graph_shift`（`:881`）跑一遍 K-shift 重算所有受影响 cell 的 K。

#### 7.1 数值走算：为什么 pos 一改，K 必须重算？

这是初学者最常"看不懂"的一句：**K/V 张量本体明明没动，你只是把 pos 元数据从 5 改成了 2，凭什么要重算 K？** 答案是 RoPE 把位置"焊"进了向量本身的旋转角里，光改元数据、不重算，向量里携带着的还是旧位置的旋转。

先回忆 RoPE（详见 `00b/A1` 与笔记 `01`）：对每一对特征 `(x0, x1)`，把位置 `p` 编码成旋转角 `θ(p) = p·ω`（`ω` 是该特征对的频率），然后把这个二元组当成复数 `x0 + i·x1` 旋转 `θ(p)` 度：

```
x0' = x0·cos θ(p) − x1·sin θ(p)
x1' = x0·sin θ(p) + x1·cos θ(p)
```

**关键**：这个旋转是在 attention 投影**之后**、存进 cache **之前**做的。所以 K/V 张量里存的那个值，不是原始 K，而是"已经按当时 pos 转过角的 K"。下面用一个极端简化的例子（单头、只取 1 对特征，且设该对频率恰好让每前进 1 个位置旋转 30°）看清楚。

设某个 token 的原始（project 后、RoPE 前）K 向量是 `v = [1, 0]`。它分别落在两个位置会变形成：

| 位置 p | 旋转角 θ = 30°·p | 存入 cache 的 K 向量 |
|---|---|---|
| 5 | 150° | `[cos150°, sin150°] = [-0.866, 0.5]` |
| 2 | 60° | `[cos60°, sin60°] = [0.5, 0.866]` |

现在做滑窗：`seq_add` 把这条 K 由 pos 5 平移成 pos 2（减 3）。如果**只改元数据不重算**，cache 里那行**仍然是** `[-0.866, 0.5]`（150° 的旋转），引擎却把它的"名义位置"当成 2。于是位置差全错位。

漏洞立刻体现在 attention 点积里。假设一个 Q（同样取原始 `[1,0]`、RoPE 于 pos 6，旋转角 180°）要来 attend 这条 K：

- **不重算（错的）**：Q 向量 = `[-1, 0]`（180°），K = `[-0.866, 0.5]`（150°，nomial pos 5）。点积 `Q·K = (-1)(-0.866) + 0 = +0.866` → softmax 给出一个**很强的正注意力**。
- **重算（对的）**：K 应代表 pos 2 = `[0.5, 0.866]`（60°）。点积 `Q·K = (-1)(0.5) + 0 = −0.5` → softmax 本该是**负权重（近乎忽略）**。

一个本来是 "+0.866，强 attend"、一个本该是 "−0.5，忽略"，**符号都反了**，整个注意力权重完全错乱。这就是"K 必须跟着 pos 重算"的由来。

**build_graph_shift 到底在算什么**：它不是把 K 彻底重算回原始向量再按新 pos 旋转，而是等价地**只转回位置差**。因为平移就是改变相对位置差，差值 `Δ = p_old − p_new = 5 − 2 = 3`，把已存的 K 再旋转 `−Δ·ω = −90°` 就得到正确值。验算：把 `[-0.866, 0.5]` 旋转 −90°，`x0' = -0.866·cos(-90°) − 0.5·sin(-90°) = 0 + 0.5 = 0.5`，`x1' = -0.866·sin(-90°) + 0.5·cos(-90°) = 0.866 + 0 = 0.866` → 正好得到 `[0.5, 0.866]`，即正确 pos 2 的 K。所以 `build_graph_shift` 做的事，是在图里插入 cos/sin 节点，为每个带 `has_shift` 的 cell 应用"转回 position 差"的旋转（源码里按 `llama_kv_cell` 记录的 `shift[pos]` 逐个 cell 加节点），在 GPU 上批量把 K 重算到位。

**为什么只叫 K-shift 而不是 KV-shift**：RoPE 只作用于 **Q 和 K**，`V` 从来不参与位置旋转。所以 pos 平移后需要修正的只有 K，V 存的原始投影值完全不用动 -- 这就是 `seq_add` 只触发 K-shift 的原因。这个不对称点也是面试/理解 RoPE 的常见坑。

> 为什么 V 天生不改转（不止是"代码没转"）：位置只需编码在 `Q·K` 这个"对齐平面"就够了，V 是"被权重选中拿去加权求和的内容"，若 V 也带旋转角，会把相对位置差写进内容向量、一路污染残差流与 logits。设计层面的完整论证见 `15` 笔记 §RoPE 第 6 步。

> 注意：这里管理的是「缓存**布局**」，真正的「token 是否要重算」还取决于 `llama-kv-cache-dsa.cpp` / cparams 的上下文策略。

#### 补充 1：为什么要 shift？Transformer 原始论文里没有这个操作

shift **不是 Transformer 算法的一部分，它是"有限显存里管理缓存"的工程操作**。原始论文默认 cache 无限增长、从不删除、从不重编号，所以从不需要这个"位置修补"。

一旦 cache 是有限的（`n_ctx`），上下文满了就得**腾地方**，这时对存活 token 有两种做法（做法 B 就是 llama.cpp 的 shift）：

- **做法 A：物理搬迁**（很多库的做法）：把存活 K/V 整块拷到缓存前部再改元数据。代价是**所有存活 K 和 V 都做一次 device 端 memcpy**，接近满时拷贝量很大。
- **做法 B：只改位置元数据 + 重转 K**（llama.cpp 的做法）：K/V 行**原地不动**，只把存活 token 的名义 pos 减掉被删数量（`seq_add`），host 端一次加法几乎零成本；但因为 K 里焊的 RoPE 角对应的是旧 pos，得再反着转回去（K-shift），见上文 `build_graph_shift`。相比整套 K/V 拷贝便宜得多（尤其 V 完全不用动）。

**一个关键分界**：一次滑窗 = `seq_rm`（删）+ `seq_add`（平移），处理的是**两拨不同的 token**：
- **被删的**（最旧几个）：主动放弃关注，K/V 被回收，**不重算**——重算了也没人用。
- **被平移的**（存活几个）：K/V 行**仍在 cache 里原封不动**，新 token 的 Q 照样能读出它们的 K 做 attention，这部分**零重算**，正是缓存的收益。
- shift 只是对"被平移者"做一次便宜的 **K 转角度**（不重算 V、不重跑 attention、不重做 GEMM）。

所以 KV cache 的意义一点没打折：**如果 `n_ctx` 大到从不过期、从不滑窗，从头到尾不会触发 shift**——它只在"缓存满了又要复用"时才亮起。

#### 补充 2：shift 的宽度是"上下文窗口大小"吗？

**不是。** 这是最容易踩的坑之一，两个量不能划等号：

```
n_ctx      = KV cache 总容量（能存多少位置）    → 才是常说的"上下文窗口"（llama.cpp 里就是 -c）
shift 宽度 = 缓存满时一次踢掉/平移多少最旧 token → 动态、可变的控制量，恒小于 n_ctx
```

可以类比：**`n_ctx` 是"屏幕能显示多少帧"，shift 宽度是"拖动时一次挪多少帧"**。屏幕大小（窗口）和拖动步长（shift）是两回事。

还有一个更细的"窗口"需要注意：模型训练/设计时的最大上下文（比如某模型宣称 128k，由 RoPE 频率、rope_base、预训练长度决定）与 llama.cpp 里你给 KV cache 分配的 `n_ctx` 是**算法层 vs 工程层**两个概念，不一定相等（`-c` 可以设得小于或大于模型上限）。

#### 补充 3：模型"真正运行起来"的窗口大小怎么算？

顶点结论：**实际可用窗口 = min(cache 容量, 模型支持上限)**。两个口子有一个卡住，长度就上不去。

但两头的性质不同：
- **cache 容量是硬门槛**：`-c` 定死了能存多少 K/V。若 `-c` 设得比模型上限小，则实际被 cache 卡住；若 `-c` 设得比模型上限大，超出部分就得靠 rope 外推/插值（Yarn、NTK、`rope_scaling_type` 等）补偿，**质量会衰减**。
- **模型上限是软天花板**：超出训练覆盖不是立刻报错硬顶，而是进入外推区，跑倒是能跑、质量掉。

补充一点 `n_ctx` 的来源：如果不显式 `-c`，llama.cpp 会取 GGUF 元数据里 `context_length` 的默认值当 `n_ctx`（`read_metadata("context_length", 1024)`，`llama-model.cpp`）。所以更严格地写：

```
n_ctx(实际) = cparams.n_ctx   (默认来自 GGUF metadata，可被 -c 覆盖)
有效运行窗口 = min(n_ctx(实际), 模型支持上限)，且 cache 容量是硬门槛、模型上限是软天花板
```

## 8. LLaMA 解码器与 cache 的衔接

回顾 `01/02`：每层 attention 里
- `cpy_k/cpy_v` 把**新** token 的 K/V 写入
- `get_k/get_v` 取**全部**历史

这个「写新读旧」就是 KV cache 让自回归每 token 生成开销近似 O(1)（而非 O(n) 重算）的根本原因。

## 9. 追问方向
- attn_rot（Hadamard 旋转）对 4-bit KV 的实际收益与开销，以及它和 2 节量化小节里各格式的组合效果（PR #21038）
- `find_slot` 的复用启发式（如何选最合适被顶掉的 cell）-- SWA 复用之外还有没有更细的策略？
- 上下文回收策略如何与 server 的 `SLOT_STATE` 状态机联动
- DSA cache（`llama-kv-cache-dsa.cpp`）与普通 cache 的差异（顺带：MLA 在编译/运行时还会受哪些超参影响？）
- 跨 stream `seq_cp` 排队到 `update` 执行的设计：为什么不直接在 `seq_cp` 里同步拷？
