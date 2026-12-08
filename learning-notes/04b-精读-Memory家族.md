# 04b - Memory 家族：KV / ISWA / DSA / hybrid / recurrent

> 定位：04 讲透了 dense KV cache 的 cell/find_slot/seq_*；本篇回答"为什么 04 的缓存可以被整体替换"，以及 6 种记忆实现的差异。
> 前置：04（KV cell/head/stream）、16（多序列）、01（构图）。
> 衔接：读完本篇回 16 看"多序列在不同实现下的语义差异"；读 12 看 slot 如何触发 `seq_rm/seq_cp`；读 18/19（计划）看 MTP/嵌入对记忆的特殊要求。
> 日期：2026-12-07 | 状态：完成

---

## 0. 为什么需要"记忆"抽象（衔接 04）

04 里的 `llama_kv_cache` 把每个 token 的 K/V 存进 cell，靠 `find_slot` 找位置，靠 `seq_*` 管理。但并非所有模型都长这样：

- **SWA 模型**：一部分层只看固定窗口（sliding window），窗口外的 K/V 不必按全尺寸保存；
- **Mamba/RWKV 这类 recurrent 模型**：没有"逐 token 的 K/V"，只有一个随序列推进的固定状态向量；
- **混合模型**：一部分层是 attention，一部分层是 recurrent；
- **MLA/DSA**：K/V 被压缩成 latent，且有一个额外的 indexer 缓存。

如果 `llama_context::decode()` 直接操作 `llama_kv_cache`，每加一种模型就要改主循环。所以 llama.cpp 抽出了 `llama_memory_i`：

```mermaid
flowchart TD
    CTX["llama_context"] --> MEM["llama_memory_i（抽象）"]
    MEM --> KV["llama_kv_cache<br/>dense KV（04）"]
    MEM --> ISWA["llama_kv_cache_iswa<br/>base + swa 两份 KV"]
    MEM --> DSA["llama_kv_cache_dsa<br/>MLA + indexer 两份 KV"]
    MEM --> HYB["llama_memory_hybrid<br/>attention + recurrent"]
    MEM --> HYBI["llama_memory_hybrid_iswa<br/>hybrid + SWA"]
    MEM --> REC["llama_memory_recurrent<br/>每序列一份固定状态"]
```

decode 主循环只认下面的窄接口，不知道背后是哪一种。

---

## 1. 接口契约：两套对象

### 1.1 `llama_memory_i`（持久对象，由 context 持有）

`src/llama-memory.h:73-127`：

| 方法 | 作用 |
|------|------|
| `init_batch(balloc, n_ubatch, embd_all)` | 把整批切 ubatch，并**试探**分配内存，返回一个 context |
| `init_full()` | 模拟"缓存全满"，用于预留最坏情况的计算 buffer |
| `init_update(lctx, optimize)` | 处理挂起的 shift/copy（如 seq_cp 的跨 bank 拷贝） |
| `clear/seq_rm/seq_cp/seq_keep/seq_add/seq_div` | 序列级操作（16 §5/§0.1） |
| `seq_pos_min/max` | 某序列当前最小/最大位置 |
| `memory_breakdown` | 按 buffer 类型统计显存占用 |
| `state_write/state_read` | 状态保存/恢复（待写笔记） |

### 1.2 `llama_memory_context_i`（一次 batch 的过程对象）

`src/llama-memory.h:51-67`，只有三个方法：

```cpp
bool next();                                  // 推进到下一个 ubatch，没有了返回 false
bool apply();                                 // 把当前 ubatch 的内存修改真正提交
const llama_ubatch & get_ubatch() const;      // 当前 ubatch
llama_memory_status get_status() const;       // SUCCESS / NO_UPDATE / FAILED_PREPARE / FAILED_COMPUTE
```

decode 主循环（16 §1.3）就是：

```mermaid
sequenceDiagram
    participant D as llama_context::decode
    participant M as llama_memory_i
    participant C as llama_memory_context_i
    D->>M: init_batch(balloc, n_ubatch, embd_all)
    M-->>D: context（含切好的 ubatches + 试探分配结果）
    loop 每个 ubatch
        D->>C: get_ubatch()
        D->>D: build_graph + compute
        D->>C: apply()
        D->>C: next()
    end
```

**关键设计**：`init_batch` 只"试探"（04 §4.3 的回滚语义），真正改内存要等 `apply()`。失败时返回 `FAILED_PREPARE`，decode 触发 `memory_update` 后重试。

---

## 2. 选型：`llama_model::create_memory`

`src/llama-model.cpp:2003-2222` 按架构和 hparams 选实现：

| 条件 | 实现 | 代码 |
|------|------|------|
| BERT 类 / 无 KV 的编码器 | `nullptr`（无记忆） | `:2009-2025` |
| `LLM_ARCH_DEEPSEEK32` | `llama_kv_cache_dsa` | `:2026-2042` |
| `llm_arch_is_recurrent(arch)` | `llama_memory_recurrent` | `:2053-2062` |
| hybrid 架构（非 MTP-Qwen3.5 特例） | `llama_memory_hybrid` 或 `llama_memory_hybrid_iswa`（有 SWA 时） | `:2063-2126` |
| 普通 dense + `swa_type != NONE` | `llama_kv_cache_iswa` | `:2156-2205` |
| 普通 dense | `llama_kv_cache` | `:2206-2222` |

两个特例值得记住：

- `mtp_on_hybrid_qwen35`（`:2049-2051`）：Qwen3.5/3.6 的 MTP 头是 dense attention，用普通 KV 而不是 hybrid wrapper。
- 混合架构的层过滤器（`:2066-2085`）：Falcon-H1、Nemotron-H、Qwen3.5 各自用 `hparams.is_recr(il)`/`n_ff(il)` 决定哪些层给 attention、哪些给 recurrent。

---

## 3. 逐个实现

### 3.1 dense KV（回顾 04）

`llama_kv_cache`：每个 stream 一套 `v_cells`，K/V 张量 `[n_embd, kv_size, n_stream]`。详见 04 §3、16 §5。

### 3.2 ISWA：base + SWA 两份缓存

`llama_kv_cache_iswa`（`src/llama-kv-cache-iswa.cpp`）持有两个 `llama_kv_cache`：

- `kv_base`：非 SWA 层（`filter_base = !is_swa(il)`）；
- `kv_swa`：SWA 层（`filter_swa = is_swa(il)`）。

**尺寸公式**（`:48-60`）：

```
size_base = n_ctx
size_swa  = PAD(min(size_base, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)
swa_full 时 size_swa = size_base（全尺寸 SWA，省得反复搬移）
```

数字例子：`n_ctx=8192, n_swa=4096, n_seq_max=4, n_ubatch=512`

```
unified=true : min(8192, 4096*4+512=16896) = 8192    -> SWA 与 base 同大
unified=false: min(8192, 4096+512=4608)   = 4608    -> 再 pad 到 4608（已是 256 倍数）
```

**图侧路由**（`src/llama-graph.cpp:566-598`）：每个 SWA 层用 `mctx->get_swa()` 的 k_idxs/mask，其余层用 `get_base()`；两份缓存各自维护 mask，天然完成"窗口内可见"。

**init_batch**（`:141-240`）：先试 `split_simple`（仅 unified），两份缓存都 `prepare` 成功才返回；失败再退到 `split_equal`。`seq_pos_min/max` 只查 `kv_swa`——注释说 base 是 SWA 的超集（`:120-127`）。

### 3.3 DSA：MLA + indexer 两份缓存

`llama_kv_cache_dsa`（`src/llama-kv-cache-dsa.h:11-13`）：

- `kv_mla`：缓存主 K 张量（压缩后的 latent）；
- `kv_lid`：缓存 lightning indexer 的 K；
- `n_stream = 1`（`:77`），只有 DeepSeek32 用。

`init_batch`（`src/llama-kv-cache-dsa.cpp:106-145`）对两份缓存分别 `prepare`，`assert(sinfos_mla.size() == sinfos_lid.size())`；`get_can_shift` 要求两份尺寸一致（`:150-154`）。

### 3.4 hybrid：attention 层 + recurrent 层

`llama_memory_hybrid`（`src/llama-memory-hybrid.h:16-18`）同时持有：

- `mem_attn`（`llama_kv_cache`）：给 attention 层；
- `mem_recr`（`llama_memory_recurrent`）：给 recurrent 层。

`init_batch`（`src/llama-memory-hybrid.cpp:67-110`）的切分策略：

```
embd_all                -> split_seq（按序列整段）
n_rs_seq > 0            -> split_seq（回滚快照不支持等分）
否则                     -> split_equal(n_ubatch, !unified)
```

先 `mem_recr->prepare(ubatches)`，再 `mem_attn->prepare(ubatches)`，两者都成功才返回。构图时 `mctx` 同时提供 `get_attn()` 和 `get_recr()` 两套输入（`src/llama-graph.h:497-498`）。

### 3.5 recurrent：每个序列一份固定状态

`llama_memory_recurrent`（`src/llama-memory-recurrent.h`）和 KV 完全不同的地方：

- **没有逐 token 的 K/V**。每个序列只保留一份（或 `1+n_rs_seq` 份快照）状态向量。
- 模型创建时 `mem_size = max(1, n_seq_max)`（`src/llama-model.cpp:2059`）——cell 数 = 序列数。
- 每层两份张量（`:99-101`）：

```
r: [n_embd_r, mem_size * (1 + n_rs_seq)]
s: [n_embd_s, mem_size * (1 + n_rs_seq)]
```

`r` 是 recurrent 状态，`s` 是 conv/短状态（不同架构语义不同）；`1+n_rs_seq` 是"当前状态 + n_rs_seq 份历史快照"，用于回滚。

- **不能部分删除**（`:170-190`）：Mamba/RWKV 的状态不是逐 token 可拆的。`seq_rm` 遇到部分范围时，只能借助快照回滚：`rollback = cell.pos - (p0-1)`，若 `rollback <= n_rs_seq` 就把 `rs_idx[seq]` 指到对应快照，否则返回 false。
- `init_batch`（`:407-445`）：`n_rs_seq > 0` 或 `embd_all` 时用 `split_seq`，否则 `split_equal(n_ubatch, true)`。
- 图侧通过 `get_r_l(il)`/`get_s_l(il)` 和 `s_copy` 输入参与计算（`src/llama-graph.cpp:349-373, 684-713`）。

### 3.6 hybrid_iswa

`llama_memory_hybrid_iswa`：attention 部分用 ISWA（base+swa），recurrent 部分同 3.5。模型创建时仅当 hybrid 且 `swa_type != NONE` 才选它（`src/llama-model.cpp:2087-2106`）。

---

## 4. 多序列语义对照（回填 16）

| 实现 | 每序列状态 | seq 能否共享 | seq_cp 成本 | seq_rm 部分删除 |
|------|-----------|--------------|-------------|------------------|
| dense KV | 一段 cell 集合 | 能（共享 cell，位集多位） | 同 bank 加一位 / 跨 bank 拷 K/V | 精细（按 pos 范围） |
| ISWA | 两份 KV 各一段 | 能 | 两份都要处理 | 两份分别删 |
| DSA | MLA + indexer 各一段 | 能 | 两份 | 两份 |
| hybrid | attn 段 + recurrent 状态 | attn 能共享；recurrent 不能 | 两者都要拷 | recurrent 只能整段/快照 |
| recurrent | 1 个（或 1+n_rs_seq 个）状态 | **不能共享 cell** | 复制状态向量 | 仅快照范围，否则失败 |

这解释了两件事：

1. 16 里的 `seq_cp`（n_cmpl>1）在 recurrent 上不是"共享"而是"复制状态"；
2. `try_clear_idle_slots`/`context shift` 在 recurrent 模型上可能直接失败（部分删除不被支持），所以 12 里对 hybrid/recurrent 有 `ctx_shift` 的限制提示。

---

## 5. 显存与状态：`memory_breakdown` 与 state

- `memory_breakdown()`：各实现把内部 buffer 按 buft 汇总（ISWA 是两份相加，hybrid 是 attn+recr），server 的 `/metrics` 用它。
- `state_write/state_read`：ISWA 写 base（除非 `PARTIAL_ONLY`）+ swa；DSA/hybrid 同理。状态保存的细节留给待写的"状态保存/prompt cache"笔记。

---

## 6. 常见坑

| 现象 | 原因 | 定位 |
|------|------|------|
| 切到 recurrent 模型后 context shift 报错 | 状态无法部分删除 | `src/llama-memory-recurrent.cpp:170-195` |
| ISWA 显存比预期大 | `swa_full=true` 用了全尺寸 SWA | `src/llama-kv-cache-iswa.cpp:54-60` |
| unified 模式下 ISWA 的 SWA 尺寸变大 | 公式含 `n_seq_max` | 同上 `:52` |
| hybrid 预处理失败 | attn 或 recr 任一 `prepare` 失败 | `src/llama-memory-hybrid.cpp:98-108` |
| MTP + Qwen3.5 走了错误缓存 | `mtp_on_hybrid_qwen35` 特例 | `src/llama-model.cpp:2049-2063` |

---

## 7. 学习路径

1. 先读 `src/llama-memory.h`（10 分钟，只有接口）；
2. 对照 §2 的选型表，拿一个模型（如 Qwen2.5 dense、Gemma3 SWA、Mamba recurrent）打印日志 `LLAMA_LOG_INFO` 看它选了哪个实现；
3. 读 ISWA 的尺寸公式并手算一遍；
4. 读 recurrent 的 `seq_rm`，理解"为什么只能快照回滚"；
5. 回到 16，验证多序列在不同实现下的行为差异。
