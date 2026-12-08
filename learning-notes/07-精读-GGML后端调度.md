# 精读：GGML 后端调度（ggml-backend.cpp）

> 日期：2026-08-13 | 核心文件：`ggml/src/ggml-backend.cpp`（调度器）+ `ggml-backend.h`（接口）+ `ggml/src/ggml-alloc.c`（gallocr）
> 前置：已读 `00a`（张量/计算图/后端）、`01`（构图）、`02`（Attention）、`03`（MoE），知道 `decode -> graph_compute -> ggml_backend_sched_graph_compute_async`。
> 2026-08-17 修订：扩充为初学者详细版（split/显存复用图解）。
> 2026-09-17 修订：补充总体流程图、切图 pass1/pass2 示例、执行流程图、best-fit 分配实例、MoE 合并连续段实例。
> 2026-12-08 补强：6 节点 3 split 改 Mermaid、op -> backend 判定总表（含 offload / ROPE / 强制切段）
> 衔接：CPU 后端的算子实现见 `09b`；CUDA 的融合与 split 见 `09`；MoE 权重按需搬运见 `03 §显存`。

## 0. 为什么需要调度器

`01`~`03` 构出来的计算图可能有几百个节点，每个节点都有自己希望的执行设备：

- attention/FFN 的 `mul_mat` 想跑在 GPU 上（算力高、带宽高）。
- embed/lm_head 的权重表可能太大，GPU 显存装不下，只能留在 CPU 内存。
- `02` 末尾提到的 KV-cache 写回路径，非 offload 时主动钉在 CPU。
- `03` 的 MoE 在 `n_expert` 很大时，专家权重也会溢出到 CPU/SSD。

如果只有"单后端"，要么全 GPU（装不下就 OOM），要么全 CPU（慢得不可用）。调度器解决的就是**让一张图同时跨多个后端跑**，把"放不下的部分"挪到 CPU，把"算得动的部分"留在 GPU。

但跨后端是有代价的。PCIe 4.0 x16 实测单向约 25~30 GB/s，PCIe 5.0 x16 约 50~60 GB/s；而 HBM3 显存带宽 A100 是 2.0 TB/s、H100 是 3.35 TB/s，**差 50~100 倍**。一次"GPU 算 -> 拷回 CPU -> CPU 算 -> 拷回 GPU"如果中间张量是 `ne = {4096, 1024}` 的 F16（8 MB），单次拷贝 ~0.3 ms，看似不大；但如果是 `ne = {4096, 32768}` 的 F32（512 MB），单次 ~20 ms，已经是一个 token 几十 ms 量级的大头了。所以**搬运必须省着用**。

调度器要回答的问题清单：

1. **切在哪**：相邻节点跑在不同后端时，从切换点切开。
2. **谁执行**：每个节点选一个后端（用户钉住的优先；否则按权重位置 + 后端能力选）。
3. **中间数据怎么搬**：split 之间需要跨后端拷贝时，哪些张量要拷、用什么时机（同步/异步/event）。
4. **显存怎么省**：同一时刻不同时活跃的中间张量，能否共用一块显存。

这篇笔记就围绕这四件事展开。

## 作用

把一张大的计算图（可能横跨 CPU/GPU/Metal 等多个后端）**切分成若干子图（split）**，每个子图交给能处理它的后端执行，并在 split 之间搬运中间张量。多后端混合推理的大脑。

## 调度器三步（`ggml_backend_sched_graph_compute_async`，:1889）

```
1. ggml_backend_sched_reset()         若未重置
2. ggml_backend_sched_alloc_graph()   切分图 + 分配显存/内存
      └─ split_graph()   按后端把图切成 splits
      └─ gallocr_alloc_graph()  计算每个 split 的 buffer 布局
3. ggml_backend_sched_compute_splits()   逐个 split 执行
```

`ggml_backend_sched_graph_compute_async`（:1889）本身极简：先 `reset`（:1892，若未重置），再 `alloc_graph`（:1896，若未分配），最后 `compute_splits`（:1901）。三步分别对应"清状态、画蓝图、动手干"。

完整流程图（含 alloc 失败的 fallback 路径）：

```
ggml_backend_sched_graph_compute_async(sched, graph)              (:1889)
 │
 ├─ !is_reset && !is_alloc? ──是→ ggml_backend_sched_reset()      清空上一帧状态
 │
 ├─ !is_alloc? ──是→ ggml_backend_sched_alloc_graph()             (:1858)
 │                    ├─ 1. split_graph()        pass1~5 切图（见「一」）
 │                    └─ 2. alloc_splits()        给每个 split 分配 buffer
 │                         │
 │                         ├─ backend_ids 变化 或 gallocr 分配失败？(:1509)
 │                         │    是 → synchronize 全部后端（防拷贝地址失效）
 │                         │        → gallocr_reserve_n 重新测量+预留
 │                         │        → 再 alloc 一次（昂贵路径，正常推理不走）
 │                         └─ 否 → 直接用现有 buffer（快路径，
 │                                  reserve 阶段已按最大图预留过）
 │
 └─ compute_splits()                                              (:1541)
      对每个 split：① 拷输入 → ② graph_compute_async → ③ record event（见「二」）
```

## 一个具体例子：6 节点图切成 3 个 split

为了把"切图"讲透，构造一个最小线性图（实际 LLM 的图比这复杂得多，但切分逻辑一样）：

```
节点序号:    #0        #1       #2       #3       #4        #5
          embed  -> attn1  -> ffn1  -> attn2  -> ffn2  -> lm_head
```

假设：

- `embed` 权重 `W_emb` 在 CPU 内存（太大，GPU 装不下）。
- `attn1/ffn1/attn2/ffn2` 的权重都在 GPU，且这些算子 GPU 都支持。
- `lm_head` 权重 `W_lm` 也在 CPU（与 `W_emb` 共享 embedding 是常见做法，见 `01`）。

切分结果（3 个 split）：

```mermaid
flowchart LR
    subgraph S0["Split 0 · CPU"]
        E0["W_emb(CPU)<br/>embed"] --> O0["emb_out<br/>CPU buffer"]
    end
    subgraph S1["Split 1 · GPU"]
        O1["emb_out_cpy<br/>GPU buffer"] --> A1["attn1"] --> F1["ffn1"] --> A2["attn2"] --> F2["ffn2"]
        F2 --> O2["ffn2_out<br/>GPU buffer"]
    end
    subgraph S2["Split 2 · CPU"]
        O3["ffn2_out_cpy<br/>CPU buffer"] --> H["lm_head<br/>W_lm(CPU)"] --> L["logits"]
    end
    O0 -->|"copy CPU->GPU"| O1
    O2 -->|"copy GPU->CPU"| O3
```

节点归属：`[embed] / [attn1, ffn1, attn2, ffn2] / [lm_head]`；每个 split 的 `inputs[]` 依次是 `[] / [emb_out] / [ffn2_out]`。

`split->inputs[]` 数组（`ggml-backend.cpp:768`，容量 `GGML_SCHED_MAX_SPLIT_INPUTS = 30`，:757）就记录这些跨后端张量。调度器还会为每个 input 在目标后端**创建一个同 layout 的拷贝张量** `input_cpy`（:1354-1369），后续 split 的节点 `src[j]` 会被改写成指向 `input_cpy`（:1370），这样 split 内部所有节点看到的都是同一后端的张量。

## 一、切图：`ggml_backend_sched_split_graph`（:1014）

**两趟扫描**决定每个节点跑在哪个后端。

### pass 1（:1035 "assign backends to ops with pre-allocated inputs"）

遍历所有 leaf 和 node，给"已经有归属线索"的节点分配后端：

- **权重决定后端**（:908-930 `1.wgt`）：如果某个 src 是 `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` 的权重，且它所在的 buffer 属于某个后端，那么这个 node 就跟着权重走。这是最常见的路径：`attn1.wq_k` 在 GPU buffer -> `attn1` 的 `mul_mat` 也归 GPU。
- **图输入**（:902-906 `1.inp`）：`GGML_TENSOR_FLAG_INPUT` 的张量（如 token ids）默认归最后一个后端（CPU，:903）。
- **view_src 跟随**（:887-893 `1.vsrc`）：view 张量永远和它的源张量同一个后端（零拷贝 view 的前提）。
- **用户钉住**：用户通过 `ggml_backend_sched_set_tensor_backend`（:1965 附近的 `usr` cause）显式指定，pass 1 不会覆盖。

### pass 2（:1072 "expand current backend assignments"）

pass 1 之后还有大量节点没分配（比如两个权重节点之间的 add/norm 算子，本身没权重）。pass 2 把已分配的后端标记**向相邻节点扩展**，分四小步：

- **expand GPU down**（:1077-1097）：从前向后扫，遇到 GPU 后端标记就向后续未分配节点扩展。
- **expand GPU up**（:1098-1118）：从后向前扫，同样扩展 GPU 标记。
- **expand rest down**（:1119-1134）：对剩下未分配的，从前向后用任意已分配后端扩展。
- **expand rest up**（:1135-1150）：从后向前再扫一遍。

**关键设计**：扩展 GPU 时会**跳过 CPU**（:1087-1092、:1108-1113 检查 `*node_backend_id == sched->n_backends - 1` 就把 `cur_backend_id` 置 -1）。也就是说，**CPU 标记不会向相邻节点扩展**。

为什么 CPU 优先级最低、不扩展？因为：

1. **CPU 永远可用**：所有算子 CPU 都能跑（`ggml-backend.cpp:1736` 在 `sched_new` 里 assert 最后一个后端必须是 CPU，作为兜底）。
2. **CPU 慢**：把能在 GPU 跑的算子误分到 CPU 是性能损失。
3. **避免无谓 split**：如果 CPU 标记也扩展，两个 GPU 段之间夹一个 CPU 节点就会把 GPU 段切成两半，多一次跨后端拷贝。

所以 CPU 几乎只在两种情况下被用到：权重在 CPU 上（pass 1 的 `1.wgt` 路径），或某算子 GPU 不支持只能靠 CPU 兜底。

后续 pass 3（:1152 升级到更高优先级后端）、pass 4（:1213 给 view_src 和 src 补全）、pass 5（:1245 真正切段、登记 inputs/copies）属于收尾。最终 `sched->splits[]` 数组里每个元素记录 `i_start`/`i_end`（节点区间）、`backend_id`、`inputs[]`、`n_inputs`。

### op -> backend 判定总表

把上面几趟扫描压缩成一张「一个节点为何落到某个后端」的判定表。按判断顺序自上而下，先命中先返回：

| 顺序 | 条件 | 结果后端 | 代码 |
|---|---|---|---|
| 0 | 用户 `ggml_backend_sched_set_tensor_backend` 钉过 | 用户指定，任何 pass 都不覆盖 | pass 1 入口 `:1038-1040`、`:1047-1049`（`usr` cause） |
| 1 | 节点已预分配到某个 buffer | 支持该 buffer 类型且 `supports_op` 的**最高优先级**后端；都不支持则打印 warning 并返回 -1（之后靠拷贝） | `backend_from_buffer` `:845-867`、`1.dst` |
| 2 | `view_src` 有 buffer | 跟随源张量的后端（零拷贝 view 的前提） | `:886-892`、`1.vsrc` |
| 3 | 图输入（`GGML_TENSOR_FLAG_INPUT`） | 最后一个后端（约定为 CPU），如 token ids | `:901-906`、`1.inp` |
| 4 | 某个 src 是 `USAGE_WEIGHTS` 权重 | 跟随权重 buffer 的后端；**ROPE 例外**（频率表太小，不据此选后端） | `:908-929`、`1.wgt` |
| 4b | 权重在 host（CPU），`op_offload` 开启，高优先级后端 `supports_op` + `ggml_backend_offload_op` | 把算子 offload 到该 GPU 后端，权重走按需拷贝 | `:917-926`、`1.off`；MoE 按需搬运即此路径（§三） |
| 5 | 以上都没线索 | pass 2 从相邻已分配节点扩展：GPU 标记向下/向上扩，CPU 标记不扩 | `:1072-1150`、`2.expd/2.sup` |
| 6 | 扩展后仍未分配 | pass 3 尝试升级到更高优先级后端（buf 类型兼容即可） | `:1152-1200` |
| 7 | 每步分配前都检查 `ggml_backend_supports_op` | 不支持则退化到下一个后端，CPU 永远兜底 | `:1006-1010`、`:854` |
| 8 | 切段时（pass 5）src 权重位于不兼容后端，或 split 输入达 30 个上限 | **强制开新 split**，让前段 offload 权重尽早释放 | `:1282-1300`、`:757` |

几个容易误判的点：

- **「权重决定后端」不是绝对的**：第 4b 条允许把 CPU 上的权重临时 offload 到 GPU 算（只要后端声明 `offload_op`）。llama.cpp 里 `-ngl` 只决定权重 buffer 放哪，具体算子仍可能被调度器搬来搬去。
- **ROPE 被特殊对待**（`:916`）：它的 `freqs` 张量很小，若按权重归属会把整个 rope 算子钉死在 CPU；所以跳过权重线索，交给扩展/升级逻辑。
- **CPU 是「兜底」不是「默认」**：`sched_new` 断言最后一个后端必须能接所有 op（`:1736`），所以没被任何 GPU 认领的节点最终都落到 CPU，而不是报错。
- **split 边界不只由后端不同触发**：即使相邻节点同后端，权重跨界或输入过多也会切（第 8 条），这决定了 MoE 层为什么常出现大量小 split。

#### 例子：pass 1 + pass 2 逐步推演

设后端注册顺序 `[CUDA, CPU]`（`n_backends = 2`，CPU 是最后一个），7 个节点的线性图：

```
#0 attn(GPU权重)  #1 add  #2 norm  #3 ffn(CPU权重)  #4 add  #5 norm  #6 attn2(GPU权重)
```

**pass 1 之后**（只有带权重线索的节点有归属，其余 `-1`）：

| 节点 | #0 | #1 | #2 | #3 | #4 | #5 | #6 |
|------|----|----|----|----|----|----|----|
| pass1 | CUDA(`1.wgt`) | -1 | -1 | CPU(`1.wgt`) | -1 | -1 | CUDA(`1.wgt`) |

**expand GPU down**（:1077，从前向后，`cur` 遇 CPU 归 -1）：

- i=0：#0=CUDA → cur=CUDA
- i=1：#1 未分配，cur=CUDA 且 GPU 支持 → #1=CUDA（`2.expd`）
- i=2：#2 未分配 → #2=CUDA
- i=3：#3=CPU（= n_backends-1）→ **cur=-1（CPU 不向下扩展）**
- i=4：#4 未分配，cur=-1 → 保持 -1
- i=5：#5 同上，保持 -1
- i=6：#6=CUDA → cur=CUDA

**expand GPU up**（:1098，从后向前）：

- i=6：#6=CUDA → cur=CUDA
- i=5：#5 未分配 → #5=CUDA
- i=4：#4 未分配 → #4=CUDA
- i=3：#3=CPU → cur=-1（挡住向上扩展）
- i=2：#2 已是 CUDA → cur=CUDA

**最终结果与切段**（pass 5）：

| 节点 | #0 | #1 | #2 | #3 | #4 | #5 | #6 |
|------|----|----|----|----|----|----|----|
| 最终 | CUDA | CUDA | CUDA | CPU | CUDA | CUDA | CUDA |

```
Split 0 (CUDA): [#0 #1 #2]  --copy-->  Split 1 (CPU): [#3]  --copy-->  Split 2 (CUDA): [#4 #5 #6]
```

两个观察：

1. **#4/#5 最终落在 GPU 而不是 CPU**：down 扫描在 #3 处被 CPU 截断（cur=-1），它们没被拉向 CPU；up 扫描从 #6 的 GPU 标记把 #5/#4 拉回 CUDA。这正是"CPU 标记不扩展"的效果——CPU 段被压缩到只剩权重真正在 CPU 的那个节点，其余夹缝节点归 GPU（算得快），且两个 GPU 段不会被 CPU 拉长的节点群切碎。
2. **pass 5 还有一个隐藏切分条件**（:1274-1300）：即使相邻节点后端相同，如果某节点的 src 是**位于另一个不兼容后端的权重**，也会强制开新 split——目的是让前一段 offload 的权重显存尽早释放复用。MoE 场景每层专家权重都走这条路径。

## 二、执行：`ggml_backend_sched_compute_splits`（:1541）

对每个 split 依序：

1. **拷贝输入**到该 split 的后端（`tensor_copy` -> 目标后端 buffer，:1558）
   - 用户输入（`GGML_TENSOR_FLAG_INPUT`）立即**同步**拷贝（:1560-1567），防止用户在拷贝完成前覆盖源数据。
   - 中间张量用 **event 异步** `wait`（:1570-1574）：`ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy])`，等的是"目标后端上同一 slot 的事件"，而不是源后端。
2. **执行**（:1678）：`ggml_backend_graph_compute_async(split_backend, &split->graph)`。
3. **记录 event**（:1717-1721）：`ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend)`，标记这个 slot 上的拷贝+执行完成，下次同 slot 复用时要等它。

单 split 内部的完整决策流程：

```
for split in splits:
 │
 ├─ ① 拷贝 split->inputs[]（:1555，逐个 input）
 │     ├─ 用户输入（GGML_TENSOR_FLAG_INPUT）？
 │     │    是 → event_synchronize / synchronize → 同步 tensor_copy
 │     │        （防止用户在异步拷贝完成前改写源数据，:1560-1567）
 │     └─ 中间张量？
 │          → event_wait（本 split 后端 × cur_copy slot 上次的事件，:1570-1574）
 │          → 是 MoE 权重 且 首个 node 是 MUL_MAT_ID？
 │          │    是 → 按需拷贝本次用到的专家（bitset + 合并连续段，见「三」）
 │          │    否 → cpy_tensor_async 成功则异步拷；
 │          │         失败则 synchronize + 同步拷贝退化（:1664-1672）
 │
 ├─ ② ggml_backend_graph_compute_async(split 后端, &split->graph)   (:1678)
 │
 └─ ③ ggml_backend_event_record(events[split后端][cur_copy])        (:1717)
       标记本 slot 的拷贝+执行完成；下次同一 slot 复用前必须先 wait 它
```

### 流水线：cur_copy 轮转

`sched->cur_copy` 在每次 `alloc_graph`（:1869-1870）时自增取模 `n_copies`。`n_copies` 在 `sched_new`（:1751）里设：`parallel=false` 时是 1（串行），`parallel=true` 时是 `GGML_SCHED_MAX_COPIES = 4`（:761）。events 数组 `events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES]`（:807）只在 `n_copies > 1` 时创建（:1781-1785）。

**轮转的好处**：split N 用 slot 0，split N+1 用 slot 1，split N+1 的输入拷贝**不需要等 split N 在 slot 0 上执行完**就能开始（只要源数据就绪），从而把"输入拷贝"和"上一个 split 的执行"在时间上重叠。时间线示意：

```
n_copies = 1（串行，无流水线）:
  Split 0 (CPU): [copy][====exec====][sync]
  Split 1 (GPU):                                    [copy][====exec====][sync]
  Split 2 (CPU):                                                              [copy][====exec====]
                  ^ split N+1 必须等 split N 整个 sync 完成才能开始拷贝

n_copies = 2（slot 轮转，事件同步）:
  Split 0 (CPU, slot 0): [copy][====exec====][record ev0]
  Split 1 (GPU, slot 1):            [copy][====exec====][record ev1]
                ↑ 不等 ev0（不同 slot），只等源张量就绪
  Split 2 (CPU, slot 0):                                  [wait ev0][copy][====exec====][record ev0]
                                                          ↑ 这里才等 split 0 的 ev0
```

第二条时间线里，Split 1 的 `copy`（emb_out: CPU->GPU）和 Split 0 的 `exec` 尾部可以重叠，因为 Split 1 写的是 slot 1，与 Split 0 用的 slot 0 不冲突。这是多后端流水线并行的来源。

> 注意：实际重叠程度取决于后端是否支持 `cpy_tensor_async`（:1664）。不支持时退化为同步拷贝，但 event 机制仍能避免多余的 `synchronize`。

## 三、关键工程点

### 显存分配（gallocr，`ggml-alloc.c`）

每个 split 用 `ggml_gallocr_alloc_graph`（`ggml-alloc.c:1051`）做**图级复用**：同一时刻不重叠生命周期的中间张量共享一块 buffer。核心算法在 `ggml_gallocr_alloc_graph_impl`（:717）：

- 先扫一遍图，给每个张量算 `n_children`（被几个 node 当 src）和 `n_views`（被几个 view 引用）（:731-760）。
- 顺序遍历 node：分配 src 和 node 本身（`ggml_gallocr_allocate_node`，:622），node 处理完后给每个 src 的 `n_children` 减 1，**减到 0 且没有 view 时**就 `ggml_gallocr_free_node`（:690），把它占的内存还回 free list。
- `ggml_dyn_tallocr_alloc`（:201）用 **best-fit** 在 free blocks 里找最小能放下的块；`ggml_dyn_tallocr_free_bytes`（:311）尝试与相邻空闲块合并。

**生命周期不重叠 -> 共享偏移**的小例子。设 3 个中间张量 a/b/c，大小都是 100 字节，依赖关系是 `a -> b -> c`（b 用完 a 才能释放，c 用完 b 才能释放）：

```
时刻 t1: 分配 a，offset = 0,    size = 100
时刻 t2: 分配 b，offset = 100,  size = 100   (a 还活着，b 不能占 a 的位置)
时刻 t3: b 开始用，a 的 n_children 归 0，释放 a -> free block [0, 100)
时刻 t4: 分配 c，offset = 0,    size = 100   (复用 a 释放的位置！b 在 [100, 200))
时刻 t5: c 用完，释放 c -> free block [0, 100)
时刻 t6: 释放 b -> free block [0, 200) (合并)

最终 buffer 最大占用 = 200 字节（而非 a+b+c = 300 字节）
```

偏移表：

| 张量 | 生命周期 | offset | size |
|------|---------|--------|------|
| a    | t1 ~ t3 | 0      | 100  |
| b    | t2 ~ t6 | 100    | 100  |
| c    | t4 ~ t5 | 0      | 100  |  ← 与 a 共享偏移 0

#### best-fit 的三种落点（`ggml_dyn_tallocr_alloc`，:201）

查找顺序：先在**所有 chunk 的非末尾 free block** 里找能放下的最小块（:214-223）；找不到再看**各 chunk 的末尾块**（末尾块后面没有别的分配，允许把 chunk 撑大，用 `reuse_factor` 选最优，:225-246）；再不行就**新建 chunk**（:248-252）。

例子：一个 chunk 当前的 free blocks（按地址序排列）：

```
[0, 64)    [64, 256)    [256, 1024)   ← 末尾块
  64B         192B          768B
```

| 请求大小 | 走哪条路 | 结果 |
|---------|---------|------|
| 100 B   | 非末尾块 best-fit：64B 不够，192B 够且最小 | 从 [64,256) 切走 [64,164)，剩 [164,256) 92B |
| 300 B   | 非末尾块（64B/92B）都不够 → 查末尾块 | 从 [256,...) 切走 [256,556)，`reuse_factor = 1024-256-300 = 468 > 0`，无需扩容 |
| 2000 B  | 所有块都不够 | `new_chunk(2000)`：新开一个 chunk（对应 vbuffer 多 buffer 场景） |

free 时与相邻空闲块合并（:311），所以上表的块边界会随分配/释放动态变化——这也是 a/b/c 例子里 c 能复用 offset 0 的前提。

**为什么先跑"测量图"再分配**：实际推理中，第一帧（prompt 解码）的图比后续逐 token 生成的图大得多（KV cache 还在填充，节点更多）。`ggml_backend_sched_reserve`（:1847）会用 `measure_graph` 跑一遍 `split_graph` + `ggml_gallocr_reserve_n`（`ggml-alloc.c:961`），让 `ggml_dyn_tallocr` 把每个 chunk 的 `max_size` 推到最大值，再真正分配 backend buffer（:938 `ggml_vbuffer_alloc`）。这样后续每一帧都不会因为 buffer 不够而触发昂贵的重新分配（`ggml-backend.cpp:1509` 那条 fallback 路径只在节点数/形状变化时才走）。

### MoE 专家的按需搬运（:1576-1620）

当 split 的输入是权重、且首个节点是 `MUL_MAT_ID`（专家 matmul，见 `03`）时：**只拷贝本次用到的专家**，而不是整个专家矩阵。

触发条件（:1578-1583）：`input->buffer` 的 usage 是 `WEIGHTS`、且 `ggml_backend_buffer_is_host(input->buffer)`（权重在 CPU 内存，可被 GPU 直接读），split 第一个 node 的 op 是 `GGML_OP_MUL_MAT_ID` 且 `node->src[0] == input_cpy`（input 就是专家权重）。

实现（:1585-1620）：

1. 读 `node->src[2]`（即 `03` 里的 `ids` 张量，记录每个 token 选了哪些专家）。
2. 用 `ggml_bitset`（:1611-1617）标记本次 batch 用到的所有专家 id。
3. 把连续命中的专家合并成一段（:1624-1660 的 `copy_experts` lambda），用 `ggml_backend_tensor_set_async` 一次性拷过去。

**省多少**（数字例子）：64 专家、top-8、batch=32 tokens。整张专家权重 `ne = {n_ff, n_embd, 64}`，假设 `n_ff=14336, n_embd=4096, F16`，单专家 `14336*4096*2 = 117 MB`，全部 64 个 = 7.5 GB。

- 不优化：每次 split 都要拷 7.5 GB（哪怕只用到几个专家）。
- 按需搬运：32 个 token 各选 8 个专家，去重后最多 64 个、最少 8 个；典型情况命中 ~30 个，拷 `30 * 117 MB ≈ 3.5 GB`，省 ~一半。
- 极端情况（top-1、batch=1）：只拷 1 个专家 = 117 MB，**省 64 倍**。

这是大 MoE 模型（DeepSeek-V3、LLaMA4 等）能在 GPU 显存不够装全部专家时仍可推理的关键优化。

#### 按需搬运的小例子：bitset + 合并连续段

设 `n_expert = 8`、每 token top-2、batch = 3 tokens。`ids` 张量（`node->src[2]`，:1591）内容：

```
token0: [2, 5]
token1: [3, 5]
token2: [2, 7]
```

```
① bitset 标记（:1610-1618）:  扫描 ids 的所有 (token, slot)，used = {2, 3, 5, 7}

② 合并连续段（:1638-1660）:   从 0 号专家扫到 7 号，相邻命中合并成一段
     段1 = [2, 3]   段2 = [5, 5]   段3 = [7, 7]

③ 每段一次 tensor_set_async（:1624-1636）:
     copy_experts(2,3):  从 src 偏移 2*expert_size 起拷 2*expert_size (+padding)
     copy_experts(5,5):  偏移 5*expert_size，拷 1*expert_size (+padding)
     copy_experts(7,7):  偏移 7*expert_size，拷 1*expert_size（最后一段不加 padding）
```

要点：

- 拷贝量 = **4 个专家**（2/3/5/7）而不是 8 个；ids 命中越集中，段数越少，PCIe 事务越少（每段一次 `set_async`）。
- padding = `min(expert_size, 512)` 字节：非最后一段会多拷一点，把段尾专家后面的数据也带过去，保证 CUDA MMQ 读到该专家 buffer 尾部时没有 NaN（:1633 注释）。
- ids 张量本身也可能在 split->inputs 里还没拷到目标后端，此时回退读源后端的原始 ids（:1596-1602），并 `synchronize(ids_backend)` 确保数据就绪。

### 后端抽象（`ggml_backend_i`，`ggml-backend-impl.h:105`，`graph_compute` 在 :130）

- 每个后端实现 `graph_compute` 等接口；`ggml_backend_*` 是分发层。
- 后端注册到调度器时按优先级排序，GPU 优先，CPU 必须在最后（`ggml-backend.cpp:1736` 的 assert）。

## 图视角小结（串联 00a/01/02/03）

- `00a` 讲的"张量驻留在 backend buffer"概念，在这里兑现：调度器靠 `tensor->buffer` 判断权重在哪，进而决定 node 在哪跑。
- `01` 搭的图 -> `07` 把它切成 GPU/CPU 各段 -> 每段由对应后端的内核（`ggml-cpu`/`ggml-cuda`...）执行。
- `02` 的 Flash-Attention 融合算子（钉 CPU 的非 offload 路径）、`03` 的 MoE 稀疏（`MUL_MAT_ID` 按需搬运），都会影响 split 的划分与搬运量。
- 「图即拓扑」的精髓在此兑现：调度器靠图的依赖关系决定切分、流水线、显存复用--无需用户手写"哪段在 GPU、哪段在 CPU"。

## 追问方向

- `ggml_gallocr` 的 buffer 复用算法细节：`ggml_dyn_tallocr` 的 best-fit + chunk 扩展（`ggml-alloc.c:201`、`:311`），多 chunk 场景（`vbuffer`，:397）何时触发。
- 各后端注册与优先级（`ggml_backend_register`，`ggml-backend-reg.cpp`）。
- CUDA graph 捕获（`ggml_backend_cuda_graph`）如何把整图变成单一 kernel launch，绕过调度器逐 split 启动开销。
- `cpy_tensor_async`（:1664）各后端实现差异：CUDA 用 dedicated copy stream，CPU 后端无此能力时退化为同步。
