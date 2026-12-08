# 19 - 投机解码与 MTP/EAGLE

> 定位：投机解码（speculative decoding）用"便宜的猜 + 目标模型一次验证"来减少目标模型的前向次数。本篇讲 classic draft、MTP、EAGLE3、n-gram 自投机四种路线与 server 的验证/回滚。
> 前置：05（采样器）、12b（checkpoint/状态）、16（多序列 batch）。
> 衔接：读完本篇可回 12 看 slot 的 `spec_draft/spec_i_batch` 字段；回 04b 看 `n_rs_seq` 如何支持回滚；回 18 看多模态的 M-RoPE（EAGLE 的 draft 也可能涉及）。
> 日期：2026-12-07 | 状态：完成

---

## 0. 直觉：猜 k 个，验一次

目标模型（target）每生成 1 个 token 要一次前向。投机解码让一个**更便宜**的 draft 先连续猜 k 个 token，然后目标模型把 `[draft_1..draft_k]` 一次性喂进去，用一次前向得到每个位置的真实分布，逐位比对：

```
- 第 1 个 draft 与目标采样一致 -> 接受，继续比第 2 个
- 第 2 个不一致 -> 停止，目标在该位置的采样作为"bonus" token
- 全部接受 -> 再采一个 bonus token
```

数字例子（k=4，接受 2 个）：

```
朴素:   4 次目标前向 -> 4 个 token
投机:   1 次目标前向（验证 4 个 draft + 1 个 bonus 位置）-> 接受 2 + bonus 1 = 3 个 token
        外加 draft 模型的 4 次小前向
```

收益取决于**接受率**和 draft 的便宜程度；若接受率低或 draft 太慢，反而更亏。

---

## 1. 类型全家桶（`common/common.h:159-169`）

| 类型 | 名称 | 需要什么 |
|------|------|----------|
| `NONE` | `none` | 无 |
| `DRAFT_SIMPLE` | `draft-simple` | 一个独立 draft 模型（同 vocab） |
| `DRAFT_EAGLE3` | `draft-eagle3` | EAGLE3 draft 模型 + 目标模型多层 hidden |
| `DRAFT_MTP` | `draft-mtp` | 目标模型自带的 nextn 头（或多层头） |
| `NGRAM_SIMPLE` | `ngram-simple` | 无 draft 模型，查历史 n-gram |
| `NGRAM_MAP_K` | `ngram-map-k` | 哈希表，只用 key |
| `NGRAM_MAP_K4V` | `ngram-map-k4v` | 哈希表，key + 4-gram value |
| `NGRAM_MOD` | `ngram-mod` | 模哈希（`--spec-default` 默认） |
| `NGRAM_CACHE` | `ngram-cache` | 三级 n-gram 缓存（可加载静态文件） |

```mermaid
flowchart TD
    S["--spec-type ..."] --> D{"有 draft 模型?"}
    D -->|有独立小模型| DS["draft-simple"]
    D -->|EAGLE3 头| E3["draft-eagle3"]
    D -->|目标模型自带 nextn| MTP["draft-mtp"]
    D -->|无| NG["ngram-*"]
    NG --> N1["simple / map-k / map-k4v / mod / cache"]
```

多个类型可串联：`common_speculative_draft` 会依次尝试，某个 seq 先成功就停止（`draft_params.drafting` 标志，`speculative.h:32-38`）。

---

## 2. classic：`draft-simple`

### 2.1 一轮的完整时序

```mermaid
sequenceDiagram
    autonumber
    participant T as 目标模型 ctx_tgt
    participant D as draft 模型 ctx_dft
    participant S as server

    S->>T: decode 当前 token
    T-->>S: logits -> 采样 token t
    S->>D: draft(t) 自回归猜 k 个
    D-->>S: [d1, d2, ..., dk]
    S->>T: verify batch = [d1..dk]（一次前向）
    T-->>S: 每个位置的分布
    S->>S: sample_and_accept_n 逐位比对
    alt 接受 m < k
        S->>T: 回滚 KV 到接受位置（seq_rm / checkpoint）
    else 全部接受
        S->>T: 再采 bonus token
    end
    S-->>S: 把接受 token 加入 prompt，继续下一轮
```

### 2.2 draft 怎么猜（`common/speculative.cpp:268-373`）

- 对每个活跃 seq，先用 draft 模型 decode 最后一个 token（`:288-291`）；
- 循环 k 次：draft 采样（top-k=10 的小采样器，`:218-228`），若 top1 概率 `< p_min` 或达到 `n_max` 就停止（`:326-345`）；
- 把猜出的 token 继续喂给 draft（`:347-355`），直到 k 个或置信度不够；
- 若最终数量 `< n_min`，整批丢弃（`:369-371`）。

### 2.3 验证与接受（`common/sampling.cpp:624-652`）

```cpp
for (i = 0; i < draft.size(); i++) {
    id = common_sampler_sample(gsmpl, ctx, idxs[i]);   // 目标模型在该位置的采样
    common_sampler_accept(gsmpl, id, true);
    result.push_back(id);
    if (draft[i] != id) break;                          // 第一次不一致就停
}
if (i == draft.size()) {                               // 全部接受 -> bonus
    id = common_sampler_sample(gsmpl, ctx, idxs[i]);
    result.push_back(id);
}
```

注意：这里是"目标模型的采样"与 draft 比对，不是简单 argmax；所以温度/top-p 等采样参数会直接影响接受率。

### 2.4 KV 回滚

部分接受时，目标模型 verify batch 里后面的 draft 位置是"脏的"，必须清掉：

- `n_rs_seq` 支持时：`seq_rm` 到接受位置（12b §6）；
- 否则：恢复 speculative checkpoint（`server-context.cpp:3829-3878`），再 `seq_rm` 到 `ckpt.pos_max+1`；
- draft 模型同理。

---

## 3. MTP（Multi-Token Prediction）

### 3.1 是什么

目标模型在训练时带了 `nextn` 头：给定当前位置的 hidden `h_p` 和下一个 token `x_{p+1}`，直接预测再下一个 token。所以 MTP 不需要外部 draft 模型，**draft 就是目标模型自己的头**。

### 3.2 代码形态（`common/speculative.cpp:896-954`）

- `ctx_dft` 是目标模型的一个 **MTP context**：`ctx_type = LLAMA_CONTEXT_TYPE_MTP`，`ctx_other = ctx_tgt`（`server-context.cpp:1228-1236`）；
- `n_mtp_layers = llama_model_n_layer_nextn(...)`，三种模式：
  - `is_mem_shared`（Gemma4）：共享目标 KV，所有头一张图；
  - `chain_heads`（Step35）：多个训练头，逐步串联；
  - 默认（Qwen3.5）：单个训练头。
- 输入是 `(h_p, x_{p+1})` 对；跨 batch 的最后一对要暂存 `pending_h`（`:916-919`）。

### 3.3 需要的 embedding

`common_speculative_need_embd_nextn` 为 true 时，目标模型的构图要多输出 nextn 的 hidden（`server-context.cpp:367-369` 的 `need_embd_nextn`）。这也是 00 §4.2 `llama_batch.embd` 字段的另一个用途。

---

## 4. EAGLE3

EAGLE3 的 draft 输入是 `(t_{P+1}, g_P)`：

- `t_{P+1}`：位置 P 的下一个 token；
- `g_P`：目标模型多个层 hidden 的投影（`target_layer_ids`，`speculative.cpp:428-433`）。

它比 MTP 多一个"延迟边界"问题：一个 process() 内只能写 pos 0..n-2 的 decoder KV，最后一对要等下一个 token（`speculative.cpp:392-401`）。所以实现里有 `pending_g_last/verify_g` 等 per-seq 状态（`:403-409`）。

一句话：EAGLE3 = "用目标模型的多层特征当 draft 的额外输入"，比纯 token 的 draft 更准，但实现更复杂。

---

## 5. n-gram 自投机（无 draft 模型）

不看模型，只看历史 token：

```
在当前上下文里找长度为 n 的最后一段（n_match）
找到之前出现过的同样 n-gram -> 它后面跟着的 m-gram 就是候选 draft
```

类型差异：

| 类型 | 结构 | 参数 |
|------|------|------|
| `ngram-simple` | 线性扫描 | `size_n`, `size_m`, `min_hits` |
| `ngram-map-k` | 哈希表，只存 key | 同上 |
| `ngram-map-k4v` | 哈希表，key + 4-gram value | 同上 |
| `ngram-mod` | 模哈希 | `n_match/n_min/n_max`（默认 24/48/64） |
| `ngram-cache` | 三级缓存 + 静态/动态文件 | `lookup_cache_static/dynamic` |

`--spec-default` 就是启用 `ngram-mod`（`common/arg.cpp:4115-4121`）。适合**重复性强的文本**（代码补全、模板化输出），对自由创作收益低。

---

## 6. server 集成

### 6.1 参数

| 参数 | 作用 |
|------|------|
| `--spec-type` | 选择一种或多种（逗号分隔） |
| `--spec-default` | 预设 ngram-mod 配置 |
| `--draft-max/-min` | draft 数量上下限 |
| `--spec-draft-p-min` | 置信度阈值（低于就不猜） |
| `--spec-draft-p-split` | 分流概率 |
| draft 模型路径/线程/设备 | `--spec-draft-*` 系列 |

### 6.2 slot 字段与流程

- `slot.spec_draft`：当前这一轮的 draft token 列表；
- `slot.spec_i_batch`：draft token 在 verify batch 中的行号（`server-context.cpp:462-465`）；
- `slot.n_draft_accepted / n_draft_verif_steps / n_accepted_per_pos`：统计接受率（`:3907-3926`）；
- `common_speculative_process`：把 verify batch 喂给 draft 的 `process()`（`:3669`）；
- `common_speculative_accept`：告诉 draft 接受了几个（`:3877`）。

### 6.3 与 16 的交互

多序列时每个 seq 独立 draft（`n_seq` 个采样器，`speculative.cpp:218-228`）；verify batch 里不同 seq 的 draft 交错，靠 `seq_id` + `i_batch` 区分。

---

## 7. 性能与调参

| 量 | 影响 |
|----|------|
| 接受率 α | 决定收益；α 低时投机亏钱 |
| draft 长度 k | 越长单轮潜在收益高，但浪费的 verify 计算也多 |
| `p_min` | 提高门槛减少低质量 draft |
| draft 模型大小/速度 | 必须显著便宜于目标模型 |
| 回滚成本 | checkpoint 恢复/seq_rm 也计入开销 |
| 采样参数 | 温度/top-p 影响"目标采样是否等于 draft" |

经验：先看日志 `accepted m/k draft tokens` 与 `n_draft_accepted/n_draft_verif_steps`；接受率长期低于 ~30% 就该换类型或关掉。

---

## 8. 常见坑

| 现象 | 原因 | 定位 |
|------|------|------|
| `vocab not compatible` | draft 与 target 词表不同 | `speculative.cpp:230-237` |
| `n_seq mismatch` | draft context 的 n_seq_max 与 server 不一致 | `:239-243` |
| 部分接受后输出重复/乱 | KV 没回滚干净 | §2.4、12b §6 |
| MTP 没效果 | 目标模型没有 nextn 头 / 没设 `ctx_type=MTP` | `server-context.cpp:1228-1236` |
| EAGLE3 报缺特征 | 没开 `need_embd_nextn` | `:367-369` |
| draft 比目标还慢 | draft 模型太大 | §7 |
| 投机 + grammar 结果异常 | 采样器状态回滚问题 | `sample_and_accept_n` 的 clone/restore（`:3829-3834`） |
| n-gram 对创作无效 | 历史重复度低 | §5 |

---

## 9. 学习路径

1. 用 `--spec-type draft-simple --model-draft <小模型>` 跑同一 prompt，对比 tp/s 与接受率日志；
2. 用 `--spec-default` 观察 ngram-mod 在重复文本上的效果；
3. 读 `common_sampler_sample_and_accept_n`（`common/sampling.cpp:624-652`）理解"逐位比对 + bonus"；
4. 读 `common_speculative_impl_draft_simple::draft`（`speculative.cpp:268-373`）理解置信度门槛；
5. 读 MTP/EAGLE3 的注释与 `pending_*` 状态，理解跨 batch 的边界问题；
6. 回 12b 看 partial accept 的 checkpoint 回滚。
