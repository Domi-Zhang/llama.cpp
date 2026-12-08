# 17 - LoRA 与适配器（从文件到构图到 server）

> 学习目标：回答"LoRA 是什么、文件里存了什么、llama.cpp 怎么校验和加载、构图时怎么叠加、server 怎么按请求切换"。
> 前置：00b A5（低秩分解）、01 设计点 2（build_lora_mm）、10（GGUF 三段结构）。
> 日期：2026-12-07
> 状态：完成

---

## 0. LoRA 是什么：一个 4096x4096 线性层的数字例子

一个线性层 `y = W x`。LoRA 不训练 `W`，而是学两个小矩阵 `A`、`B`，让输出变成：

```
y = W x + (alpha / r) * B (A x)
```

- `A`：`[in, r]`（先把输入降到 r 维）
- `B`：`[r, out]`（再升回输出维）
- `r`：rank（常见 8/16/32/64），`r << min(in, out)`
- `alpha`：缩放超参，实际缩放因子是 `alpha / r`（HF 训练时的约定）

### 0.1 参数量对比（in=out=4096, r=16）

```
原矩阵 W      : 4096 x 4096 = 16,777,216 参数
LoRA A + B    : 4096x16 + 16x4096 = 131,072 参数   ≈ 0.78%
前向新增计算量: 2 * (in*r + r*out) = 262,144 MAC   vs 原 16.7M MAC
```

所以 LoRA 的本质是：**冻结大权重，只学一个低秩修正**。低秩为什么能近似大矩阵，见 00b A5.2（任何矩阵的 SVD 截断都是最优低秩近似）。

### 0.2 一个标量的算例

若 `alpha=32, r=16, adapter_scale=1.0`：

```
scale = adapter_scale * alpha / r = 1.0 * 32 / 16 = 2.0
```

即 `B(Ax)` 的结果整体乘 2 再叠加到 `Wx` 上。`alpha=0` 时退化：`scale = adapter_scale`（llama.cpp 的实现约定，见 `src/llama-adapter.h:53-57`）。

---

## 1. 一个 LoRA 文件长什么样（adapter GGUF）

### 1.1 从 HF 适配器到 GGUF

训练侧通常产出两个文件：

```
adapter_config.json      {"r": 16, "lora_alpha": 32, "target_modules": ["q_proj","v_proj",...]}
adapter_model.safetensors  lora_A / lora_B 权重
```

`convert_lora_to_gguf.py` 把它们打包成一个 **adapter GGUF**：

```mermaid
flowchart LR
    C["adapter_config.json<br/>r, lora_alpha, target_modules"] --> CV["convert_lora_to_gguf.py"]
    S["adapter_model.safetensors<br/>...lora_A.weight / lora_B.weight"] --> CV
    B["base 模型的架构映射<br/>（复用 convert_hf_to_gguf 的命名表）"] --> CV
    CV --> G["adapter.gguf"]
    G --> M["metadata:<br/>general.type = adapter<br/>general.architecture = llama<br/>adapter.type = lora<br/>adapter.lora.alpha = 32"]
    G --> T["tensors:<br/>blk.0.attn_q.weight.lora_a<br/>blk.0.attn_q.weight.lora_b<br/>..."]
```

关键点（`convert_lora_to_gguf.py`）：

- 张量名沿用 base 模型的 GGUF 命名，再追加 `.lora_a` / `.lora_b`（`:518-526`）。例如 HF 的 `model.layers.0.self_attn.q_proj` 映射为 `blk.0.attn_q.weight`，产出 `blk.0.attn_q.weight.lora_a` / `.lora_b`。
- 只保留 `lora_A` / `lora_B`；mergekit 产生的 `_norm` 向量会原样保留（加载端目前忽略，见 §2.3）。
- `token_embd` 的 `lora_a` 在转换时**转置**（`:521-524`），因为构图时 embedding 的 LoRA 走另一条路径（§3.4）。
- metadata 里必须有 `general.type=adapter`、`adapter.type=lora`、`adapter.lora.alpha`，否则加载直接报错。

### 1.2 和 base GGUF 的对应关系

| base GGUF | adapter GGUF |
|-----------|--------------|
| `blk.0.attn_q.weight`（Q4_K 等量化） | `blk.0.attn_q.weight.lora_a`、`.lora_b` |
| 张量形状 `[in, out]`（ggml 约定 ne0=in） | A `[in, r]`、B `[r, out]` |
| `general.architecture = llama` | 必须同架构，否则拒绝加载 |

---

## 2. 加载：`llama_adapter_lora_init`

### 2.1 调用链

```mermaid
sequenceDiagram
    autonumber
    participant CLI as llama-cli / server
    participant CM as common_init_from_params
    participant LA as llama_adapter_lora_init
    participant IM as init_impl
    participant MD as llama_model

    CLI->>CM: --lora adapter.gguf
    CM->>LA: llama_adapter_lora_init(model, path)  common/common.cpp:1228
    LA->>IM: llama_adapter_lora_init_impl  src/llama-adapter.cpp:149
    IM->>IM: 读 GGUF metadata，校验 type/arch/alpha
    IM->>MD: model.get_tensor(name) 逐个核对
    IM->>IM: 配对 .lora_a/.lora_b -> ab_map
    IM->>IM: 按 base 张量的 buft 分配 adapter 张量
    LA-->>CM: adapter 对象（含 ab_map + alpha）
```

### 2.2 metadata 校验（`src/llama-adapter.cpp:202-218`）

```
general.type       必须 == "adapter"      :202-205
general.architecture 必须 == base 模型 arch :207-211
adapter.type       必须 == "lora"          :213-216
adapter.lora.alpha 读入 adapter.alpha      :218
adapter.alora.invocation_tokens 可选，aLoRA 用 :221-238
```

任何一条不满足就抛异常。最常见的报错 "model arch and LoRA arch mismatch" 就是这里。

### 2.3 张量配对与形状校验（`:265-368`）

```
遍历 adapter 的所有张量：
  后缀 .lora_a -> key = 去掉后缀的名字, ab_map[key].a = tensor
  后缀 .lora_b -> key = 去掉后缀的名字, ab_map[key].b = tensor
  后缀 _norm.weight -> 忽略（TODO: 尚未支持）
  其它后缀 -> 报错 "unexpected suffix"

对每个 key：
  base = model.get_tensor(key)          :330
  不存在 -> "does not exist in base model (hint: maybe wrong base model?)"
  buft = base 所在 buffer 的类型         :335（LoRA 张量跟随 base 放同一设备）
  repack buft 不支持 -> 回退 CPU         :337-350
  shape 校验：                          :356-368
    token_embd 特例: base.ne0 == b.ne1 && base.ne1 == a.ne1
    普通线性层:      base.ne0 == a.ne0 && base.ne1 == b.ne1
                     且 a.ne1 == b.ne0（A 已转置，见下）
```

**为什么 `a.ne1 == b.ne0` 就是"已转置"？** llama.cpp 内部所有线性层权重按 `mul_mat(W, x)` 使用，要求 `W.ne0 == x.ne0`。所以 A 必须是 `[in, r]`、B 是 `[r, out]`。旧版 `finetune` 示例产出的 A 是 `[r, in]`，因此这里会提示 "lora_a tensor is not transposed (hint: adapter from finetune example is no longer supported)"。

### 2.4 rank 与 scale 的读取（`src/llama-adapter.h:53-57`）

```cpp
float get_scale(float alpha, float adapter_scale) const {
    const float rank  = (float) b->ne[0];   // B 的行数 = r
    const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
    return scale;
}
```

注意 rank 是从 **B 的 ne0** 现取的，不存 metadata；`adapter_scale` 是用户在运行时给这个 adapter 的权重（`--lora-scaled name:0.5`）。

---

## 3. 应用：从 `llama_set_adapters_lora` 到构图节点

### 3.1 应用入口

```mermaid
flowchart TD
    A["common_set_adapter_lora(ctx, list)<br/>common/common.cpp:1518"] --> B["llama_set_adapters_lora<br/>src/llama-context.cpp:3797"]
    B --> C["ctx->set_adapters_lora<br/>src/llama-context.cpp:1245"]
    C --> D["loras = map<adapter*, scale><br/>scale==0 的项不插入  :1254-1257"]
    C --> E["sched_need_reserve = true  :1260<br/>下次构图重新预留"]
```

`llm_graph_context` 持有这个 `loras` 指针，构图时逐层查询。

### 3.2 构图叠加：`build_lora_mm`（`src/llama-graph.cpp:1085-1113`）

```mermaid
flowchart LR
    X["cur: 上一层输出<br/>[in, T]"] --> MM1["ggml_mul_mat(W, cur)<br/>[out, T]"]
    X --> MM2["ggml_mul_mat(A, cur)<br/>[r, T]"]
    MM2 --> MM3["ggml_mul_mat(B, ...)<br/>[out, T]"]
    MM3 --> SC["ggml_scale(..., scale)<br/>scale = adapter_scale*alpha/r"]
    MM1 --> ADD["ggml_add"]
    SC --> ADD
    ADD --> Y["res: [out, T]"]
```

代码就是三行核心：

```cpp
ggml_tensor * ab_cur = ggml_mul_mat(ctx0, lw->b, ggml_mul_mat(ctx0, lw->a, cur));
ab_cur = ggml_scale(ctx0, ab_cur, scale);
res = ggml_add(ctx0, res, ab_cur);
```

多个 LoRA 同时激活时是**加法**关系（循环 `for lora in *loras`），顺序无关；每个 LoRA 受自己的 `adapter_scale` 控制。

### 3.3 哪些层支持 LoRA

`build_lora_mm` 被所有线性层复用：`attn_q/k/v`、`attn_output`（wqkv 融合）、FFN 的 `gate/up/down`、`gate_inp`（MoE 路由器）等（调用点见 `src/llama-graph.cpp:1204-1780`）。MoE 专家走 `build_lora_mm_id`（`:1116-1149`），用 `ggml_mul_mat_id` + ids 做专家选择后的批矩阵乘，叠加方式相同。

### 3.4 token embedding 的特例（`:1855-1876`）

embedding 不是矩阵乘，而是查表，所以路径不同：

```
cur = ggml_get_rows(tok_embd, tokens)            // [n_embd, T]
delta = B * get_rows(lora_a, tokens) * scale      // 也是查表 + 升维
cur = cur + delta
```

这就是转换脚本要单独把 `token_embd.lora_a` 转置的原因。

### 3.5 一个 q_proj 的完整数字走查

设 `in=out=4096, T=3, r=16, alpha=32, adapter_scale=1`：

| 步骤 | ggml 操作 | 形状 |
|------|-----------|------|
| 原路径 | `mul_mat(W, x)` | W `[4096,4096]` x `[4096,3]` -> `[4096,3]` |
| 降维 | `mul_mat(A, x)` | A `[4096,16]` x `[4096,3]` -> `[16,3]` |
| 升维 | `mul_mat(B, ...)` | B `[16,4096]` x `[16,3]` -> `[4096,3]` |
| 缩放 | `scale(..., 2.0)` | `[4096,3]` |
| 合并 | `add(原路径, 缩放后)` | `[4096,3]` |

`get_n_nodes()` 的估算就是每个 ab_map 项 6 个节点（2 次 mul_mat、scale、add，加 A/B 张量本身，`src/llama-adapter.h:85-87`）。

---

## 4. server 端：多 LoRA、按请求切换、aLoRA

### 4.1 启动时加载

```
llama-server --lora adapter1.gguf --lora-scaled adapter2.gguf:0.5
  -> common_params.lora_adapters: [{path, scale, task_name, prompt_prefix, ptr}]
  -> 启动时 llama_adapter_lora_init 全部加载         common/common.cpp:1226-1240
  -> 默认立即应用：common_set_adapter_lora          common/common.cpp:1397
     除非 --lora-init-without-apply，等 POST /lora-adapters 再启用
```

### 4.2 按请求切换（每个 task 自带 lora 列表）

```mermaid
sequenceDiagram
    autonumber
    participant R as HTTP 请求
    participant T as process_single_task
    participant S as launch_slot_with_task
    participant B as decode (每批一次)
    participant M as llama_context

    R->>T: params.lora = ["adapter2"]
    T->>S: launch_slot_with_task
    S->>S: construct_lora_list -> slot.lora     server-context.cpp:1721
    S->>S: lora_should_clear_cache? -> prompt.tokens.clear()  :1724, server-common.cpp:117
    B->>B: 每批开始时 common_set_adapter_lora(ctx, slot_batched->lora)  :3588
    B->>M: llama_set_adapters_lora -> loras map
```

两个细节：

- **不同 LoRA 的请求不能合进同一批**：`can_batch_with` 要求 `are_lora_equal`（见 16 笔记 §8.1），否则拆批。
- **LoRA 改变可能导致 KV 失效**：`lora_should_clear_cache` 判断切换是否会让已缓存 prompt 的 KV 不再正确，成立就清空该 slot 的 token 记录，重新 prefill。

### 4.3 aLoRA：prompt 里的激活串

aLoRA 是"带激活词"的 LoRA：adapter GGUF 里存有 `adapter.alora.invocation_tokens`（一段 token 序列）。请求 prompt 里只有出现这段序列，LoRA 才生效：

```
请求 token 序列: [ ..., "<|start_of_turn|>", "用", "颜文字", ... ]
adapter 的 invocation_tokens: ["用","颜文字"]
                                ^ 反向扫描匹配
  找到 -> 激活，记录 alora_invocation_start   server-context.cpp:1763-1781
  没找到 -> slot.lora[i].scale = 0（等效未启用）  :1774-1777
```

实现上是**从 prompt 末尾反向扫描**匹配（`:1756-1772`）。`alora_invocation_start` 还用于控制 batch 填充的边界（`:1752-1756` 附近，避免把激活串之前的 token 和激活后的混在一批里做缓存判断）。

### 4.4 离线合并：`llama-export-lora`

如果想固化成一个模型文件，用 `tools/export-lora`：

```
llama-export-lora -m base.gguf --lora adapter.gguf -o merged.gguf
```

它把 `W + scale * BA` 直接写进新 GGUF，之后推理不再需要 adapter。适合分发；运行时叠加（本节 3.2）适合动态切换。

---

## 5. 常见坑与排查表

| 现象 | 原因 | 定位 |
|------|------|------|
| `model arch and LoRA arch mismatch` | adapter 与 base 不是同一架构 | `src/llama-adapter.cpp:207-211` |
| `LoRA tensor 'x' does not exist in base model` | 张量名对不上（多半是 base 模型选错/版本不同） | `:330-333` |
| `lora_a tensor is not transposed` | 用了旧 finetune 示例产出的 adapter | `:365-367` |
| `unexpected suffix` | adapter 里有 lora_a/lora_b 之外的张量（norm 除外） | `:287-293` |
| LoRA 不生效 | `--lora-init-without-apply` 后没调 POST /lora-adapters；或 aLoRA 激活串不在 prompt | `common/common.h:513`、`server-context.cpp:1774` |
| 切换 LoRA 后回答异常 | 旧 KV 基于别的 LoRA 计算；需要清 cache | `lora_should_clear_cache`，`server-common.cpp:117` |
| 多 LoRA 显存涨 | 每个 adapter 的 A/B 都常驻；`--lora-scaled` 只改权重不减显存 | `llama_adapter_lora_init_impl` 分配处 |
| 量化模型 + LoRA 精度 | base 权重仍量化，A/B 单独精度；叠加发生在输出域 | `build_lora_mm` 的 mul_mat |

---

## 6. 学习路径

1. 用一个公开的小 LoRA（HuggingFace）跑 `convert_lora_to_gguf.py`，用 `gguf_dump.py` 看 metadata 和张量名；
2. 对照 §2.3 的配对逻辑手算一遍 `ab_map` 的 key；
3. 在 `llama-cli` 加 `LLAMA_LOG_DEBUG=1`，观察 `loading lora adapter from ...` 与 `lora for 'blk.0.attn_q.weight' -> 'CUDA0'` 日志；
4. 起 server 用两个不同 `--lora` 的请求，观察 `can_batch_with` 拆批与 `common_set_adapter_lora` 的调用时机；
5. 读 01 的设计点 2、16 的 §8.1（lora 相等才可合批）与 04（切换时 KV 失效）串起来。
