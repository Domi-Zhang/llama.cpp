# 12b - server API 与状态管理（prompt cache / slots save）

> 定位：12 讲 server 的架构（HTTP/队列/槽位），16 讲多序列；本篇讲**对外接口**和**状态复用**：端点清单、SSE 格式、prompt cache、`/slots` 保存/恢复、context checkpoints。
> 前置：12（server 架构）、16（多序列/slot）、04b（memory 的 state_write/read）。
> 衔接：读完本篇可看 05（采样参数如何进请求）、13（chat template 与 `/apply-template`）、17（`/lora-adapters`）；状态序列化的底层在 04b 的 `state_write/state_read`。
> 日期：2026-12-07 | 状态：完成

---

## 0. 一张图：HTTP -> 任务队列 -> 结果队列 -> SSE

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端
    participant H as HTTP 线程
    participant Q as 任务队列
    participant M as 主线程(update_slots)
    participant R as 结果队列
    participant S as SSE 生成器

    C->>H: POST /completion {stream:true}
    H->>Q: post(server_task COMPLETION)
    H->>R: 注册 response_reader(id)
    Q->>M: process_single_task -> slot
    M->>M: pre_decode / decode / post_decode
    M->>R: send(partial/final result)
    R-->>S: next() 取结果
    S-->>C: data: {...}\n\n ... data: [DONE]\n\n
```

- HTTP 线程只做"解析请求 + 发任务 + 等结果"（`server-context.cpp:4110` 的 `handle_completions_impl`）。
- 主线程做真正的推理（12 §5）。
- 结果通过 `server_response_reader` 回到 HTTP 线程，再按 SSE 写出（`:4266-4360`）。

---

## 1. 端点全景（`tools/server/server.cpp:188-228`）

### 1.1 元信息与运维

| 端点 | 方法 | 作用 | 开关/说明 |
|------|------|------|-----------|
| `/health`, `/v1/health` | GET | 健康检查 | 公开端点，不校验 API key |
| `/props` | GET/POST | 模型信息（n_ctx、chat template、默认采样参数等） | |
| `/metrics` | GET | Prometheus 指标 | 需 `--metrics`（`common.h:642`） |
| `/models`, `/v1/models` | GET | 模型列表（router 模式） | 公开端点 |
| `/slots` | GET | 槽位状态 | 需 `--slots`（默认 true，`common.h:640`） |

### 1.2 生成

| 端点 | 说明 |
|------|------|
| `/completion`（legacy）、`/completions` | 原生 completion API（`common_params` 风格参数） |
| `/v1/completions` | OpenAI completions 兼容 |
| `/chat/completions`、`/v1/chat/completions` | chat 模板 + 消息格式（13） |
| `/v1/chat/completions/control` | 运行中控制（停止/继续等） |
| `/v1/responses`、`/responses` | OpenAI Responses API 兼容 |
| `/v1/messages` | Anthropic Messages API 兼容 |
| `/infill` | 代码补全（FIM） |

### 1.3 嵌入 / 重排 / 音频

| 端点 | 说明 |
|------|------|
| `/embedding`（legacy）、`/embeddings`、`/v1/embeddings` | 嵌入（20 笔记计划） |
| `/rerank`、`/reranking`、`/v1/rerank`、`/v1/reranking` | 重排 |
| `/audio/transcriptions`、`/v1/audio/transcriptions` | 语音转写（多模态） |

### 1.4 工具类

| 端点 | 作用 |
|------|------|
| `/tokenize` / `/detokenize` | 文本与 token id 互转（11） |
| `/apply-template` | 只渲染 chat template，不推理（13） |
| `/chat/completions/input_tokens`、`/responses/input_tokens`、`/v1/messages/count_tokens` | 只数 token，不生成 |
| `/lora-adapters` GET/POST | 列出/热切换 LoRA（17） |
| `/slots/:id_slot` POST | 槽位 save/restore/erase（本篇 §5） |

> router 模式下这些路由会被代理到对应的子模型（`server.cpp:152-179`），对外接口不变。

### 1.5 一个最小请求例子

```bash
curl -s http://localhost:8080/completion \
  -d '{"prompt":"1+1=", "n_predict":8, "stream":true}'
```

响应（SSE，简化）：

```
data: {"content":"2","stop":false,"id_slot":0,"tokens":[...]}
data: {"content":"。","stop":false,...}
data: {"content":"","stop":true,"timings":{...}}
data: [DONE]
```

---

## 2. 请求处理模型：任务与结果队列

### 2.1 任务类型（本篇相关）

| 类型 | 触发 | 处理 |
|------|------|------|
| `SERVER_TASK_TYPE_COMPLETION` | `/completion` 等 | 进 slot，prefill+generate |
| `SERVER_TASK_TYPE_METRICS` | `/metrics`、`/slots` | 主线程收集统计后回结果 |
| `SERVER_TASK_TYPE_SLOT_SAVE` | `POST /slots/:id?action=save` | `llama_state_seq_save_file` |
| `SERVER_TASK_TYPE_SLOT_RESTORE` | `...action=restore` | `llama_state_seq_load_file` |
| `SERVER_TASK_TYPE_SLOT_ERASE` | `...action=erase` | 清文件 |

### 2.2 结果读取

`handle_completions_impl` 把任务 post 进队列后，用 `server_response_reader` 等结果：

```cpp
// server-context.cpp:4266
res->content_type = "text/event-stream";
res->next = [..](std::string & output) -> bool {
    ...
    auto result = rd.next(...);           // 阻塞等待下一条
    output = format_oai_sse(result->to_json());
};
```

非流式请求则等 `final` 结果一次性返回 JSON。

---

## 3. SSE 格式

### 3.1 标准 OAI SSE

`format_oai_sse`（`tools/server/server-common.cpp:1348-1365`）：

```
data: {json}\n\n
```

- 以 `data: ` 开头，**两个换行**结束一条消息（RFC 8895）；
- 数组会被拆成多条事件；
- 流结束发 `data: [DONE]\n\n`（`server-context.cpp:4304`）；
- 保活 ping 发 `:\n\n`（注释行，`:4327`），间隔 `--sse-ping-interval`，默认 30s（`common.h:606`）。

### 3.2 三种兼容格式

| 格式 | 函数 | 结构 |
|------|------|------|
| OpenAI chat/completion | `format_oai_sse` | `data: {...}` |
| OpenAI Responses | `format_oai_resp_sse` | `event: xxx\ndata: {...}` |
| Anthropic | `format_anthropic_sse` | `event: xxx\ndata: {...}` |

### 3.3 部分响应里有什么

`send_partial_response`（`server-context.cpp:2061-2102`）填充：

- `content`：本 token 的文本片段；
- `tokens`：token id（`return_tokens`）；
- `is_progress` / `progress{total, cache, processed, time_ms}`：`return_progress` 时的 prefill 进度；
- `timings`：`timings_per_token` 或结束时；
- `prob_output`：`n_probs > 0` 时的候选概率。

---

## 4. prompt cache（`--cache-ram`）

### 4.1 它缓存什么

`server_prompt`（`tools/server/server-task.h:592-622`）：

```
tokens       : prompt token 序列
data.main    : 目标上下文的 KV/状态字节
data.drft    : 草稿模型（speculative）的状态字节
checkpoints  : 该 prompt 的 context checkpoints（§6）
```

本质是把**某个 slot 处理完 prompt 后的完整状态**存到内存，下次遇到相似 prompt 直接恢复，省 prefill。

### 4.2 触发与流程（`server-context.cpp:1563-1671`）

```mermaid
flowchart TD
    T["新任务"] --> S["get_available_slot"]
    S --> ID{"指定 id_slot?"}
    ID -->|是| BYID["按 id 选 slot"]
    ID -->|否| SIM["按 LCP 相似度选 slot<br/>thold = 0.1  common.h:659"]
    SIM --> BEST{"找到 sim > 0.1?"}
    BEST -->|否| LRU["按 LRU 选空闲 slot"]
    BYID --> UC
    BEST -->|是| KEEP{"f_keep < 0.5?"}
    KEEP -->|是| UC["update_cache = true"]
    KEEP -->|否| NO
    LRU --> UC
    UC --> SAVE["ret->prompt_save(cache)<br/>存旧 prompt"]
    SAVE --> LOAD["ret->prompt_load(cache, 新tokens)"]
    LOAD --> UP["cache->update()<br/>LRU 淘汰"]
```

- 默认 `cache_ram_mib = 8192`（8 GiB），`0` 关闭，`-1` 不限（`common.h:613`）。
- 只对 `COMPLETION` 类型更新缓存（`:1650-1651`）。
- `--cache-idle-slots` 时 idle slot 也会主动存入缓存（`:2408-2416`）。

### 4.3 存：`slot.prompt_save`（`server-context.cpp:216-242`）

```cpp
size_t size_tgt = llama_state_seq_get_size_ext(ctx_tgt, id, NONE);
size_t size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, NONE) : 0;
auto * cur = prompt_cache.alloc(prompt, size_tgt, size_dft);
llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), size_tgt, id, NONE);
if (ctx_dft) llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), size_dft, id, NONE);
```

`alloc`（`server-task.cpp:1623-1676`）还会：

- 若新 prompt 已完整存在于缓存 -> 跳过；
- 删除"被新 prompt 完全包含"的旧条目；
- 内存不够（`bad_alloc`）时把 `limit_size` 降到当前 40% 并淘汰。

### 4.4 取：`prompt_cache.load`（`server-task.cpp:1678-1751`）

对每个缓存条目计算两个分数：

```
lcp     = 缓存 tokens 与新 tokens 的最长公共前缀
f_keep  = lcp / 缓存长度     （保留了多少旧上下文）
sim     = lcp / 新 prompt 长度（覆盖了多少新 prompt）
```

规则：

- `f_keep < 0.25` 的条目直接跳过（"不要为了新 prompt 把大块旧上下文丢掉"）；
- 只有 `f_keep` 和 `sim` **都**比当前最优更好才替换。

数字例子：

```
缓存 A: 1000 token, lcp=900 -> f_keep=0.9, sim=0.9
缓存 B:  200 token, lcp=180 -> f_keep=0.9, sim=0.18
新 prompt 1000 token
=> A 胜出（sim 更高），恢复 A 的状态，只需 prefill 剩余 100 token
```

恢复用 `llama_state_seq_set_data_ext`（对目标/draft ctx 各一次）。

### 4.5 淘汰：`update()`（`server-task.cpp:1753-...`）

- 按容量限额从**最旧**条目开始删（`pop_front`）；
- 至少保留 1 条；
- 根据平均每 token 字节数动态调整 token 上限。

---

## 5. 状态保存/恢复（`/slots/:id_slot`）

### 5.1 底层 API

| API | 作用 |
|-----|------|
| `llama_state_seq_get_size_ext(ctx, seq, flags)` | 查询某序列状态大小 |
| `llama_state_seq_get_data_ext(ctx, dst, size, seq, flags)` | 写状态到内存 |
| `llama_state_seq_set_data_ext(ctx, src, size, seq, flags)` | 从内存恢复 |
| `llama_state_seq_save_file(ctx, path, seq, tokens, n)` | 写文件 |
| `llama_state_seq_load_file(ctx, path, seq, tokens_out, cap, &n)` | 读文件 |

flags（`include/llama.h:887-906`）：

- `LLAMA_STATE_SEQ_FLAGS_NONE`：完整状态；
- `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`：只存部分（ISWA 等复合 memory 用）；
- `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`：直接设备内存读写。

底层落点：`llama_context::state_seq_get_data`（`src/llama-context.cpp:2927-2944`）→ `memory->state_write(io, seq_id, flags)`（04b §1.1）。

### 5.2 文件格式（`src/llama-context.cpp:3088-3106`）

```
u32 magic
u32 version
u32 n_tokens
llama_token[n_tokens]
state bytes...
```

读取时校验 magic/version（`:3049-3057`）和 token 容量（`:3061-3066`）。

### 5.3 端点与任务

```
POST /slots/0?action=save    {"filename": "slot0.bin"}
POST /slots/0?action=restore {"filename": "slot0.bin"}
POST /slots/0?action=erase   {"filename": "slot0.bin"}
```

- 路由在 `server.cpp:228`，处理函数 `handle_slots_save/restore/erase`（`server-context.cpp:5158-5260`）；
- 任务类型 `SLOT_SAVE/RESTORE/ERASE`，主线程处理（`:2519-2635`）；
- 文件名经过 `fs_validate_filename` 校验，路径拼 `--slot-save-path`（`common.h:656`）；
- slot 正在处理时任务被 `defer`（`:2531-2536`）；
- 多模态（mtmd）slot 不支持保存（`check_no_mtmd`）。

例子：

```bash
curl -s http://localhost:8080/slots/0?action=save \
  -d '{"filename":"chat1.bin"}'
# {"id_slot":0,"filename":"chat1.bin","n_saved":1234,"n_written":...}
```

### 5.4 prompt cache vs slots save

| | prompt cache | `/slots` save |
|--|--------------|---------------|
| 存储 | 内存（--cache-ram） | 文件（--slot-save-path） |
| 触发 | 自动（相似度/LRU） | 手动 HTTP |
| 范围 | 按 prompt 相似度复用 | 精确恢复某个 slot |
| 生命周期 | 服务进程内 | 可跨进程/重启 |
| 典型用途 | 多轮/重复 system prompt | 会话快照、迁移 |

---

## 6. context checkpoints（部分状态）

### 6.1 为什么需要

SWA/hybrid/recurrent 模型的"完整状态"很大或无法部分删除（04b §4）。server 会在 prefill 过程中**每隔一段存一个部分状态快照**，恢复时从最近的 checkpoint 继续，而不是从头 prefill。

### 6.2 参数与结构

- `--ctx-checkpoints`：每 slot 最大 checkpoint 数，默认 32（`common.h:611`）；
- `--checkpoint-min-step`：最小间隔 token，默认 256（`common.h:612`）；
- `common_prompt_checkpoint`（`common/common.h:1065-1077`）：`n_tokens/pos_min/pos_max` + `data_tgt/data_dft/data_spec`。

```mermaid
flowchart LR
    P["prefill 4096 token"] --> C1["ckpt@512"]
    P --> C2["ckpt@1024"]
    P --> C3["ckpt@..."]
    R["恢复请求"] --> PICK{"找 pos_next 之前最近的 ckpt"}
    PICK --> C2
    C2 --> CONT["从 ckpt 之后继续 prefill"]
```

### 6.3 创建与失效

- `create_checkpoint`（`server-context.cpp:2324-2351`）：超过数量上限时删最旧；保存 tgt/dft/spec 状态。
- 恢复时找 `pos_max <= pos_next` 的最近 checkpoint（`:3279-3306`）；
- `pos_next` 之后已失效的 checkpoint 会被删除（`:3318-3328`）；
- 找不到可用 checkpoint 时强制全量重算（`:3309-3314`）。

> 代码里有 TODO：SWA 模型下 checkpoint 覆盖的 `[pos_min, pos_max]` 并不严格成立（`:2337-2339`），这类模型要小心依赖 checkpoint。

---

## 7. 常见坑

| 现象 | 原因 | 定位 |
|------|------|------|
| `/metrics` 404 | 没开 `--metrics` | `common.h:642` |
| 流式收不到 `[DONE]` | 错误终止或客户端提前关闭 | `:4338-4342` |
| 长思考时连接断开 | 没有 ping；调小 `--sse-ping-interval` | `:4317-4328` |
| 相似 prompt 没有加速 | `--cache-ram 0` 或相似度低于 0.1 | `common.h:613,659` |
| prompt cache 反而变慢 | 每次恢复/保存状态开销 > 省下的 prefill | 观察 `prompt cache update took` 日志 |
| `/slots` save 返回 400 | slot 正在处理 / 文件名非法 / 多模态 | `:2531,5162,2521` |
| restore 失败 | 文件版本/magic 不符或 KV 空间不足 | `:3053,2585-2588` |
| 重启后状态丢失 | prompt cache 只在内存；要跨重启用 slots save | §5.4 |
| checkpoint 恢复后结果异常 | SWA 模型 checkpoint 范围假设 | `:2337-2339` |

---

## 8. 学习路径

1. 起 server，用 curl 逐个打 `/health`、`/props`、`/metrics`、`/tokenize`、`/completion`；
2. 用 `stream:true` 抓原始 SSE 输出，对照 §3 的格式；
3. 连续发两次相同 system prompt 的请求，看日志里 `selected slot by LCP similarity` 与 `prompt cache update took`；
4. 用 `/slots/0?action=save` 存文件，重启 server 后 restore，对比恢复后的回答；
5. 读 `common_prompt_checkpoint` 与 `create_checkpoint`，理解 SWA/hybrid 的部分状态恢复；
6. 回 12 的架构图，把本篇端点映射到 HTTP/队列/slot 三层。
