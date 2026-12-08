# 13b - autoparser 与工具调用解析

> 定位：13 讲"消息如何渲染成 prompt"（输入侧），14 讲 PEG/GBNF；本篇讲**输出侧**：模型吐出的一段文本如何被解析成 content / reasoning / tool_calls，并如何与 grammar 触发配合。
> 前置：13（chat template 与 Jinja）、14（PEG）、05（grammar 采样）。
> 衔接：读完本篇可回 12 看 `/v1/chat/completions` 如何把解析结果序列化成响应；`autoparser` 的 grammar 部分依赖 14 的 PEG/GBNF 机制。
> 日期：2026-12-07 | 状态：完成

---

## 0. 问题：模型输出是"一段文本"

模型只会吐出 token 序列，例如：

```
<tool_call>{"name":"get_weather","arguments":{"location":"Paris","unit":"celsius"}}</tool_call>
```

server 需要把它变成结构化消息：

```json
{"role":"assistant","content":null,
 "tool_calls":[{"function":{"name":"get_weather","arguments":"{\"location\":\"Paris\",...}"}}]}
```

每个模型的模板格式都不同（`<tool_call>`、`[TOOL_CALLS]`、`<function=X>`、XML `<param=...>`...），而且还要区分 **content / reasoning / tool_calls** 三部分。手写解析器会爆炸，所以 llama.cpp 做了 **autoparser：分析模板 → 自动生成 PEG 解析器**。

---

## 1. 总体架构：差分分析 + PEG 生成

来自 `docs/autoparser.md` 的两阶段设计：

```mermaid
flowchart TD
    T["chat template（Jinja 源文本）"] --> A["阶段1: autoparser::autoparser(tmpl)<br/>差分分析"]
    A --> R["analyze_reasoning"]
    A --> C["analyze_content"]
    A --> TL["analyze_tools"]
    R --> G["阶段2: peg_generator::generate_parser(tmpl, inputs, analysis)"]
    C --> G
    TL --> G
    G --> P["PEG parser<br/>+ 可选 GBNF grammar"]
    P --> CP["common_chat_params<br/>prompt / parser / grammar / triggers / preserved_tokens"]
    CP --> OUT["模型输出 -> 结构化 common_chat_msg"]
```

调用点：`common/chat.cpp:2525-2527`（`common_chat_templates_apply_jinja` 内部）。

### 1.1 核心机制：差分比较（differential comparison）

同一模板渲染两次，只改一个变量，然后比较输出差异：

```cpp
compare_variants(tmpl, params_A, params_modifier)
```

产生一个 `diff_split`：

```
prefix : A 和 B 的公共前缀
suffix : A 和 B 的公共后缀
left   : 只属于 A 的片段
right  : 只属于 B 的片段
```

**例子**（reasoning 检测 R1）：A 不带 `reasoning_content`，B 带。

```
A 渲染:  <|assistant|>Paris
B 渲染:  <|assistant|>Let me think...</think>Paris

diff.left  = ""（A 的独特部分）
diff.right = "Let me think...</think>"（B 的独特部分）
=> 从 right 里提取出 reasoning 的 start/end 标记
```

这个过程对 reasoning / content / tools 各做一遍（R1-R3、C1、T1-T7），全部是"改一个输入看模板输出怎么变"。

---

## 2. 分析结果三块

### 2.1 reasoning（`analyze_reasoning`，`common/chat-auto-parser.h:254-274`）

| mode | 含义 |
|------|------|
| `NONE` | 没有 reasoning 标记 |
| `TAG_BASED` |` 这类标签（start 可为空 = 只靠结束符） |
| `TOOLS_ONLY` | reasoning 只出现在工具调用响应里 |

### 2.2 content（`analyze_content`，`:280-295`）

| mode | 含义 |
|------|------|
| `PLAIN` | 内容没有包裹标记 |
| `ALWAYS_WRAPPED` | 总是被包：`<response>...</response>` |
| `WRAPPED_WITH_REASONING` | 只有存在 reasoning 时才包裹 |

### 2.3 tools（`analyze_tools`，`:301-361`）

四种格式 + call id 位置：

| tool_format | 含义 | 例子 |
|-------------|------|------|
| `NONE` | 不支持工具 | — |
| `JSON_NATIVE` | 整体是 JSON | `{"name":"X","arguments":{...}}` |
| `TAG_WITH_JSON` | 函数名在标签里，参数是 JSON | `<function=X>{"a":1}</function>` |
| `TAG_WITH_TAGGED` | 函数名和参数名都在标签里 | `<function=X><param=a>1</param></function>` |

`call_id_position`：`NONE / PRE_FUNC_NAME / BETWEEN_FUNC_AND_ARGS / POST_ARGS`。

---

## 3. 三类工具格式的具体样子

### 3.1 JSON_NATIVE

```json
<tool_call>
{"name": "get_weather", "arguments": {"location": "Paris", "unit": "celsius"}}
</tool_call>
```

变体：

```json
[TOOL_CALLS][{"name":"calculate","arguments":{"expr":"2+2"}}]     (Mistral Nemo)
{"get_weather": {"location":"Paris"}}                             (函数名作 JSON key)
{"function":{"name":"X","arguments":{...}}}                       (嵌套)
```

### 3.2 TAG_WITH_JSON

```xml
<function=get_weather>{"location":"Paris","unit":"celsius"}</function>
```

### 3.3 TAG_WITH_TAGGED

```xml
<function=get_weather>
<param=location>Paris</param>
<param=unit>celsius</param>
</function>
```

规则：字符串值不带引号；非字符串（对象/数字）按 JSON 解析（`docs/autoparser.md:168-176`）。

---

## 4. 生成物：`common_chat_params`

`common/chat.h:209-219` 里包含：

```
prompt            : 渲染好的输入
parser            : 生成的 PEG 解析器
grammar           : 可选 GBNF（工具存在且 trigger 非空时）
grammar_triggers  : 从 section_start / per_call_start 提取
preserved_tokens  : 所有标记的并集（防止 tokenizer 把它们拆坏）
```

### 4.1 generation prompt 与 reasoning prefill

模板渲染两次（`add_generation_prompt=false/true`）取差值，得到 `generation_prompt`：

- 解析时先把它 prepend 到模型输出前（`wrap_for_generation_prompt`）；
- 同时 tokenize 后喂给 grammar sampler（`grammar_prefill`），让 grammar 从已有位置继续；
- 三种情况（start+end / 只有 start / start 不在末尾）决定 reasoning 初始状态（`docs/autoparser.md:59-63`）。

### 4.2 与 grammar 的关系

如果模板里有工具标记，autoparser 会生成 GBNF 并设置 **grammar trigger**（`section_start` 或 `per_call_start`）。模型一输出到触发词，grammar 才被激活，避免整段内容都被工具 grammar 约束（14 §懒 grammar）。这解决了"工具调用必须合法 JSON，但普通回答不受限制"的问题。

---

## 5. 流式解析：边生成边结构化

模型按 token 流式输出，PEG parser 必须能处理"半截"输入：

- **缓冲参数**（`common_chat_peg_mapper`）：`tool_name` 还没出现时，参数文本先进 `args_buffer`；name 确定后一次性 flush 到 `current_tool->arguments`（`docs/autoparser.md:427-433`）。
- **`closing_quote_pending`**：TAG_WITH_TAGGED 的字符串参数收尾时补 `"`。
- **brace 自动闭合**：工具结束时未闭合的 `{` 自动补上（容错）。
- **不提前关闭**：用 `peek(per_call_end)` 避免流式中间就判定工具结束（`:415`）。

```mermaid
sequenceDiagram
    autonumber
    participant M as 模型 token 流
    participant P as PEG parser
    participant MP as mapper
    participant C as common_chat_msg

    M->>P: "<tool_call>{\"na"
    P->>MP: 进入 tool_section
    M->>P: "me\":\"get_weather\",\"arg"
    P->>MP: buffered args += ...
    M->>P: "uments\":{\"location\":\"Pa"
    P->>MP: buffered args += ...
    M->>P: "ris\"}}</tool_call>"
    P->>MP: 工具结束 -> flush args
    MP->>C: tool_calls[{name, arguments}]
```

---

## 6. 入口与开关

- 渲染+解析的入口：`common_chat_templates_apply_jinja`（`common/chat.cpp:2422`）；
- 特殊模板先走专用 handler（GPT-OSS、Functionary v3.2、Ministral 等），其余走 autoparser（`docs/autoparser.md:244`）；
- 解析入口：`common_chat_parse`（`common/chat.cpp:2628`）；
- server 侧：`/v1/chat/completions` 把 `tools` 传给模板与解析器，`reasoning_format` 决定是否提取 reasoning；
- 开关：模板 caps（`supports_tool_calls` / `supports_parallel_tool_calls`）决定 tools 分析是否运行（`docs/autoparser.md:532`）。

---

## 7. 调试工具

| 工具 | 用途 |
|------|------|
| `llama-debug-template-parser template.jinja` | 显示检测到的格式、标记、生成的 PEG、GBNF |
| `llama-template-analysis template.jinja` | 模板分析 |
| `LLAMA_ARG_LOG_VERBOSITY=2` | 打印差分分析过程 |
| `tests/test-chat.cpp:947-1043` 的 `peg_tester` | 用链式 API 写解析测试 |

调试顺序建议：

1. 先跑 `llama-debug-template-parser`，确认 `tool_format` 与 markers 是否正确；
2. 不对就加 workaround（`common/chat-diff-analyzer.cpp` 的 workarounds 数组，`docs/autoparser.md:353-359`）；
3. 差分根本抓不到就写专用 handler（放在 chat.cpp 的 autoparser 之前）。

---

## 8. 常见坑

| 现象 | 原因 | 定位 |
|------|------|------|
| 工具调用解析不出来 | 模板 caps 没声明 `supports_tool_calls`，tools 分析被跳过 | `docs/autoparser.md:532` |
| 输出有工具标记但被当普通文本 | 未识别格式 -> `build_parser` 返回 `eps()`（优雅降级） | `:534` |
| reasoning 和 content 混在一起 | reasoning 标记提取错误 / workaround 未命中 | `:353-359` |
| 流式时工具名/参数错位 | 增量解析的 buffering 问题，检查 `args_buffer` | `:427-433` |
| grammar 一直约束整段输出 | 没设置 trigger，懒 grammar 未生效 | §4.2、14 |
| 工具 JSON 不合法 | 没启用/没触发 GBNF；或模型本身不守格式 | 14、§4.2 |
| 特殊模型行为异常 | 走了 autoparser 但需要专用 handler | `docs/autoparser.md:524` |
| `preserved_tokens` 缺失 | 标记被 tokenizer 拆开 | `:25` |

---

## 9. 学习路径

1. 用 `llama-debug-template-parser` 分析一个你关心的模型模板，看三类 marker；
2. 对照 §3 的三个例子，手写一份 `common_chat_msg` 的目标结构；
3. 读 `compare_variants` 与 `calculate_diff_split`（`common/chat-auto-parser-helpers.h:68`），理解差分如何工作；
4. 读 `build_tool_parser_tag_tagged` 的生成逻辑（`docs/autoparser.md:408-415`）；
5. 回 14 看 GBNF trigger 如何在采样期生效，回 12 看解析结果如何序列化成响应。
