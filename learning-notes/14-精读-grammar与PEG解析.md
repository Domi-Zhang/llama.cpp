# 精读：Grammar 采样约束与 PEG 解析（llama-grammar.cpp + common/peg-parser）

> 日期：2026-08-13 | 核心文件：`src/llama-grammar.cpp`（1510 行）+ `common/peg-parser.cpp`（2256 行）/`common/peg-parser.h`（536 行）
> 2026-08-17 修订：扩充为初学者详细版（文法入门+栈演进手算）
> 2026-12-08 补强：§3.2.1 JSON schema -> GBNF 实例、§三 grammar 在采样链的精确挂载与 lazy grammar 衔接
> 前置：读过 `05`（grammar 是采样链的一节）。文档：`docs/development/parsing.md`（288 行）、`docs/autoparser.md`。
> 衔接：采样链位置见 `05 §4.3`；自动触发与工具解析见 `13b`；`json_schema` 的 HTTP 入口见 `12b`。
> 作用：让模型输出强制符合某语法（JSON schema、代码、固定格式），是 llama.cpp 结构化输出的基础。

## 0. 问题：LLM 会输出"不合法 JSON"

故事从一句抱怨开始。你让模型返回 JSON，它可能给你：

```
{"name": "Alice", "age": 30,}      <- 末尾多了逗号
{"name": "Alice", "age": 30         <- 缺右花括号
我帮你查了一下：{"name": "Alice"}   <- JSON 前面插了散文
```

`json.loads` 一Parse就抛错。这类问题**不能**靠"提示词写得更严格"根治--LLM 是概率采样，总有非零概率走偏，长输出里几乎必然出现一次。

**约束采样（constrained sampling）**换个思路：每一步采样时，把"会让输出违反语法"的候选 token 直接屏蔽（`logit = -INFINITY`），模型只能在合法分支里挑。这样无论模型多想乱说，输出注定合法。这就是 llama.cpp 的 `grammar` 采样器（`llama-sampler.cpp:2519`）。

llama.cpp 用 **GBNF**（Grammar BNF）描述语法，用 `src/llama-grammar.cpp` 里的"栈式 VM"做约束。本篇先讲文法基础，再讲 GBNF 怎么写，然后手算栈怎么随生成推进，最后讲 PEG 解析器（`common/peg-parser.*`）如何把更复杂的语法编译成 GBNF。

## 1. 文法基础 5 分钟入门

### 1.1 终结符 / 非终结符 / 规则 / 推导

**文法（grammar）**是一组重写规则。以经典例子：

```
S -> "a" S "b" | "ab"
```

读法：
- `S` 是**非终结符**（nonterminal，可继续展开的名字）
- `"a"`、`"b"` 是**终结符**（terminal，字面字符）
- `|` 是"或"，分两个分支
- `->`（或 GBNF 里的 `::=`）读作"定义为"

**推导（derivation）**：从起始符号开始，反复把非终结符替换成它的某个分支，直到全是终结符。推导出 `aabb`：

```
S
=> "a" S "b"        # 用第一分支展开 S
=> "a" "ab" "b"     # 把内层 S 用第二分支展开
=> "aabb"           # 拼接所有终结符
```

而 `aabbb`、`abab`、`aab` 都无法从此文法推出，故非法。

### 1.2 PEG 与 CFG 的差别

上面这种文法叫 **CFG（上下文无关文法）**。CFG 的 `|` 是无序选择：两条分支都"可能"匹配，解析器可以挑任意一条，必要时回溯。

**PEG（解析表达式文法）**把 `|` 改成**有序选择 `/`**：左侧分支优先，左侧能匹配就用左侧，绝不试右侧。这看似小改动，实则消除歧义--同一文法只有一种解析结果。代价是：`A / B` 与 `B / A` 不等价，写规则要小心顺序（例如 `number / integer` 里 `number` 已涵盖 `integer`，`integer` 永远不被尝试）。

PEG 还有 `&A`（正向预查，不消耗输入）、`!A`（负向预查）等运算符，能表达 CFG 难以表达的东西（如"匹配到分隔符为止"）。

llama.cpp 的 GBNF 走 CFG 路线（支持歧义文法，靠多栈并行处理），而 `common/peg-parser` 是 PEG 路线（用 builder 组合语法，靠有序选择避免歧义）。两者关系后文展开。

## 2. 两种机制（总览）

| 机制 | 位置 | 用途 |
|---|---|---|
| **GBNF grammar** | `src/llama-grammar.cpp` | **采样时**强制约束输出 token |
| **PEG 解析** | `common/peg-parser.cpp` | 解析已生成文本，构建 AST；可编译成 GBNF |

关系：PEG 是「解析器」，grammar 是「约束采样器」。llama.cpp 用 PEG 描述更复杂的格式（如带 JSON schema 的工具调用），再编译成 GBNF 去约束采样。

## 3. GBNF 语法教学

### 3.1 一个 JSON 子集的 GBNF

```gbnf
root   ::= object                                  # 起始规则：必须是对象
object ::= "{" ws "}"                              # 空对象 {}
         | "{" ws member (ws "," ws member)* ws "}"  # 至少一个成员
member ::= json_string ws ":" ws value             # "key": value
value  ::= json_string | number | object | "true" | "false" | "null"
json_string ::= "\"" ( [^"\\] | "\\" . )* "\""     # 字符串，支持转义
number ::= [0-9]+ ("." [0-9]+)?                    # 简化版数字
ws     ::= [ \t\n]*                                # 可选空白
```

逐行注解：
- `root ::= object`：根规则只能展开成 `object`，所以输出必然以 `{` 开头。
- `::=` 是"定义为"，`|` 是分支（CFG 风格，无序）。
- `"{"` 是字面量，匹配字符 `{`。
- `[0-9]+`：字符类 `[0-9]` 加 `+`（一次或多次）。
- `[^"\\]`：字符类取反，匹配除 `"` 和 `\` 外的任意字符。
- `(...)*`：分组加 `*`（零次或多次）。
- `ws` 是辅助规则，被其他规则**引用**（写规则名即引用，类似函数调用）。
- `\` 在 GBNF 字符串里需要转义，所以文本里写 `"\\"` 表示一个反斜杠字符。

### 3.2 GBNF 写法速查

| 写法 | 含义 | 例 |
|---|---|---|
| `"abc"` | 字面字符串 | `"{"` |
| `[abc]` | 字符类（a/b/c 任一） | `[0-9]` |
| `[^abc]` | 取反字符类 | `[^"]` |
| `[a-z]` | 范围 | `[0-9a-fA-F]` |
| `.` | 任意字符 | `.*` |
| `*` `+` `?` | 重复 0+ / 1+ / 0或1 | `[0-9]+` |
| `{m,n}` | 重复 m~n 次 | `[0-9]{2,4}` |
| `A B C` | 序列（空格分隔） | `"{" ws "}"` |
| `A \| B` | 选择 | `"true" \| "false"` |
| `( ... )` | 分组 | `("a"\|"b")+` |
| `rule_name` | 规则引用 | `value` |
| `<[123]>` | 按 token id 匹配（少用） | `<[42]>` |

### 3.2.1 JSON schema 自动转 GBNF（server 的 `json_schema` 参数）

手写 GBNF 容易漏转义和分支，实际使用中更常见的是给一个 JSON schema，让转换器生成。入口是 `json_schema_to_grammar`（`common/json-schema-to-grammar.cpp:1158`），server 的 `json_schema` 请求字段会经 `tools/server/server-schema.cpp:256`、chat 模板路径经 `common/chat.cpp:2614` 调它；CLI 的 `--grammar-json` 在 `common/arg.cpp:1896-1915`。

用命令行脚本跑一个真实例子（`examples/json_schema_to_grammar.py`）：

```json
{
  "type": "object",
  "properties": {
    "name": {"type": "string"},
    "age":  {"type": "integer", "minimum": 0}
  },
  "required": ["name", "age"],
  "additionalProperties": false
}
```

```gbnf
age ::= ([0] | [1-9] [0-9]{0,15})
age-kv ::= "\"age\"" space ":" space age
char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})
name-kv ::= "\"name\"" space ":" space string
root ::= "{" space name-kv "," space age-kv space "}"
space ::= | " " | "\n"{1,2} [ \t]{0,20}
string ::= "\"" char* "\""
```

逐条对照：

| schema 特征 | 生成的 GBNF | 为什么这么写 |
|---|---|---|
| `type: object` + 两个 required 属性 | `root ::= "{" space name-kv "," space age-kv space "}"` | required 属性被**固定顺序、不可省略**地拼进序列；`additionalProperties:false` 让它不能再出现别的 key |
| 属性 `name` | `name-kv ::= "\"name\"" space ":" space string` | key 字面量 + 冒号 + 值规则；`\"` 是 GBNF 字符串里的转义引号 |
| 属性名顺序 | `name` 在前、`age` 在后 | 生成器按 schema 属性声明顺序（可用 `--prop-order` 调整）；required 优先于 optional |
| `type: string` | `char` 规则：排除引号/反斜杠/控制字符，再允许合法转义序列 | 保证输出是合法 JSON 字符串 |
| `type: integer, minimum: 0` | `age ::= ([0] \| [1-9] [0-9]{0,15})` | 最小值把负数分支删掉；`[1-9][0-9]{0,15}` 允许最多 16 位正整数（上限为 int64 安全范围） |
| 任意空白 | `space` 规则（见上方，含空分支、单个空格、换行+缩进） | 允许 `{"a":1}` 也允许带缩进的多行输出 |

两个重要细节：

1. **`space` 规则在每个 token 间隙都出现**：这是为了让模型可以自由输出美化后的 JSON（换行、缩进），同时语法上仍然合法。手写 GBNF 常忘这一点，导致约束过死、模型输出质量下降。
2. **schema 的 `$ref`/`oneOf`/`format` 等复杂特性**：内置转换器只支持子集；带外部 `$ref` 的 schema 需先用 `examples/json_schema_to_grammar.py` 离线展开，再以 `--grammar-file` 交给 server（`common/arg.cpp:1901`）。

生成出来的就是普通 GBNF，后续走同一套 `llama_grammar_parser::parse` -> 栈式 VM -> 约束采样，没有特殊路径。

### 3.3 解析过程（`llama_grammar_parser`）

GBNF 文本由 `llama_grammar_parser::parse(src)`（`llama-grammar.cpp:744`）解析。它是递归下降，共有四层：

```
parse                    <- 文本层：逐行切规则（:744）
 └─ parse_rule           <- 行层：解析 "LHS ::= RHS"（:716）
     └─ parse_alternates <- 分支集合层：处理规则体/分组里的 |（:444）
         └─ parse_sequence <- 序列层：解析一条分支内的符号（:461）
             ├─ parse_char / parse_hex     字面串与字符类里的字符
             ├─ parse_token                 <...> token
             ├─ parse_name / get_symbol_id  规则引用
             ├─ parse_int                   {m,n} 的数字
             ├─ handle_repetitions          展开 * + ? {m,n}
             └─ '(' 分支 ─────────────────> parse_alternates（递归，is_nested=true）
```

注意 `parse_alternates` 和 `parse_sequence` 是**互相递归**的，有两条方向的边：

1. `parse_alternates -> parse_sequence`：每条 `|` 分支调一次，结果用 `ALT` 拼进同一个 vector；
2. `parse_sequence -> parse_alternates`：只发生在 `(` 分支，把组体当成一条新规则解析。

记忆口诀：**parse 管文件，parse_rule 管行，parse_alternates 管 `|`，parse_sequence 管一行里的一串符号；`(` 会把序列层再送回分支层。**

分组里的 `|` 由**内层 `parse_alternates`** 消费，不会漏到外层。以 `("b" | "c")` 为例：

```
外层 parse_sequence 遇到 '('
  -> parse_alternates(..., is_nested=true)       // 内层，新的 rule 向量 R1
       parse_sequence 解析 "b"，遇到 '|' 就 break 返回
       while (*pos == '|'):                      // 内层处理 ALT
           R1 += ALT
           再调 parse_sequence 解析 "c"，遇到 ')' 返回
       R1 += END; add_rule(...); 返回
  -> 外层检查 ')'，R0 += RULE_REF <内层id>，继续
```

顶层规则体和分组走同一个函数，区别只在：规则体由 `parse_rule` 用 `is_nested=false` 调用一次；分组由 `parse_sequence` 用 `is_nested=true` 再调一次，并配一个新的 `sub_rule_id` 和新的局部向量；`is_nested=true` 还让内层 `parse_space` 允许换行。

| 函数 | 输入 | 输出/副作用 | 被谁调用 |
|---|---|---|---|
| `parse(src)` | 整段 GBNF 文本 | 依次调 `parse_rule`；结束后校验所有 `RULE_REF` 都有定义 | 外部入口 |
| `parse_rule(src)` | 一条 `name ::= ...` | 读 LHS 名字、拿 id、校验 `::=`、调 `parse_alternates`、吃掉行尾换行 | `parse`（循环） |
| `parse_alternates(src, rule_name, rule_id, is_nested)` | 一条规则的 RHS（或组体） | 新建局部 `rule` 向量；每条分支调一次 `parse_sequence`；分支间插 `ALT`；末尾 `END`；`add_rule` 存表 | `parse_rule`（`is_nested=false`）、`parse_sequence` 的 `(` 分支（`is_nested=true`） |
| `parse_sequence(src, rule_name, rule, is_nested)` | 一条分支的起点 | 往传入的 `rule` 引用里 append 元素；遇到 `\|`、`)`、换行等不认识的字符就 `break` 返回 | `parse_alternates`（首分支 + 每个 `\|` 后） |

几个容易混的点：

1. **`parse_rule` 不递归**，它是"行"层面的胶水；树状结构来自 `parse_sequence` 的 `(` 分支再调回 `parse_alternates`。
2. **只有 `parse_alternates` 创建 `rule` 向量**（`:449`），`parse_sequence` 只是拿到引用往里写。分组递归回 `parse_alternates` 会再建一个**新的**局部向量，即 3.3.1 节说的"内层/外层"。
3. **`is_nested` 是上下文标记**：`parse_rule` 传 `false`，分组传 `true`，一路传给 `parse_space`，决定换行算不算空白（组内允许换行，顶层换行是规则结束）。

`parse_sequence` 的 `while` 遇到不认识的字符就 `break`（`:709-710`），所以它返回时 `pos` 停在：

| 停在哪 | 含义 | 由谁接着处理 |
|---|---|---|
| `\|` | 还有下一个分支 | `parse_alternates` 的 while 循环 |
| `)` | 分组结束 | `parse_sequence` 的 `(` 分支检查并跳过 |
| `\r`/`\n`/`\0` | 规则结束 / 文本结束 | `parse_rule` 吃换行，`parse` 判断是否还有下一行 |

字符类 `[...]`、字面串 `"..."` 的内部闭合字符由各自分支自己消费，不会漏给上层。

结果是一张 `llama_grammar_rules`（`vector<vector<llama_grammar_element>>`），每条规则是一串 `llama_grammar_element`。元素类型见 `llama-grammar.h:13` 的 `enum llama_gretype`：
- `CHAR`/`CHAR_NOT`/`CHAR_RNG_UPPER`/`CHAR_ALT`/`CHAR_ANY`：字符相关
- `RULE_REF`：规则引用
- `ALT`/`END`：分支分隔 / 规则结束
- `TOKEN`/`TOKEN_NOT`：按 token id 匹配（用于 `<[id]>` 语法）

例如 `[0-9]+` 会被 `handle_repetitions`（`:472`）改写成等价的右递归规则（源码注释 :478-493 给出 `S+ -> S S'`，`S' ::= S S' | <空>`）。

**完整走一遍**：`root ::= "a" ("b" | "c")*`

```
parse(:744)
  parse_rule(:716)   LHS="root" -> get_symbol_id -> 0
    parse_alternates(:444, rule_id=0, is_nested=false)
      新建 rule 向量 R0
      parse_sequence(:461) --------------------------- 分支 1
        '"a"'  -> parse_char -> R0 += CHAR 'a'
        '('    -> generate_symbol_id("root") -> id 1
                  parse_alternates(:444, rule_id=1, is_nested=true)   <- 递归
                    parse_sequence -> R1 += CHAR 'b'; 遇到 '|' 返回
                    while '|' -> parse_sequence -> R1 += CHAR 'c'
                    R1 += END; add_rule(1, R1)
                  R0 += RULE_REF 1
        '*'    -> handle_repetitions(0, UINT64_MAX)
                  generate_symbol_id("root") -> id 2
                  构造 helper R2 = RULE_REF 1, RULE_REF 2, ALT, END
                  R0 += RULE_REF 2
        遇到换行，break，返回
      R0 += END; add_rule(0, R0)
    parse_rule 吃掉换行
  （无更多行）
  validation：检查 R0/R1/R2 里的 RULE_REF 都有非空规则
```

最终规则表：

```
R0 = [ CHAR 'a', RULE_REF 1, RULE_REF 2, END ]        // root
R1 = [ CHAR 'b', ALT, CHAR 'c', END ]                 // root_1 分组体
R2 = [ RULE_REF 1, RULE_REF 2, ALT, END ]             // root_2 量词辅助 (*)
```

三条规则分别由：`parse_rule` 触发的一次 `parse_alternates`（R0）、分组分支的递归 `parse_alternates`（R1）、`handle_repetitions` 的 `add_rule`（R2）产生。

递归关系总结：

```
parse -> parse_rule -> parse_alternates -> parse_sequence
                            ^                     |
                            └────── '(...)' ──────┘   // 唯一的结构递归
```

- `parse_sequence` 内部不再直接调自己，多个分支由 `parse_alternates` 多次调用它完成；
- 量词辅助规则不经过 `parse_alternates`，由 `handle_repetitions` 直接构造向量 + `add_rule`；
- 所有规则最终都落到同一个 `rules` 表（下标即 id），运行期只看到这张扁平表，看不到解析期的调用层级。

### 3.3.1 rule 是什么：一张扁平的规则表

`llama_grammar_rule` 不是语法树节点，而是一条**扁平的指令序列**：

```cpp
typedef struct llama_grammar_element {
    enum llama_gretype type;
    uint32_t           value; // Unicode code point, rule ID, or token ID
} llama_grammar_element;

using llama_grammar_rule  = std::vector<llama_grammar_element>;   // llama-grammar.h:64
using llama_grammar_rules = std::vector<llama_grammar_rule>;      // llama-grammar.h:67
```

parser 里有两份核心存储（`llama-grammar.h:86-90`）：

- `std::map<std::string, uint32_t> symbol_ids`：规则名 -> 数字 id
- `llama_grammar_rules rules`：id -> 规则向量，**下标就是 rule id**（`add_rule` 按需 `resize`，`:437`）

`type` 是操作码，`value` 一个 `uint32_t` 复用三种含义：字符码点、`RULE_REF` 的目标 rule id、`TOKEN` 的 token id。`ALT` 分隔分支，`END` 收尾。它更像 regex/NFA 的字节码，运行期由栈式自动机解释执行（栈里存的是指向这些元素的指针，见 4.1 节）。

**具体例子**

```gbnf
root ::= "a" ("b" | "c")
```

解析后规则表：

```
rules[0] = [ CHAR 'a', RULE_REF 1, END ]          // root
rules[1] = [ CHAR 'b', ALT, CHAR 'c', END ]       // root_1，即分组体
```

分组体没有内联进 `rules[0]`，而是成为表里另一条**平级的规则**，外层只留一个 `RULE_REF 1` 指过去。各类写法在表中的编码：

| 写法 | 元素序列 |
|---|---|
| `[a-z]` | `CHAR 'a', RNG_UPPER 'z'` |
| `[abc]` | `CHAR 'a', CHAR_ALT 'b', CHAR_ALT 'c'` |
| `[^abc]` | `CHAR_NOT 'a', CHAR_ALT 'b', CHAR_ALT 'c'`（极性只由首元素携带，后续必须是 `CHAR_ALT`，求值器靠 `do..while (CHAR_ALT)` 把它们串成同一个字符类） |
| `.` | `CHAR_ANY 0` |
| `<[42]>` / `!<[42]>` | `TOKEN 42` / `TOKEN_NOT 42` |
| `rule_name` | `RULE_REF <id>` |
| `( ... )` | 合成新规则，外层只留 `RULE_REF <sub_id>` |

**rule_name 从哪来，合成规则怎么命名**

先明确术语：规则定义 `root ::= "a"` 中，`::=` 左边的 `root` 是 **LHS**（left-hand side），右边的 `"a"` 是 **RHS**。

`rule_name` 的唯一来源就是 `parse_rule` 开头的 LHS：

```cpp
const char * name_end = parse_name(src);        // :717，从规则定义行开头读名字
const std::string name(src, name_len);          // :721，如 "root"
pos = parse_alternates(pos, name, rule_id, false);
```

`parse()` 逐行调 `parse_rule`，每个 `name ::= ...` 行产出一个 `name`，之后作为 `rule_name` 参数沿 `parse_rule -> parse_alternates -> parse_sequence` 一路**原样下传**，递归过程中不会被替换（分组、嵌套分组、量词都用同一个顶层 LHS 字符串）。

合成规则的名字由 `generate_symbol_id`（`:431-435`）生成：

```cpp
uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
return next_id;
```

即 **`<LHS> + "_" + <当前 symbol_ids.size()> `**。后缀不是"第几个分组"的局部计数，而是**全局下一个可用符号 id**，同时就是新规则的 id。

用前面的例子走一遍：

```
root ::= "a" ("b" | "c")
```

1. `parse_rule` 先 `get_symbol_id("root")`：map 为空，`root -> 0`，size 变 1；
2. 遇到 `(`，`n_rules_before = symbol_ids.size() = 1`；
3. `generate_symbol_id("root")`：`next_id = 1`，注册 `"root_1" -> 1`；
4. 外层输出 `RULE_REF 1`。

所以例子里的分组规则叫 `root_1`。如果前面还有别的规则，数字会更大：

```gbnf
a ::= "x"
b ::= "y"
root ::= "a" ("b" | "c")
```

解析顺序 `a`(0)、`b`(1)、`root`(2)，size 到 3，分组就成了 `root_3`。量词生成的递归规则（`handle_repetitions` 里 `generate_symbol_id(rule_name)`，`:523`）同理，形如 `root_4`、`root_5`，按调用先后递增。

**嵌套分组不会出现 `root_2_1`**

`sub_rule_id` 只作为参数传递，**从不参与命名**；`generate_symbol_id` 也只拼接一次。所以组里再套组，内层仍是 `root_<全局 id>`：

```gbnf
root ::= ("a" ("b" | "c"))
```

| 步骤 | 动作 | 新名字 |
|---|---|---|
| `parse_rule` | 注册 `root` -> 0 | `root` (=0) |
| 外层 `(` | `generate_symbol_id("root")`，size=1 | `root_1` (=1) |
| 内层 `(` | `generate_symbol_id("root")`，size=2 | `root_2` (=2) |

```
rules[0] = [ RULE_REF 1, END ]                 // root
rules[1] = [ CHAR 'a', RULE_REF 2, END ]        // root_1
rules[2] = [ CHAR 'b', ALT, CHAR 'c', END ]     // root_2
```

内层是 `root_2`，不是 `root_1_1` 也不是 `root_2_1`。后缀只保证唯一，不表达嵌套深度或父子关系（所以名字适合调试定位，不适合当结构信息用）。

**名字的实际用途**：`rules` 表、`RULE_REF`、运行期只认 id，名字只存在于 `symbol_ids` 里，用于（1）占唯一 key、让 id 单调递增；（2）`parse()` 校验未定义引用时反查名字报错（`:760-763`）；（3）`print()` 调试输出时把 map 反过来按 id 显示名字。由于用户手写规则名和前向引用也占用 id，后缀数值不必然等于"第几个合成分组"。命名也不保证与用户手写名字绝对不撞（理论上用户写一条恰叫 `root_1` 的规则且解析顺序凑上时，`operator[]` 会覆盖同名 key），属于边角情况。

**内层 / 外层不是嵌套内存**

- `parse_sequence(src, rule_name, rule, is_nested)` 的 `rule` 是**引用**，指向调用者正在构造的向量，即"外层"；
- 遇到 `(` 时，`parse_alternates`（`:444`）在函数内部新建局部变量 `llama_grammar_rule rule;`（`:449`），这是"内层"。组体解析进它，`add_rule(sub_rule_id, rule)` 存表后返回，局部向量随即销毁（内容已拷贝）；
- 两者唯一的联系是 `sub_rule_id` 这个整数。解析完成后所有规则在表里完全平级，谁引用谁由 `RULE_REF.value` 表达。

递归调用链：

```
parse_sequence(外层向量)
  -> parse_alternates(新建局部向量 = 组体)
       -> parse_sequence(组体)
            -> parse_alternates(又一个新向量)   // 组里再套组
```

顶层 `parse_rule` 也是把 rule_id 交给 `parse_alternates`，由它创建局部向量，所以所有 rule 的生命周期一致：新建局部 vector -> `add_rule`。

分组分支里 `n_prev_rules = symbol_ids.size() - n_rules_before` 的差值是"组内新增了多少符号"的**上界估计**（含合成规则、嵌套分组、量词生成规则，以及前向引用提前登记的条目），只供 `handle_repetitions` 的 `MAX_REPETITION_THRESHOLD` 检查使用：重复分组时复制的是 `RULE_REF`，真实规则表增长与被引用规则数成正比。

**为什么设计成扁平表 + 引用**

1. **运行期需要随机跳转**：`advance_stack` 遇到 `RULE_REF` 就把目标规则首元素压栈（`:946-973`），`END`/`ALT` 出栈回溯；指针数组最直接。
2. **量词改写只需区间操作**：`handle_repetitions` 直接切片/复制/插入 `rule` 向量（`prev_rule(rule.begin()+last_sym_start, rule.end())`、`insert`），无需重建 AST。
3. **前向引用天然支持**：`get_symbol_id` 先发 id，规则体可以晚到；`RULE_REF` 只存整数，不存指针，定义顺序无关（左递归仍会被 `llama_grammar_init_impl` 拒绝）。
4. **值语义**：元素是 POD，向量拷贝即元素复制，没有所有权/递归释放问题。

### 3.4 解析器辅助函数细节


这三个小函数容易被一眼带过,但它们的边界行为决定了整条解析链的安全性。

#### parse_space（:129）

```cpp
static const char * parse_space(const char * src, bool newline_ok) {
    const char * pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
            (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') { pos++; }
        } else { pos++; }
    }
    return pos;
}
```

职责是跳过**所有无语义的间隔**:空格、制表符、`#` 行注释,以及(可选的)换行。GBNF 里空白和注释只是分隔符,不是语义内容,解析器在每读完一个 token 后都要调一次 `parse_space` 对齐到下一个有意义字符。

几个关键点:

- **`src` 不会被修改**。形参 `src` 是 `const char *`,函数里只复制了一份 `pos` 在移动;调用方需要用返回值回写,如 `pos = parse_space(pos + 1, is_nested)`。
- **返回值是"下一个有意义字符的位置"**,不一定是从空白开始跳过的终点。如果 `src` 一开始就指向非空白字符,返回值就等于 `src`,什么也不跳。
- **`newline_ok` 参数解决换行的二义性**。换行在某些位置是普通空白(规则体内),在另一些位置是规则结束符(规则名和 `::=` 之间)。调用方按当前上下文决定是否允许吃换行:如 `parse_rule` 的 `:718` 用 `parse_space(name_end, false)` 限制规则名后不允许换行,而 `:730` 的 `parse_space(pos + 3, true)` 允许 `::=` 后跟换行。
- **注释只消费到行尾,不含换行本身**。`#` 分支的内部 while 停在 `\r`/`\n`/`\0` 之前,换行交给外层 `while` 按 `newline_ok` 决定是否吃。这样设计让"注释+换行"的组合在 `newline_ok=false` 时也能正确停在换行处。

#### get_symbol_id（:423）

```cpp
uint32_t llama_grammar_parser::get_symbol_id(const char * src, size_t len) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    auto result = symbol_ids.emplace(std::string(src, len), next_id);
    return result.first->second;
}
```

`symbol_ids` 是 `std::map<std::string, uint32_t>`（`llama-grammar.h:88`），键是规则名,值是数字 ID。这个函数是**规则定义和规则引用的统一入口**:

- 首次遇到 `expr` -> `emplace` 插入成功,分配新 ID
- 再次遇到 `expr`（作为引用）-> `emplace` 不覆盖,返回旧 ID

关键在 `std::map::emplace` 的返回值 `pair<iterator, bool>`:
- `result.first` 指向刚插入(或已存在)的元素
- `result.second` 表示是否真的插入了,但这里**丢弃不用**

因为两种情况下 `result.first->second` 的行为一致:都返回该规则名当前的 ID。一行代码同时处理"新建"和"查询",是 `emplace` 语义的典型用法。

#### parse_rule 里 `::=` 的越界安全性（:723）

```cpp
if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
    throw std::runtime_error(std::string("expecting ::= at ") + pos);
}
```

看起来直接访问 `pos[0..2]`,没有显式 length 检查,但实际上是安全的,靠两个保证:

1. **C 字符串契约**:整个 `src` 是 null-terminated,字符串末尾必然有 `\0`。`pos[0]` 至少能读到 `\0`,不会越界。
2. **`&&` 短路求值**:
   - `pos[0]` 必读,最多读到 `\0`,对 `':'` 比较为 false 时后续不再访问
   - `pos[1]` 只有当 `pos[0] == ':'` 才读,此时 `pos` 指向一个真实的 `:`（不是 `\0`）,既然字符串有终结符,`pos[1]` 一定可读
   - `pos[2]` 同理,只有前两个都是 `:` 才读

所以当 `pos` 指向 `\0`（输入在规则名后直接终结）时,`pos[0] == ':'` 为 false,短路退出,不会访问 `pos[1]`/`pos[2]`,直接走到 throw 分支报错。

这个模式依赖调用方保证传入的是合法 C 字符串。`parse` 的 `src` 参数就是 `const char *`,契约由调用方负责。

### 3.5 handle_repetitions 深度拆解

`handle_repetitions` 是 `parse_sequence` 内的 lambda（`:472`）,职责是**在解析期把重复操作符改写成等价的不带重复的规则集**。运行时只认识 `CHAR`/`RULE_REF`/`ALT`/`END` 这几种基本元素,没有"重复"概念,所有 `*`/`+`/`?`/`{m,n}` 都要在这里展开。

#### 改写策略

核心思想:把 `S{m,n}` 拆成"必须出现的 m 份 + 可选的 n-m 份",用递归表达"可选的重复":

```
S{m,n}  ->  S S S...(m次)  S'(n-m)
            S'(k) ::= S S'(k-1) |     <- 递归,可选
            ...
            S'(1)   ::= S |            <- 最内层,无递归

S{m,}   ->  S S S...(m次)  S'
            S'      ::= S S' |         <- 自递归,无限重复

S*      ->  S{0,}  ->  S'  ::= S S' |

S+      ->  S{1,}  ->  S S'
                    S'  ::= S S' |

S?      ->  S{0,1} ->  S'  ::= S |
```

为什么用右递归?因为 grammar 运行时支持规则自引用,递归可以表达"重复任意次"而不需要 backtracking 或计数器。

#### 代码分段拆解

**1. 边界检查（:474-476）**

```cpp
if (last_sym_start == rule.size()) {
    throw std::runtime_error(...);
}
```

`last_sym_start == rule.size()` 表示前面没有可供重复的元素（比如一上来就写 `*`）,直接报错。

**2. 备份被重复的元素（:495）**

```cpp
llama_grammar_rule prev_rule(rule.begin() + last_sym_start, rule.end());
```

`last_sym_start` 是"上一个符号"在 `rule` 里的起点。把这段元素复制出来,因为接下来要就地改写 `rule`。

**3. 复杂度保护（:496-506）**

```cpp
uint64_t total_rules = ...;
if (n_prev_rules * total_rules >= MAX_REPETITION_THRESHOLD) {
    throw std::runtime_error(...);
}
```

防止 `(a{50,50}){50,50}` 这种嵌套重复指数爆炸。`n_prev_rules` 是前面累计的展开份数（支持嵌套重复,如 `(a|b){2,3}*`）,乘上本次的展开数,超过阈值就拒。

**4. 写入强制部分（:508-515）**

```cpp
if (min_times == 0) {
    rule.resize(last_sym_start);      // 删掉已有的 1 份
} else {
    for (uint64_t i = 1; i < min_times; i++) {
        rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
    }
}
```

注意循环从 `i=1` 开始:进入 `handle_repetitions` 之前,`rule` 里已经写入了 1 份 `prev_rule`,所以只需再插 `min_times - 1` 份,合计 m 份。

`min_times == 0`（`*`/`?`）反而要 `resize` 删掉那已有的 1 份,因为这两种操作符允许完全不出现。

**5. 生成可选的递归链（:517-534）**

```cpp
uint32_t last_rec_rule_id = 0;
auto n_opt = no_max ? 1 : max_times - min_times;

llama_grammar_rule rec_rule(prev_rule);
for (uint64_t i = 0; i < n_opt; i++) {
    rec_rule.resize(prev_rule.size());
    uint32_t rec_rule_id = generate_symbol_id(rule_name);
    if (i > 0 || no_max) {
        rec_rule.push_back({LLAMA_GRETYPE_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
    }
    rec_rule.push_back({LLAMA_GRETYPE_ALT, 0});
    rec_rule.push_back({LLAMA_GRETYPE_END, 0});
    add_rule(rec_rule_id, rec_rule);
    last_rec_rule_id = rec_rule_id;
}
if (n_opt > 0) {
    rule.push_back({LLAMA_GRETYPE_RULE_REF, last_rec_rule_id});
}
```

分两种情况:

**无上限（`no_max=true`,`*`/`+`）**:循环只跑一次,生成 1 个自递归规则:
```
S' ::= S S' |       <- 引用自己,无限重复
```
经典的 Kleene 闭包展开。`i > 0 || no_max` 里的 `no_max` 分支让这次循环 push 一条指向自己的 `RULE_REF`。

**有上限（`{m,n}`、`?`）**:循环跑 `n_opt = max_times - min_times` 次,每次引用**上一个**（更内层的）规则:
```
S'_1 ::= S S'_2 |
S'_2 ::= S S'_3 |
...
S'_k ::= S |          <- 最内层,i=0 且非 no_max,不 push RULE_REF
```
最内层（`i=0 && !no_max`）不引用任何规则,直接走 `ALT` 空分支结束。外层每层都是"再出现一次 + 进入下一层,或停在这里"。

最后 `rule.push_back({RULE_REF, last_rec_rule_id})` 把这条链的入口接回主规则。

**6. 更新累计计数（:535-536）**

```cpp
n_prev_rules *= total_rules;
```

为嵌套重复做准备。如果后面又来一个 `*` 或 `{m,n}`,这个值表示"当前符号实际展开了多少份",用于下一次的复杂度检查。

#### 一个具体例子

输入 `digit+`,其中 `digit ::= [0-9]`。调用 `handle_repetitions(1, UINT64_MAX)`:

1. `min_times=1`:保留已有的 1 份 `[0-9]`,循环不插入
2. `no_max=true,n_opt=1`:生成新规则 `digit_1 ::= [0-9] digit_1 |`
3. 主规则变成 `digit ::= [0-9] digit_1`

展开后语义等价于"至少一个数字,之后可以无限重复",正是 `+` 的含义。与第 4.2 节里手算用的 `number_rec1`/`number_rec2` 结构完全一致。

#### 三个易混淆的细节

**细节 1：`S{0,...}` 时外层 rule 里还剩什么**

`min_times == 0` 时走 `rule.resize(last_sym_start)`（`:509`），把外层 rule 中已经写好的 `S` 整段删掉，接着生成辅助规则并只在末尾 push 一个 `RULE_REF`。所以外层序列里**没有 `S` 本体，只有一个引用**。

但"一开始就命中辅助规则"要说得更准确：运行期 `advance_stack` 遇到 `RULE_REF` 会把辅助规则的各分支压栈展开（`:946-973`），栈顶最先求值的**仍然是 `S` 本体**，只是存放位置从外层搬进了辅助规则：

```
外层:      ... RULE_REF S'
rules[S']: S  RULE_REF S'  ALT  END
              ^ 展开后第一个被匹配的元素还是 S
```

"零次"由 `ALT` 后的**空分支**提供：展开 `S'` 时，`advance_stack` 给 `S S'` 和"空"各生成一条路径，空路径直接回到调用者继续。

| 量词 | 外层 rule 形态 | 辅助规则 |
|---|---|---|
| `S*` | `RULE_REF S'` | `S' ::= S S' \| ` |
| `S+` | `S RULE_REF S'`（保留一份必选） | `S' ::= S S' \| ` |
| `S?` | `RULE_REF S'` | `S' ::= S \| ` |
| `S{m,n}`（m>=1） | `S ... S`（m 份）+ `RULE_REF S'(n-m)` | 有界链 `S'(k) ::= S S'(k-1) \| ` |
| `S{0}` | 空（整段删除） | 无（`n_opt = 0`，不生成也不引用） |

**细节 2：`rec_rule.resize(prev_rule.size())`（`:522`）为什么存在**

`rec_rule` 是**循环外复用的缓冲区**，初始内容就是 `prev_rule`（`S`）。每轮迭代在它后面 append `RULE_REF`/`ALT`/`END`，下一轮开始前必须把上一轮的尾巴截掉、恢复成纯 `S`，否则规则体会变成 `S REF ALT END REF ALT END ...`。

- `add_rule` 是**拷贝语义**（`rules[rule_id] = rule`，`:441`），所以之后的截断不会反过来影响已存入表的辅助规则；
- 第 0 轮时 `rec_rule.size() == prev_rule.size()`，`resize` 是 no-op；无上限情形 `n_opt = 1`，循环只跑一轮，也从不实际截断；真正起作用的是有界情形的第 1 轮及以后；
- 纯性能考虑：复用缓冲区省掉每轮重新构造 `llama_grammar_rule(prev_rule)` 的分配与复制。和开头 `rule.resize(last_sym_start)` 是同一手法——"回滚到某个初始长度"，只是回滚对象不同（辅助规则模板 vs 外层规则）。

**细节 3：`if (i > 0 || no_max)` 在判断什么**

辅助规则的模板固定为 `S [RULE_REF] ALT END`：条件为真才插入中间的引用，为假就是 `S | `（只能匹配一次 `S` 或走空分支）。两种情形分别对应：

- **无上限（`no_max`，即 `*`/`+`/`{m,}`）**：`n_opt = 1`，循环只跑 `i = 0`，靠 `no_max` 让条件为真。引用目标是 **`rec_rule_id`（自己）**，得到自递归 `S' ::= S S' | `。必须在第一轮就加，因为不存在 `i > 0` 的第二次迭代。

- **有上限（`{m,n}`）**：`n_opt = n - m`，生成 `n-m` 条辅助规则组成有界链：

| i | 条件 | 引用目标 | 生成的规则 | 含义 |
|---|---|---|---|---|
| 0 | 假 | - | `S'(1) ::= S \| ` | 最多再重复 0 次 |
| 1 | 真 | `last_rec_rule_id` = `S'(1)` | `S'(2) ::= S S'(1) \| ` | 最多再重复 1 次 |
| 2 | 真 | `S'(2)` | `S'(3) ::= S S'(2) \| ` | 最多再重复 2 次 |

第 0 条**必须**没有引用：它是链的最内层，代表"可选部分到此为止"。从第 1 条开始引用**上一个**辅助规则，每多一层就多一次"再来一个 `S`"的机会；外层最终引用最后一条 `S'(n-m)`，可选次数上限正好是 `n-m`。以 `S{2,4}` 为例：`n_opt = 2`，外层 `S S S'(2)`，配合 `S'(1) ::= S |`、`S'(2) ::= S S'(1) |`，总匹配数覆盖 2、3、4 次。

为什么条件写成 `i > 0 || no_max` 而不是别的：

- 只写 `i > 0`：无上限时 `n_opt = 1`，永远不成立，生成不出递归；
- 只写 `no_max`：有上限时链上所有规则都会自递归，退化成无界；
- 两者的并集正好表达两种不同目的："无上限要自引用，有界时只有非首条才引用上一层"。

引用目标用三元表达式区分同理：`no_max ? rec_rule_id : last_rec_rule_id`——无上限引用自己，有界引用上一层。自引用依赖**按 id 前向引用**：`rec_rule_id` 先生成注册，`add_rule` 稍后才写入规则体，`parse()` 末尾的统一校验兜底。

**命名补充：为什么叫 `rec_` 而不是 `ref_`**：`rec` 是 **recursive** 的缩写，指"实现重复的右递归辅助规则"。无上限时它字面意义上自递归（`RULE_REF` 指向自己）；有界时是"引用上一层辅助规则"的右递归链。叫 `ref_rule` 容易和元素类型 `LLAMA_GRETYPE_RULE_REF` 混淆，而且这些是**生成出来的新规则定义**，不是某个已有规则的别名或单纯引用；`last_rec_rule_id` 即"递归链上最后生成的那条规则"。

### 3.6 为什么运行时不原生支持重复

自然的问题:为什么不让运行时直接认识 `*`/`+`/`{m,n}`,而要在解析期展开?

根本原因是**运行时的职责和约束不同**。运行时不解析完整文本,它在 streaming 场景下回答一个问题:**给定当前 grammar 状态,哪些 token 可以作为下一个 token 生成?** 每步必须立刻 yes/no,不能等后续字符再回头判断。这带来几个硬约束:

**1. 不能回溯**。LLM 的 token 一旦采样生成就被输出,无法"撤回上一个 token"。带量词的 PEG 解析器常需要回溯（如 `a*a` 匹配 `aaa` 时先贪婪吃三个 a,再回退留一个 a）,这和 streaming 场景根本冲突。

**2. token 边界不对齐字符**。LLM 的一个 token 可能是 `"ing"`、`" a"`、`"\n\n"` 这种多字符块。如果运行时要原生支持 `a{3,5}` 这种量词,同一个 token 可能对应多种计数路径,得做 NFA 式的状态分裂再合并,实现极其复杂且性能差。展开成 BNF 后,每个字符就是确定的一步推进,token 的多字节试探只需要走"栈推进+advance_stack 展开"这条单一机制（见第 5 节）。

**3. 状态空间**。纯 BNF 规则的状态可以用"规则栈 + 栈中每个规则的位置"完全表达,这是有限状态。一旦引入计数,状态变成无限集（或需要单独的计数器存储）,实现复杂度大幅上升。

展开成 BNF 之后:
- 状态仍然有限,由"当前在哪条规则的第几个元素"决定
- 没有计数,递归天然表达"重复任意次",通过规则栈的入栈/出栈实现,栈深就是匹配次数
- 不需要回溯,每个 `ALT` 节点在运行时被同时探索（多栈并行）,是确定性的前向推进
- token 对齐友好,每一步只问"下一个字符在当前允许集里吗"

这是典型的**用编译期复杂度换运行时简单性**:解析期把 EBNF 翻译成 BNF,运行时只需要处理有限的几种元素。

### 3.7 展开的内存代价与上限保护

展开确实可能占内存,主要来自两种模式:

**1. 大数值的 `{m,n}`**。比如 `[0-9]{8,10}` 每次重复产生一个新规则,共约 10 个规则,可控。真正恐怖的是**嵌套有界重复**:`(a{50,50}){50,50}`,外层每多一份,内层的 50 份规则都要整体复制一遍,50 x 50 = 2500 份。

**2. `*`/`+` 本身不爆**。这两种只生成 1 个自递归规则,不展开成大量副本。真正占内存的是**有界重复 `{m,n}`**,因为它要生成 `n-m` 个嵌套的独立规则。

代码里有两道防线:

**防线 1:单次重复数量阈值（:504）**

```cpp
if (n_prev_rules * total_rules >= MAX_REPETITION_THRESHOLD) {
    throw ...;
}
```

`MAX_REPETITION_THRESHOLD` 定义在 `:13`,值为 2000。这是 `#define` 不是运行时配置,说明作者认为这个值不需要频繁调。2000 能覆盖常见结构化输出场景（如 64 位 hex string 的 `{1,64}`）,又不至于单条规则吃光内存。

**防线 2:入口处的硬限制（:705）**

```cpp
if (min_times > MAX_REPETITION_THRESHOLD || (has_max && max_times > MAX_REPETITION_THRESHOLD)) {
    throw ...;
}
```

单个 `{m,n}` 的 `m` 或 `n` 不能超过 2000,在 `parse_sequence` 入口就拦掉。

**内存估算**:按 2000 条规则上限,每条规则平均 10 个元素,每元素 8 字节（`{uint32_t type, uint32_t value}`）,约 160KB;加上 `symbol_ids` 的 map 开销,**单条用户规则在最坏情况下几百 KB 量级**,远不及 LLM 推理时的 KV cache。真正的隐患是用户同时定义很多条带 `{m,n}` 的规则,叠起来可能上 GB,但正常 grammar（JSON schema、function call 格式约束）不会这么写。

**运行时栈的额外开销**:展开后的递归规则（如 `a*` 对应的 `a_1 ::= a a_1 |`）在运行时每匹配一个字符就入栈一次,栈深等于匹配次数。理论上无限深,但被 LLM 的 `n_ctx` 自然限制 - 不可能生成超过 context window 长度的输出。常见模式的具体优化在 `llama_grammar_init` 和状态推进逻辑里,属于运行时实现细节,不在本节范围内。

## 4. 核心新增：语法栈演进手算

这一节是关键。理解了栈怎么演进，就理解了"约束采样"的全部魔法。我们会用一个极小文法，从初始栈开始，一步步手推整个生命周期：初始化 -> 接受 `"3"` -> 栈分裂 -> 接受 `"."` -> 栈收敛 -> 接受 `"1"` -> 栈再次分裂 -> 到达终止态。

### 4.0 总览：初始化与运行期调用链

在逐轮手推之前，先固定宏观调用关系。`advance_stack`（`llama-grammar.cpp:910`）是 `static` 内部函数，头文件里搜不到，负责把"栈顶是规则引用/分支"的栈展开成"栈顶是终结符"的若干条栈；初始化、候选过滤、接受 token 三个时刻都会调它。

#### 4.0.1 初始化链

```text
common_sampler_init                      common/sampling.cpp:187
 └─ llama_sampler_init_grammar(_lazy...)  llama-sampler.cpp:2591/2598/2609
     └─ llama_sampler_init_grammar_impl   :2532
         └─ llama_grammar_init_impl(str)  llama-grammar.cpp:1252
             ├─ parser.parse(grammar_str) :1265   # 填 rules + symbol_ids
             ├─ 检查 grammar_root 符号    :1271
             ├─ parser.c_rules()          :1276   # 规则元素指针数组
             ├─ 复制 vec_rules + 左递归检测 :1283-1304
             └─ root 的每个 | 分支:
                  首元素入栈 -> advance_stack :1306-1326
```

`llama_grammar_init_impl` 有两个重载：

| 重载 | 参数 | 返回/副作用 |
|---|---|---|
| `:1183` `(vocab, rules[], n_rules, start_rule_index)` | `rules[i]` 是以 `END` 结尾的元素数组；`start_rule_index` 是起始规则（root）的 id | 返回 `llama_grammar*`（调用者持有）；左递归时返回 `nullptr` |
| `:1252` `(vocab, grammar_str, grammar_root, lazy, trigger_patterns, num, trigger_tokens, num)` | `grammar_str` GBNF 文本；`grammar_root` 起始符号名；`lazy` 延迟约束；`trigger_*` 触发条件 | 同上；解析失败/缺 root/左递归返回 `nullptr` |

两个重载**没有互相调用**，`:1283-1326` 的建栈逻辑复制了两份；实际采样器走字符串重载，`:1183` 主要给测试/直接构造用。

初始化各函数的参数含义：

| 函数 | 参数 | 作用 / 返回 |
|---|---|---|
| `common_sampler_init` :187 | `model`、`params` | 构造采样器链；`params.grammar` 非空时创建 grammar sampler |
| `llama_sampler_init_grammar` :2591 | `vocab`、`grammar_str`、`grammar_root="root"` | 返回 sampler；解析失败后由调用方报错 |
| `llama_sampler_init_grammar_impl` :2532 | 同上 + `lazy`、`trigger_patterns/num`、`trigger_tokens/num` | 存 `grammar_str/root` 到 sampler ctx，内部调 `init_impl` |
| `parser.parse` :744 | 整段 GBNF 文本 | `bool`；失败清空 `rules` |
| `parser.c_rules()` | 无 | 返回指向 `parser.rules` 元素的指针数组，供 init 复制 |
| `llama_grammar_detect_left_recursion` :1012 | 规则表 + `visited/in_progress/may_be_empty` 三个标记数组 | `bool`；发现左递归即拒绝该文法 |
| `llama_grammar_advance_stack` :910 | `rules` 规则表、`stack` 一条栈、`new_stacks` **输出参数** | 无返回值；可能向 `new_stacks` 追加多条栈（去重） |

三个不变量：

1. **栈顶是 `back()`**，指针指向 `grammar.rules[rule_id][i]`；
2. 因为栈里存指针，`init_impl` 末尾必须 `std::move(vec_rules)` 而不是拷贝（`:1235-1237` 有注释）；`llama_grammar_clone_impl`（`:1366`）也要把栈指针重定向到新 rules；
3. `lazy` 只把 `awaiting_trigger` 置真（`:1350`），初始栈照常构建。

#### 4.0.2 运行期链

```text
common_sampler_sample                          common/sampling.cpp:540
 ├─ llama_sampler_apply(rbudget, &cur_p)        # reasoning budget
 ├─ grammar_first && 应启用:
 │    llama_sampler_apply(grmr, &cur_p)         # 先过滤
 │      -> llama_sampler_grammar_apply :2448
 │         -> llama_grammar_apply_impl :1396
 │            -> reject_candidates :993
 │               -> reject_candidates_for_stack :1110
 │                  -> 栈推进后 advance_stack :1171
 ├─ llama_sampler_apply(chain, &cur_p)          # 正常采样
 ├─ 否则：先采样，再用单 token 对 grmr apply 校验；不合法则重采样
 └─ common_sampler_accept :444
      -> llama_sampler_accept(chain/token) :368
         -> grammar accept :2441
            -> llama_grammar_accept_impl :1439
               ├─ lazy 触发逻辑 :1444-1484
               ├─ EOG 检查 :1486-1493
               └─ llama_grammar_accept_token :1513
                    ├─ 栈顶 TOKEN/TOKEN_NOT: match_token -> advance_stack :1534
                    └─ 其它: 逐码点 accept_chr :1073 -> advance_stack :1095
```

运行期各函数的参数含义：

| 函数 | 参数 | 作用 / 返回 |
|---|---|---|
| `llama_sampler_apply` :378 | `smpl`、`cur_p`（`llama_token_data_array*` 候选 token 数组） | 原地修改 `cur_p->data[i].logit`；无返回 |
| `llama_grammar_apply_impl` :1396 | `grammar`（提供 rules/stacks/partial_utf8）、`cur_p` | 把不合法候选的 logit 置 `-INFINITY`；不移除元素 |
| `llama_grammar_reject_candidates` :993 | `rules`、`stacks`、`candidates` | 返回 rejects；各栈的 rejects **链式相交**：只有被所有栈都拒绝的候选最终被屏蔽，即"至少一条栈能接受" |
| `reject_candidates_for_stack` :1110 | `rules`、`stack`（一条栈）、`candidates`（当前位置） | 返回该栈下无法继续的候选；内部对每候选推进 `code_points`，换下一批栈后递归 |
| `llama_sampler_accept` :368 | `smpl`、`token` | 通知采样器；无返回 |
| `llama_grammar_accept_impl` :1439 | `grammar&`、`token` | 原地更新 `grammar.stacks`、触发状态；空栈时抛异常 |
| `llama_grammar_accept_token` :1513 | `grammar&`、`token`、`piece`（`token_to_piece` 文本） | 更新 stacks 与 `partial_utf8`；结果为空抛异常 |
| `llama_grammar_accept_chr` :1073 | `grammar`、`stack`、`chr`（一个码点）、`new_stacks`（输出） | 匹配则把新栈追加到 `new_stacks` |

`llama_grammar_candidate` 的四个字段（`llama-grammar.h:57`）解释了候选过滤的参数：

- `index`：该候选项在 `cur_p->data` 中的下标，最终按它屏蔽 logit；
- `code_points`：指向解码后剩余码点的指针，`*code_points == 0` 表示已走完整个 token；
- `partial_utf8`：上一个 token 留下的不完整 UTF-8 序列状态；
- `id`：token id，栈顶是 `TOKEN`/`TOKEN_NOT` 时直接比它。

`accept_chr` 的 `new_stacks` 和 `advance_stack` 的 `new_stacks` 一样是**输出参数**：函数本身不返回栈，而是把"存活/展开后的栈"追加进去，调用方负责合并、去重、替换旧 `grammar.stacks`。

### 4.1 栈是什么：数据结构层面

`llama_grammar`（`llama-grammar.h:126`，`stacks` 成员在 `:134`）持有 `stacks`（`vector<vector<const llama_grammar_element *>>`）。每个 **stack** 是一个指针列表，记录"当前正在匹配的规则位置"。多个 stack 表示"语法当前可能处于多个状态"（CFG 允许歧义，所有可能的状态都要保留）。

为什么用指针？因为规则存在 `rules` 这个大 `vector<vector<llama_grammar_element>>` 里，栈元素是指向 `rules[rule_id][i]` 的 `const llama_grammar_element *`，省得拷贝。

关键理解：**指针指向的是 `rules` 数组中的某个元素**，不是栈自己分配的内存。`rules` 在 `init_impl`（`:1190`-`:1197`）里拷贝一份存进 `llama_grammar`，之后地址固定，栈指针在整条生命期内都有效。

### 4.2 极小文法与规则元素布局

为了手算，用一个极小文法：

```gbnf
root   ::= number
number ::= digit+ "." digit+
digit  ::= [0-9]
```

合法输出如 `3.14`、`00.99`；非法如 `3.`、`.5`、`3.14.15`。

`parse` 后，`+` 被 `handle_repetitions`（`:472`）改写成右递归。根据 `:488`-`:493` 的注释，`S+` 变成 `S S'`，`S' ::= S S' | <空>`。所以 number 规则展开后大致是：

```
number ::= digit number_rec1 "." digit number_rec2
number_rec1 ::= digit number_rec1 |        # 第1分支：再吃一个 digit
                <空>                        # 第2分支：停止吃数字
number_rec2 ::= digit number_rec2 |        # 同上
                <空>
```

实际的 `rules` 数组，每个元素是 `{type, value}` 对，用 `END` 标记分支结束、`ALT` 分隔分支。精确布局（指针 pN 指向 `rules[id][N]`）：

```
rules[0] (root):
  [0] {RULE_REF, 1}     p0 -> 引用 number 规则
  [1] {END,     0}      p1 -> 规则结束

rules[1] (number):
  [0] {RULE_REF, 2}     q0 -> 引用 digit（第一个 digit+的起始）
  [1] {RULE_REF, 3}     q1 -> 引用 number_rec1
  [2] {CHAR,    '.'}    q2 -> 字面量 '.'
  [3] {RULE_REF, 2}     q3 -> 引用 digit（小数点后的 digit+起始）
  [4] {RULE_REF, 4}     q4 -> 引用 number_rec2
  [5] {END,      0}     q5

rules[2] (digit):
  [0] {CHAR, '0'}       r0 -> 字符类 [0-9]，起始位置
  [1] {CHAR_RNG_UPPER, '9'}  r1 -> 范围上界（注意：这不是独立元素，
  [2] {END, 0}          r2        而是r0的"延续"，match_char会同时读r0+r1）

rules[3] (number_rec1):
  [0] {RULE_REF, 2}     s0 -> 第1分支：digit
  [1] {RULE_REF, 3}     s1 ->          number_rec1（自引用，右递归）
  [2] {ALT, 0}          s2 -> 第1分支结束，后面还有第2分支
  [3] {END, 0}          s3 -> 第2分支：<空>（直接END）

rules[4] (number_rec2):
  [0] {RULE_REF, 2}     t0 -> 第1分支：digit number_rec2
  [1] {RULE_REF, 4}     t1
  [2] {ALT, 0}          t2
  [3] {END, 0}          t3 -> 第2分支：<空>
```

**重要细节**：`CHAR_RNG_UPPER`（r1）不是独立栈元素，而是 r0 的"附属"。`match_char`（`:815`）遇到 r0 时会检查 r0[1] 是否是 `CHAR_RNG_UPPER`，是就读 `r0.value <= chr <= r1.value` 做范围匹配，然后 `pos` 跳到 r2（`END`）。所以 r0 和 r1 在栈逻辑上是一个整体。

### 4.3 初始栈：advance_stack 逐轮展开

`llama_grammar_init_impl`（`:1183`，数组重载；字符串重载 `:1252` 建栈逻辑相同，采样器实际走字符串版）建初始栈。过程（`:1213`-`:1233`）：
1. 取起始规则 `root` 的第一个分支（p0）
2. 把 p0 压进空栈：`stack = [p0]`
3. 调 `llama_grammar_advance_stack`（`:910`）展开

advance_stack 是一个 **todo 队列 + seen 去重**的循环（`:914`-`:990`）。逐轮追踪：

**第 1 轮**：todo 里有 `[p0]`。弹出，`p0->type == RULE_REF`。
- 按 `:946`-`:973` 逻辑：rule_id = 0（root）引用的是 rules[1]（number），subpos 指向 q0
- 构造新栈：去掉 p0，看 p0 后面有没有东西（p1 是 END，`is_end_of_sequence(p1)` 为 true，所以不加 `pos+1`）
- q0 非空，把 q0 压入新栈：`[q0]`
- 把 `[q0]` 压回 todo
- q0 后面扫到 q5（END），不是 ALT，退出 do-while
- **todo 现在 = { [q0] }**

**第 2 轮**：弹出 `[q0]`。`q0->type == RULE_REF`（引用 digit）。
- 去掉 q0，看 q0 后面是 q1（RULE_REF number_rec1，非 END），把 q1 压入：栈 = `[q1]`
- subpos 指向 r0（digit 规则第一个元素），非空，把 r0 压入：栈 = `[q1, r0]`
- 把 `[q1, r0]` 压回 todo
- r0 后面是 r1（CHAR_RNG_UPPER）然后 r2（END），不是 ALT，退出
- **todo 现在 = { [q1, r0] }**

**第 3 轮**：弹出 `[q1, r0]`。栈顶 r0 的 type 是 `CHAR`。
- 按 `:974`-`:983`：这是终结符，直接把这条栈加入 `new_stacks`
- **todo 空，循环结束**

最终 `new_stacks` 只有一条栈：`[q1, r0]`。用名字标注：

```
初始栈1: [q1, r0]
              ^^^^  ← 栈顶（back()，CHAR [0-9]，等待吃一个数字）
         ^^^        ← q1 是 number_rec1 的 RULE_REF（吃完数字后展开）
```

栈的方向：**右边是栈顶**（`vector::back()` 取栈顶）。栈从右往左读：先匹配 r0（digit），匹配完后展开 q1（number_rec1 决定继续吃数字还是去吃 '.'）。

> 其实 q1 后面还有 q2/q3/q4 等元素，但它们不在栈里。为什么？因为 q1 是 RULE_REF，advance_stack 遇到它时会展开它指向的 rules[3] 的分支。q1 在栈里只是"标记还没走到 q2-q5"，等 q1 对应的 number_rec1 规则走到空分支后，栈里 q1 被弹出，q2 自然会被处理。

### 4.4 候选 token 集合怎么算

初始状态下只有一个栈，栈顶是 r0（`CHAR '0'-'9'`）。`apply_impl`（`:1396`）调 `reject_candidates`（`:993`）对每个栈跑 `reject_candidates_for_stack`（`:1110`）：

对每个候选 token：
1. `:1156`：取 token 的第一个 code point `*tok.code_points`
2. `match_char(r0, first_code_point)`：检查 `'0' <= chr <= '9'`
3. 不匹配 -> 加入 rejects（`:1158`），后续 logit 设为 `-INFINITY`
4. 匹配 -> 不加入 rejects，保留为候选

所以首字符只允许 `0`-`9`。token `"3"` 被允许，token `"."` 被屏蔽，token `"\n"` 被屏蔽。多字节 token 比如 `"3.1"`（如果词表里有这个单 token）会被**部分接受**（见 5.2-5.3）：r0 匹配 '3' 后栈推进到 `[q1]`，advance_stack 展开 q1 产生两条候选栈，一条期待 digit，一条期待 '.'。token 剩余的 '.' 能被后者接受，继续推进……最终如果某条路径能把 token 所有字节走完，这个 token 就保留。

### 4.5 接受 token `"3"`：accept_chr 逐指针追踪

采样器选中 token `"3"`（字符 `'3'`）。`llama_grammar_accept_token`（`:1513`）把它喂给栈，最终调 `llama_grammar_accept_chr`（`:1073`）。

初始栈是 `[r0, q1]`。逐行追踪 `accept_chr`（`:1073`-`:1097`）：

```cpp
// :1082
const llama_grammar_element * pos = stack.back();  // pos = r0（CHAR '0'-'9'）

// :1089
auto match = llama_grammar_match_char(pos, chr='3');
```

`match_char`（`:815`）内部：
- `:819`：`is_positive_char = true`（CHAR 是正向）
- `:824`：检查 `pos[1].type`，r1 是 `CHAR_RNG_UPPER`，所以走范围分支
- `:826`：`pos->value('0') <= '3' && '3' <= pos[1].value('9')` -> true，`found = true`
- `pos += 2`，现在 pos 指向 r2（END）
- `:839`：返回 `{true, r2}`（匹配成功，match.second 指向 r2 = END）

回到 `accept_chr`：
```cpp
// :1090
if (match.first) {  // true
    // :1091 构造新栈：去掉栈顶 r0
    llama_grammar_stack new_stack(stack.begin(), stack.end() - 1);
    // new_stack = [q1]

    // :1092 检查 match.second 是否是序列结束
    if (!llama_grammar_is_end_of_sequence(match.second)) {
        // match.second = r2, type=END, is_end_of_sequence 返回 true
        // 所以这个分支不走，不加东西回去
    }
    // new_stack 仍然是 [q1]

    // :1095 调 advance_stack 展开
    llama_grammar_advance_stack(grammar.rules, new_stack, new_stacks);
}
```

现在 `advance_stack` 拿到 `[q1]` 来展开。q1 是 `RULE_REF` 指向 rules[3]（number_rec1）。逐轮：

**第 1 轮**：弹出 `[q1]`。q1 是 RULE_REF。
- rule_id = 3，subpos = s0（number_rec1 第 1 分支开头）
- 去掉 q1，看 q1 后面：q2 是 CHAR '.'，非 END，所以把 q2 压入。栈 = `[q2]`
- subpos = s0 非空，把 s0 压入。栈 = `[q2, s0]`
- 把 `[q2, s0]` 压回 todo
- s0 后面是 s1（非 END），不是 ALT 链的开始……扫到 s2 是 ALT，说明有第 2 分支
- subpos 跳到 s3（第 2 分支开始）
- 第 2 分支：s3 是 END（空分支）。构造新栈：`[q2]`（去掉 q1，加 q2，s3 是 END 所以不加）
- 把 `[q2]` 也压回 todo
- **todo = { [q2, s0], [q2] }**

**第 2 轮**：弹出 `[q2]`。q2 是 CHAR '.'（终结符）。
- 直接加入 new_stacks
- **todo = { [q2, s0] }**

**第 3 轮**：弹出 `[q2, s0]`。栈顶 s0 是 RULE_REF（引用 digit）。
- 去掉 s0，看 s0 后面：s1 是 RULE_REF number_rec1，非 END，压入。栈 = `[q2, s1]`
- subpos = r0（digit 规则开头），非空，压入。栈 = `[q2, s1, r0]`
- 把 `[q2, s1, r0]` 压回 todo
- **todo = { [q2, s1, r0] }**

**第 4 轮**：弹出 `[q2, s1, r0]`。栈顶 r0 是 CHAR。
- 加入 new_stacks
- todo 空，循环结束

`accept_chr` 最终产出的 `new_stacks` 有两条：

```
栈A: [q2, s1, r0]    <- 栈顶 r0，还能再吃一个 digit
栈B: [q2]            <- 栈顶 q2（CHAR '.'），准备吃小数点
```

栈从右（栈顶）往左读：
- **栈A**：先匹配 r0（digit），匹配完后展开 s1（number_rec1 递归，决定再吃 digit 还是转空分支），s1 走空分支后回到 q2（CHAR '.'）
- **栈B**：s1 已走空分支（number_rec1 不再吃 digit），直接匹配 q2（CHAR '.'）

这就是"多栈=语法可能处于多个状态"的含义：模型既可以继续吃数字（栈A），也可以转去吃小数点（栈B），两条路都合法。

### 4.6 候选集合的更新

现在 `apply` 时，两条栈各自跑 `reject_candidates_for_stack`：
- 栈A 栈顶 r0（CHAR '0'-'9'），允许 `0`-`9`
- 栈B 栈顶 q2（CHAR '.'），允许 `.`
- 外层 `reject_candidates`（`:993`）对每条栈取 reject 的**交集**（只有所有栈都拒绝才最终屏蔽）

所以候选首字符 = `{0-9, .}`（两条栈允许集合的并集）。

下一步既可能采样到 `"."`，也可能到另一个数字（如 `"1"`）。

### 4.7 接受 token `"."`：栈收敛

采样器选中 token `"."`。对每条栈跑 `accept_chr`：

**栈A** `[q2, s1, r0]`：栈顶 r0，输入 `'.'`。
- `match_char(r0, '.')`：`'0' <= '.' <= '9'`？'.' 的 ASCII 是 46，'0' 是 48。46 < 48，**不匹配**
- `:1090`：match.first 为 false，**栈A 死掉**，不产出新栈

**栈B** `[q2]`：栈顶 q2，输入 `'.'`。
- `match_char(q2, '.')`：q2 是 CHAR '.'，精确匹配。`pos[1]` 是 q3（RULE_REF），不是 CHAR_RNG_UPPER，走 `:834` 精确匹配分支，`'.' == '.'` -> true
- match.second 指向 q3（不是 END，RULE_REF 不是序列结束）
- 去掉栈顶 q2：`new_stack = []`
- match.second = q3，`is_end_of_sequence(q3)` 为 false，所以把 q3 压回：`new_stack = [q3]`
- 调 `advance_stack` 展开 `[q3]`

展开 q3（RULE_REF digit）：
- 去掉 q3，后面是 q4（RULE_REF number_rec2），非 END，压入
- subpos = r0，压入
- 结果：`[q4, r0]`

所以接受 `"."` 后只剩一条栈：

```
栈: [q4, r0]    <- 栈顶 r0（digit），准备吃小数点后的数字
```

栈A 死了，栈B 活下来并推进。这就是"选了 `.` 就等于在歧义处做了选择"——**约束采样通过杀栈来收窄未来候选**，而不是主动回溯。

### 4.8 接受 token `"1"`：栈再次分裂

栈顶 r0，输入 `'1'`。`accept_chr`（同 4.5 的流程）：
- `match_char(r0, '1')`：'0' <= '1' <= '9'，true
- 去掉 r0，match.second = r2（END），不加回
- `new_stack = [q4]`
- 调 `advance_stack` 展开 `[q4]`

q4 是 RULE_REF 指向 rules[4]（number_rec2），和 number_rec1 结构一样。展开后得到两条栈：

```
栈C: [..., t1, r0]   <- number_rec2 第1分支：还能再吃 digit
栈D: [...]            <- number_rec2 第2分支：<空>，走到 END，栈为空
```

栈C 栈顶是 r0（CHAR '0'-'9'），还能吃数字。
栈D 是空栈——表示语法可以在这里结束了。

### 4.9 接受结束符（EOG）

现在候选集合：
- 栈C 栈顶 r0，允许 `0-9`
- 栈D 为空

`apply_impl`（`:1396`）检查（`:1403`-`:1409`）：只要有任一栈为空，就允许 EOG（end-of-generation）token（如 `<eos>`）。所以模型此时可以停下——输出 `"3.1"` 是合法的 number。

也可以继续生成数字（栈C 还活着），比如再吃一个 `"4"` 就得到 `"3.14"`。每吃一个数字，栈C 再次分裂成"还能吃"和"可以停了"两条，这个循环直到模型选 EOG 或词表耗尽。

如果所有栈都非空却来了 EOG，apply 会把它屏蔽（`:1421`-`:1423`），强制继续生成。这就是语法强制输出的最后一道保险——栈没空就不让你停。

### 4.10 完整生命周期回顾

把整个手算过程连起来，用"栈拓扑"表示：

```
初始:  [q1, r0]                     ← 只有一条栈，期待 digit
       |
    accept "3"
       |
       v
分裂:  [q2, s1, r0]  [q2]          ← 两条栈：继续吃 digit / 去吃 '.'
       |
    accept "."
       |
       v
收敛:  [q4, r0]                     ← 只剩一条，期待小数点后 digit
       |
    accept "1"
       |
       v
分裂:  [..., t1, r0]  []            ← 两条栈：继续吃 digit / 可以结束
       |
    accept EOG 或继续 accept 数字
```

核心模式：**accept 时所有栈都试，匹配的活下来并展开，不匹配的死掉；advance_stack 展开时把 RULE_REF 替换成被引用规则的每个分支，所以会分裂；多条栈的候选集合取并集（reject 取交集）。**

### 4.11 关键：约束采样不回溯

注意：**采样是单线的**。每步选一个 token，就**永久落定**，不会"等下不对我退回去重选"。所以约束采样必须保守地保留**所有**可能继续的栈。任何一条栈死了就丢，但只要还有一条活着，输出就还能合法。

这就是为什么 `advance_stack` 要枚举所有分支并去重（`:925` 定义 `seen`，`:931`-`:934` 去重）：不能漏掉任何一条活路。也是为什么 `init_impl` 要检测左递归（见第 8 节）——左递归会让 `advance_stack` 无限分裂。

### 4.12 reject 的一个具体例子

回到 4.6 的状态：两条栈 A=`[q2, s1, r0]`、B=`[q2]`。假设词表里有以下候选 token：

| token | 栈A（期待 [0-9]） | 栈B（期待 '.'） | 最终 |
|---|---|---|---|
| `"1"` | match_char(r0,'1')=true -> 不 reject | match_char(q2,'1')=false -> reject | 全 reject? 否，栈A没reject -> **保留** |
| `"."` | match_char(r0,'.')=false -> reject | match_char(q2,'.')=true -> 不 reject | 栈B没reject -> **保留** |
| `"\n"` | reject | reject | 全 reject -> **屏蔽** |
| `"1."` （多字节） | r0匹配'1'，推进栈后展开... s1 | q2匹配'.'? 不，'1'!='.'，reject | 复杂，走 `:1173` 递归 |

对于 `"1."` 这种多字节 token：栈A 吃掉 '1' 后栈变成 `[q2, s1]`，advance_stack 展开后 s1 有两个分支，产生栈顶可能变成 r0（s1 第1分支再吃 digit）或 q2（s1 空分支去吃 '.'）。r0 期待 digit 但 token 剩余是 '.'，match_char 失败；q2 期待 '.'，match_char 成功，继续推进……最终如果某条路径能把 token 所有字节吃完，这个 token 就被保留。这就是 5.2-5.3 的"逐字节试探"逻辑。

## 5. reject_candidates 机制：按 token 而非字符过滤

### 5.1 为什么不能按字符过滤

词表里的 token 是多字节串。比如 `"\n}"` 是一个 token，`".5"` 也是一个 token。如果只看 token 首字符是否合法，会误判：
- 栈期待 `[0-9]`，token `"3.14"` 首字符 `'3'` 合法，但 token 内部有 `.`，而栈此刻不期待 `.`--按字符过滤会**误放行**。
- 栈期待 `.`，token `".5"` 首字符 `.` 合法，但后面 `5` 期待 `digit`--按字符过滤不知道怎么处理非首字符。

所以必须**逐字节**试探 token 是否能延续当前语法。

### 5.2 算法（`llama_grammar_reject_candidates_for_stack`，`:1110`）

对每个候选 token（已 decode 成 code_points 数组，末尾带 0 终止符）：
1. 取栈顶 `stack_pos`（`:1127`）。
2. 若是 `TOKEN`/`TOKEN_NOT`（按 token id 匹配）：直接比对 token id（`:1129`-`:1142`）。
3. 若是字符类：
   - 若 token 字节已用完（`*tok.code_points == 0`，`:1149`）：检查有没有半截 UTF-8（`tok.partial_utf8.n_remain != 0`）。有且补不全成合法字符就 reject（`:1152`-`:1155`）；否则**不加入 rejects**（部分接受，见 5.3）。
   - 若第一个 code point 匹配字符类（`:1156`）：把 token 的 code_points 指针后移一位（`:1157`），栈也推进到 `match_char` 返回的下一位置，**递归**调 `reject_candidates` 处理剩余字节（`:1173`）。
   - 否则不匹配 -> reject（`:1158`）。

外层 `llama_grammar_reject_candidates`（`:993`）对**每个**栈都跑一遍 `reject_candidates_for_stack`，对 rejects 取**累积**--只有"所有栈都拒绝"的 token 才最终被屏蔽。换句话说，只要有一条栈能接受这个 token，它就保留。

### 5.3 "半匹配"举例

**例 1**：栈期待字符串 `"}"`，候选 token 是 `"\n}"`（两个字符）：
1. 第一个 code point `'\n'`，`match_char` 比对 `'}'`：不匹配 -> reject。
2. 整个 token 被屏蔽。

**例 2**：栈期待 `[^"]`（任意非引号字符），候选 token 是 `"ab`（BPE 切分到一半，缺右引号）：
1. `'a'` 匹配 `[^"]`，token 指针后移，栈推进。
2. `'b'` 匹配 `[^"]`，token 指针后移，栈推进。
3. token 字节用完（`*tok.code_points == 0`），没有 partial UTF-8 -> 这个 token 是**部分接受（partial accept）**：它能"暂时"被语法吃下，但语法还没结束（栈非空，期待下一个字符是 `[^"]` 或 `"`）。这个 token 被保留，下一步采样可以选它，选完栈推进，下一步候选要继续匹配 `[^"]` 或 `"`。

这就是"一个 token 可能半匹配"的处理：token 走完了语法没走完，没关系，把它当作"推进了一部分"接受，下一步继续约束。

### 5.4 partial UTF-8 的细节

多字节 UTF-8 字符（如中文，3 字节）可能被词表切到一个 token 边界上：token 只含前 2 字节。`llama_partial_utf8`（`llama-grammar.h:52`）记录"已累积的位值 + 还差几字节"。`llama_grammar_match_partial_char`（`:845`）算出"这个半截字符可能补全成的码点范围 [low, high]"（`:860`-`:861`），再判断范围是否与栈顶字符类相交（`:871`-`:888`）。相交就保留（有补全成合法字符的可能），不相交就 reject。

`apply_impl`（`:1428`）decode token 时带上 `grammar.partial_utf8`（前一个 token 留下的半截），保证跨 token 边界的 UTF-8 字符也能正确约束。

## 一、GBNF grammar 约束采样（src/llama-grammar.cpp）

### 语法解析（`llama_grammar_parser`）
- `parse(src)`（:744）把 GBNF 文本解析成 `llama_grammar_rules`
- 规则由 `llama_grammar_rule`（一系列 `llama_grammar_element`）组成，token 类型：`CHAR`/`CHAR_NOT`/`CHAR_RNG_UPPER`/`CHAR_ALT`/`CHAR_ANY`/`RULE_REF`/`TOKEN`/`END` 等
- `parse_alternates`/`parse_sequence`/`parse_rule`（:444/:461/:716）递归下降

### 运行时状态：栈式 VM
`llama_grammar` 持有一组 `stacks`（`llama-grammar.h:134`），每个 stack 是「当前可匹配的规则位置」的活动集合。生成时维护栈，表示语法当前可能所处的状态（详见第 4 节手算）。

### 采样约束（核心）
`llama_grammar_apply_impl`（:1396）对**每个候选 token**：
1. 把 token 的文本片段 decode 成 code_points（`:1428`）
2. `llama_grammar_reject_candidates`（:993）对每个 stack 调 `reject_candidates_for_stack`（:1110），**剔除**会让语法卡死的 token
3. 把被拒 token 的 `logit` 设为 `-INFINITY`（`:1435`），产出「被允许的候选子集」，采样器在其间选

> 关键：**按 token 过滤而非字符**。候选 token 的字节序列逐一试探，只有「能延续当前语法状态」的 token 才保留。这就是为什么 `grammar` 采样器能强制 JSON 合法--非法 token 直接被拒。

### 接受（`llama_grammar_accept`，:1099 / `accept_token` :1513）
选中 token 后，把它的文本真正推进语法栈，更新状态（供下一个 token 约束）。

### 左递归检测（:1012）
预处理阶段检测左递归规则，避免无限递归（`llama_grammar_detect_left_recursion`）。详见第 8 节。

## 二、PEG 解析（common/peg-parser）

**Builder 模式**：用 C++ 运算符组合语法，`operator+`=序列、`operator|`=选择、`operator<<`=空格分隔序列（`peg-parser.h:43`-`:56`）：

```cpp
common_peg_parser_builder p;
auto integer = p.rule("integer", [&]() {
    auto digit = p.chars("[0-9]", 1, 1);              // 一个数字
    auto first = p.chars("[1-9]", 1, 1);               // 首位 1-9
    return p.choice({
        p.literal("0"),                                // 单独 0
        p.sequence({ first, p.zero_or_more(digit) })   // 1-9 后跟任意数字
    });
});
```

对应 PEG 文法（与 `peg-parser.cpp:1327` 的 `json_number` 思路一致）：

```
integer <- "0" / [1-9][0-9]*
```

builder 产生 `common_peg_parser_variant`（`peg-parser.h:284`-`:306`，一个 `std::variant`，覆盖所有解析器类型），存进 `common_peg_arena`。`arena.parse(ctx)` 跑 PEG 解析，产出 AST（`common_peg_ast_node`，`peg-parser.h:74`）。

### PEG 转编译成 GBNF 再约束采样

`common_peg_arena::build_grammar`（`peg-parser.cpp:1713`）把 PEG 树翻译成 GBNF 文本。翻译规则在 `to_gbnf` lambda（`:1761`）里：
- `literal("abc")` -> `"abc"`
- `sequence(A, B)` -> `A B`
- `choice(A, B)` -> `A | B`
- `zero_or_more(p)` -> `p*`
- `chars("[0-9]")` -> `[0-9]*`
- `negate(p)` -> **无法翻译**（PEG 的 `!` 在 CFG 里表达不了，`docs/development/parsing.md:131` 警告）

完整流水线（`common/chat.cpp` 等用）：

```
JSON schema ──┐
              ├─► common_peg_parser_builder ──► common_peg_arena
              │       (PEG 树, 可执行解析)            │
              │                                       │
              │                                       ├─► parse()  -> AST (运行时解析模型输出)
              │                                       │
              │                                       └─► build_grammar() ──► GBNF 文本
              │                                                                    │
              │                                                                    ▼
              └────────────────────────────────────────────────► llama_sampler_init_grammar
                                                                                  │
                                                                                  ▼
                                                              运行时约束采样（本篇第 4-6 节）
```

### 与 GBNF 的分工
- **GBNF**：离线定义好、直接约束采样的格式（用户传 `--grammar-file`，server 直接用）
- **PEG**：定义更丰富/可组合的语法，运行时解析文本（如解析工具调用的 AST），必要时编译成 GBNF 约束**后续**生成。`docs/development/parsing.md:117` 起有完整说明

## 三、在采样链中的位置（对照 `05`）

`llama_sampler_grammar`（`llama-sampler.cpp:2519` 的 `llama_sampler_grammar_i`）封装了这套逻辑：

| 接口 | 函数 | 干什么 |
|---|---|---|
| `apply` | `llama_sampler_grammar_apply`（`llama-sampler.cpp:2448`） | 调 `llama_grammar_apply_impl`（`:1396`）：decode 候选 -> `reject_candidates` 算屏蔽集 -> 设 `-INFINITY` |
| `accept` | `llama_sampler_grammar_accept_impl`（`llama-sampler.cpp:2441`） | 调 `llama_grammar_accept_impl`（`:1439`）-> `llama_grammar_accept_token`（`:1513`）：推进所有栈 |
| `reset` | `llama_sampler_grammar_reset` | 新序列时清空栈、重建初始栈 |

呼应 `05`：grammar 在链尾 apply 阶段过滤候选，dist 在被允许集合里采样，accept 推进栈。三步循环，直到 EOG。

精确的挂载位置见 `05 §4.3`：grammar 是 `common_sampler_sample` 里的**链外挂件**（`common/sampling.cpp:546-584`），可选 `grammar_first` 两种模式——先掩码再采样，或先普通采样再对单 token 做合法性检查、非法则重置重采。server 请求带 `json_schema`/`grammar` 时，`params.sampling.grammar` 被填成 `COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT`（`common/arg.cpp:1898`），由 `post_decode` 前的 slot 初始化建出 grammar sampler。

### lazy grammar（按需触发）

`llama-grammar.h:142` 起的 `lazy`/`awaiting_trigger` 字段：lazy 模式下，grammar 先不约束，等模型输出"触发词/触发 token/触发正则"后才开始约束。常用于"模型先输出散文，遇到 `<tool_call>` 后强制 JSON"的场景。触发前 `apply` 直接 return（`:1399`-`:1401`），触发后回放 buffer 里的 token 重建栈（`:1444`-`:1484`）。

触发式约束的上层自动决策见 `13b`：从 chat template 的差分分析里推断该模型用哪种工具格式、触发标记是什么，再据此生成 PEG/GBNF 与 lazy 触发配置。

## 四、左递归检测（预处理）

`llama_grammar_detect_left_recursion`（`:1012`）在 `init_impl`（`:1183` / `:1252`）里跑。CFG 允许 `A -> A B` 这种左递归，但本实现用栈展开，遇到左递归会无限分裂（`advance_stack` 的 `seen` 集合虽能防死循环，但会导致初始栈为空，行为不对）。所以预处理检测到就拒绝：

```cpp
if (llama_grammar_detect_left_recursion(vec_rules, i, ...)) {
    LLAMA_LOG_ERROR("unsupported grammar, left recursion detected ...");
    return nullptr;
}
```

写 GBNF 时把左递归改写成右递归即可（`A -> B A'`，`A' -> B A' | <空>`），就像 `handle_repetitions` 对 `+` 做的那样。

## 追问方向
- `reject_candidates_for_stack` 的具体栈推进算法（`llama-grammar.cpp:1110`-`:1179`，本篇第 5 节已展开）
- `common_grammar_builder` 如何把 PEG 转成 GBNF（`common/peg-parser.cpp:1713`，本篇第 7 节已展开）
- JSON schema -> grammar 的转换（`common/json-schema-to-grammar.cpp`，`examples/json_schema_to_grammar.py`）
- lazy grammar 的触发回放细节（`:1439`-`:1496`）
