# Tool Parser 测试是怎样工作的

这组测试不启动模型，也不伪造一个 Parser。它把预先写好的“模型输出”交给仓库里的真实 Tool Parser，再检查客户端最终能看到的正文和工具调用。

读完本文应该能回答四个问题：

1. 测试给 Parser 的输入是什么？
2. 流式输出是怎样分段的？
3. 什么结果算通过？
4. `passed`、`xfail` 和 `skipped` 分别说明什么？

更大的测试范围和实施顺序见 [OpenAI API 测试方案](../../../docs/design/openaiapi/openai-parser-test-plan.md)。本文只解释 `python/tests/tool_parsers/` 中已经运行的测试。

## 1. 先看一次完整测试

下面用 DeepSeek V3 调用天气工具为例。测试先写出客户端应该得到的结果：

```text
正文：I will check.
工具名：get_weather
参数：{"city": "Tokyo"}
```

然后由 DeepSeek V3 的测试代码把这组数据写成该模型真实使用的格式：

````text
I will check.<｜tool▁calls▁begin｜>
<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather
```json
{"city": "Tokyo"}
```
<｜tool▁call▁end｜><｜tool▁calls▁end｜>
````

为便于阅读，上面增加了换行；实际字符串以 [DeepSeek V3 renderer](test_deepseekv3_tool_parser.py) 为准。

测试调用的是生产代码中的 `DeepSeekV3ToolParser`，不是测试替身。正确结果应为：

```json
{
  "content": "I will check.",
  "tool_calls": [
    {
      "name": "get_weather",
      "arguments": "{\"city\": \"Tokyo\"}"
    }
  ]
}
```

输入中的 `<｜tool▁calls▁begin｜>` 等控制标记不能出现在 `content` 或 `arguments` 中。参数还要再次按 JSON 解码并与 `{"city": "Tokyo"}` 比较，不能只检查“返回了某个字符串”。

## 2. 完整返回怎样测试

完整返回表示模型生成结束后，一次拿到全部文字。测试直接调用：

```python
parser.extract_tool_calls(model_output, request)
```

然后分别检查：

- `tools_called` 是否正确；
- 正文是否逐字相同，包括空格和换行；
- 工具数量、顺序和名称是否正确；
- 参数能否解码成预先写好的 JSON；
- 控制标记是否从所有客户端可见字段中消失。

测试预期并不是从 Parser 的输出反推出来的。正文、工具名和参数先作为常量写好，renderer 只负责把它们转换成某个模型的输入格式。

## 3. 流式返回怎样测试

流式接口每次只收到一段新输出。生产 Parser 的方法需要同时知道历史和本次新增内容：

```python
parser.extract_tool_calls_streaming(
    previous_text,
    current_text,
    delta_text,
    previous_token_ids,
    current_token_ids,
    delta_token_ids,
    request,
)
```

这些参数的含义是：

| 参数 | 含义 |
|---|---|
| `previous_text` | 本次调用前已经生成的全部文字 |
| `current_text` | 加上本次新输出后的全部文字 |
| `delta_text` | 本次新增的文字 |
| `previous_token_ids` | 本次调用前的全部 Token 编号 |
| `current_token_ids` | 加上本次输出后的全部 Token 编号 |
| `delta_token_ids` | 本次新增的 Token 编号 |

例如模型分两次返回 `"Hello "` 和 `"world"`：

| 次数 | `previous_text` | `delta_text` | `current_text` |
|---|---|---|---|
| 1 | `""` | `"Hello "` | `"Hello "` |
| 2 | `"Hello "` | `"world"` | `"Hello world"` |

[测试驱动](utils.py)会按同样规则维护这些值，并把每次返回的 `DeltaMessage` 重新拼成最终正文和工具调用。最终结果必须与预先写好的答案完全相同，不能丢字、重复或改变工具参数。

### 两种流式分段方式

公共测试使用两种驱动方式：

1. 常规驱动把普通文字按字符送入，把模型声明为原子 Token 的控制标记作为一个整体送入。它适合检查常见的逐 Token 生成。
2. 指定分段驱动直接保存问题现场的 chunk。例如 DeepSeek V3.2 的输入可以明确写成 `("渐变配色。\n\n```<", "yyb-product>内容")`，确保测试真的在 `<` 后切开。

指定分段驱动不会擅自调用结束清理方法。这样 Parser 如果把暂存文字弄丢，测试会直接失败，不会被测试代码额外“救回来”。

## 4. 特殊 Token 和普通文字怎样区分

同一段字面量可能有两种 Token 来源。以 `<|python_tag|>` 为例：

```text
真正的特殊 Token：文字是 <|python_tag|>，Token 编号是 [100000]
普通字符组成：    文字也是 <|python_tag|>，Token 编号类似 [60, 124, 112, ...]
```

第一种表示工具协议，不能泄漏给客户端。第二种如果模型的 Tokenizer 允许产生，就属于普通文字，Parser 不能只因为“看起来相同”而删除。

单元测试会给生产 Parser 配置一个稳定的模拟特殊 Token 编号，从而检查 Parser 是否使用 Token 身份作判断。它不会证明真实 Tokenizer 一定能生成第二种序列；这件事需要真实 Tokenizer 测试。

如果某个 Parser 根本没有公开协议 Token ID，这项测试会显示为 `skipped`，不会假装已经验证。

## 5. 每条公共测试在检查什么

公共测试定义在 [common_tests.py](common_tests.py)。每个模型自动执行适合自己的完整和流式场景。

| 测试名称 | 输入 | 正确结果 |
|---|---|---|
| `test_protocol_marker_contract` | 模型测试配置和一条正常工具输出 | 配置列出的每个标记确实出现在该模型输入中，防止空断言 |
| `test_no_tool_calls` | 普通回答，没有工具标记 | 没有工具调用，正文逐字返回 |
| `test_protocol_markers_are_not_exposed` | 一条正常工具调用 | 工具可正确识别，所有控制标记都不进入正文和参数 |
| `test_similar_marker_is_returned_as_plain_text` | 只差一个字符的标记，例如 `<tool_call?>` | 不识别为工具，整段作为普通正文返回 |
| `test_streaming_releases_disproved_marker_prefix` | 第一段停在标记前缀，第二段证明它不是标记 | 两段普通文字全部返回，不依赖结束清理 |
| `test_streaming_literal_marker_with_plain_token_ids` | 与标记完全相同的文字，但使用普通字符编号 | 不识别为特殊 Token，正文完整返回 |
| `test_streaming_whole_tool_output` | 一个 delta 同时包含正文和完整工具调用 | 正文、工具名和 JSON 参数都正确 |
| `test_typed_arguments` | 字符串、整数、小数、布尔、null、数组和对象 | 参数类型不变 |
| `test_empty_arguments` | 空参数工具调用 | 还原为空对象或该格式约定的等价空串 |
| `test_escaped_strings` | 引号、反斜杠和换行 | JSON 解码后的值与原值相同 |
| `test_truncated_output` | 最后一个工具标记没有生成完整 | Parser 不异常退出；具体截断结果仍在继续补强 |
| `test_parallel_calls` | 连续两个工具调用 | 数量、顺序、名称、参数和调用 ID 都正确 |

模型的真实历史问题保留在自己的测试文件。例如 [DeepSeek V3.2 专项测试](test_deepseekv32_tool_parser.py)保存了 Markdown、图片链接、工具前后正文、多次调用和异常分支的原始分段。公共测试可以防住同类回退，但不会替代这些具体样本。

## 6. 一个模型怎样接入公共测试

每个模型测试文件提供两部分内容：

1. renderer：把相同的正文和工具调用写成该模型自己的输出格式；
2. `ToolParserTestConfig`：说明 Parser 注册名、协议标记和已知限制。

DeepSeek V3 的配置大致如下：

```python
CONFIG = ToolParserTestConfig(
    parser_name="deepseek_v3",
    renderer=render_deepseek_v3,
    protocol_markers=(
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁call▁end｜>",
        "<｜tool▁sep｜>",
    ),
)

class TestDeepSeekV3ToolParser(ToolParserTests, ParallelToolParserTests):
    ...
```

配置字段的用途：

| 字段 | 用途 |
|---|---|
| `parser_name` | 从生产注册表取得真实 Parser 类 |
| `renderer` | 构造该模型格式的测试输入 |
| `protocol_markers` | 列出不能泄漏的工具控制标记 |
| `markerless_reason` | 格式没有控制标记时，明确说明原因 |
| `protocol_renderer` | 只有特殊包装形式需要单独输入时使用，例如 Llama4 Pythonic |
| `preserves_content` | 该模型格式是否允许工具调用前带正文 |
| `atomic_markers` | 测试驱动必须作为一个 Token 处理的标记 |
| `xfail_streaming` / `xfail_nonstreaming` | 已复现、尚未修复的具体问题 |

[注册表测试](test_registry.py)会比较生产注册表和测试配置。以后新增 Tool Parser 却没有测试模块，测试会失败。

## 7. 怎样理解测试结果

### passed

输入经过当前生产 Parser 后，所有断言都满足。

### xfailed

测试已经证明当前代码不满足要求，并把它记录为已知失败。它不代表功能正确。

新增公共测试的已知失败使用 `strict=True`，并区分两类错误：

- `CommonContentMismatch` 只允许已知的正文丢失；工具名和参数必须先通过检查。
- `CommonToolCallMismatch` 只允许已知的工具还原失败。

如果修复后测试通过，pytest 会报告 XPASS 并返回失败，提醒维护者删除旧的 xfail 标记。如果出现另一类错误，例如原来只是丢正文，现在连工具参数也坏了，限定的异常类型不会放行它。

### skipped

该检查没有足够的真实前提。例如 Pythonic 格式没有工具控制标记，或者某个 Parser 没有公开协议 Token ID。跳过原因会出现在 pytest 输出中。

## 8. 当前公共测试发现了什么

截至 2026-09-09，本轮公共测试覆盖 14 个注册名称。

| Parser | 真标记隐藏 | 相似标记和跨段前缀 | 相同文字、普通 Token | 整段 delta |
|---|---|---|---|---|
| DeepSeek V3 | 通过 | 通过 | 通过 | 已知失败：丢正文 |
| DeepSeek V3.1 | 通过 | 通过 | 通过 | 已知失败：丢正文 |
| DeepSeek V3.2 | 通过 | 已知失败：流式丢正文 | 不适用：无公开协议 Token ID | 已知失败：丢正文 |
| DeepSeek V4 | 通过 | 已知失败：流式丢正文 | 不适用：无公开协议 Token ID | 已知失败：丢正文 |
| GLM4.7 | 通过 | 通过 | 已知失败：误删 | 通过 |
| Hermes | 通过 | 通过 | 通过 | 已知失败：未返回工具 |
| InternLM2 | 通过 | 已知失败：流式丢正文 | 不适用：无公开协议 Token ID | 已知失败：未返回工具 |
| Kimi K2 | 通过 | 通过 | 通过 | 已知失败：丢正文 |
| Kimi K3 | 通过 | 通过 | 不适用：无公开协议 Token ID | 通过 |
| Llama3 JSON | 通过 | 通过 | 已知失败：误删 | 已知失败：未返回工具 |
| Llama4 JSON | 通过 | 通过 | 已知失败：误删 | 已知失败：未返回工具 |
| Llama4 Pythonic | 通过 | 通过 | 不适用：无公开协议 Token ID | 通过 |
| Mistral | 通过 | 通过 | 已知失败：误删 | 已知失败：未返回工具 |
| Pythonic | 不适用：无控制标记 | 不适用：无控制标记 | 不适用：无协议 Token ID | 通过 |

“真标记隐藏”同时测试完整和流式路径。表中只列本轮新增的公共检查；参数类型、转义、多工具以及各模型专项还有各自的已有结果。

## 9. 怎样运行和查看失败

在仓库根目录运行全部 Tool Parser 和 Reasoning Parser 测试：

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
  python/tests/tool_parsers python/tests/reasoning
```

当前结果：

```text
295 passed, 62 xfailed, 11 skipped
```

只运行 DeepSeek V3：

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
  python/tests/tool_parsers/test_deepseekv3_tool_parser.py
```

只看“整段 delta”测试：

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest -q \
  python/tests/tool_parsers -k streaming_whole_tool_output
```

要查看 xfail 背后的真实报错，临时使用 `--runxfail`：

```bash
PYTHONPATH=python:python/tests python -m pytest --noconftest --runxfail -q \
  python/tests/tool_parsers -k streaming_whole_tool_output
```

这条命令预期返回非零，因为它要求 pytest 暂时不要隐藏已知失败。不要把 `--runxfail` 加入正常的通过检查。

这里使用 `--noconftest` 是为了避开仓库当前顶层测试配置中会覆盖退出状态的已知问题；这些 Parser 测试使用自己的 fixture。

## 10. 这组测试还不能证明什么

这些单元测试不加载模型、模型权重、GPU、真实 Tokenizer 或 HTTP 服务，因此不能证明：

- 模型一定会生成测试中的格式；
- 真实 Tokenizer 会如何切分一个标记；
- EOS Token 在解码后是否会到达 Parser，以及最终 HTTP 响应是否隐藏它；
- `tool_choice=none/auto/required/named` 的完整请求路由全部正确；
- Reasoning Parser 和 Tool Parser 的交接已经覆盖。

这些内容会在真实 Tokenizer、请求转换和服务测试中补充。特别是 EOS，可能在解码阶段就被过滤，也可能因为工具解析需要保留特殊 Token 而进入 Parser；必须沿真实服务路径验证，不能只给单元测试随意添加一个字符串。
