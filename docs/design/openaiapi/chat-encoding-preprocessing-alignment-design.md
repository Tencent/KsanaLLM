# Chat Encoding 与请求预处理 SGLang 对齐方案

> 版本：1.1｜更新日期：2026-12-03｜对应任务：KSAN-955（Stage 3）、KSAN-1041/1048、KSAN-1014（SGLang `#49514`）
> 本文档说明 `python/openaiapi/chat_encoding/`、`python/openaiapi/parser/` 与预处理主链路对齐后的最新结构与落地机制。

## 1. 模块边界与目录布局

原顶层的模板检测与专属模型编码文件已正式收敛至两个子包，历史 `encodings/` 与 `DsmlPromptTokenizer` 已全部移除：

- **`python/openaiapi/parser/`**：`template_detection.py`、`jinja_template_utils.py`、`hunyuan_reasoning.py`、`deepseek_recipe_renderer.py`。
- **`python/openaiapi/chat_encoding/`**：`__init__.py`、`chat_encoding_adapters.py`、`encoding_dsv32.py`、`encoding_dsv4.py`、`encoding_dsv41.py`、`encoding_kimi_k3.py`、`kimi_k3_wire.py`、`serving_kimi_k3.py`、`serving_deepseek_recipe.py`、`deepseek_recipe_output.py`。

## 2. Chat Encoding 自动识别与预处理链路

- **模板能力检测与缓存（`parser/template_detection.py`, `parser/jinja_template_utils.py`, `KSAN-1041`）**：
  - `detect_chat_encoding_spec(...)` 自动识别 `dsv4`、`dsv41`、`kimi_k3` 或通用 HF Jinja 模板；
  - `detect_jinja_template_content_format()` 与 `jinja_template_may_reorder_tool_results()` 使用 `lru_cache` 缓存 Jinja AST 解析结果，消除每次请求的重复 AST 编译。
- **适配器分发与预处理统一（`openai_adapter.py`, `serving_chat.py::_process_messages`）**：
  1. `hunyuan_reasoning.maybe_normalize_hunyuan_reasoning_effort()` 归一化混元推理档位；
  2. `_canonicalize_tool_message_order()` 规范连续 tool 响应顺序以提升 Prefix Cache 命中；
  3. 专属适配器路由（`dsv4`/`dsv41` 走 `serving_deepseek_recipe.py`，`kimi_k3` 走 `serving_kimi_k3.py`）与通用 HF Jinja 渲染路径；
  4. 当编码结果为 `list[int]` Token 序列时，`serving_chat.py::_process_messages` 调用 `_normalize_prompt_tokens_to_input(..., decode_prompt=False)` 跳过对长上下文 `prompt_ids` 的冗余全量 `tokenizer.decode`；
  5. `multimodal_utils.py` 统一处理 `kimi_k25`（`chat_template_options`）与 `deepseek_v41`（`multi_modal_data`）视觉输入桥接。

## 3. 专属模型适配要点

- **DeepSeek-V4 / V4.1（`parser/deepseek_recipe_renderer.py`, `chat_encoding/serving_deepseek_recipe.py`）**：
  - 基于容器固定依赖 `deepseek-recipe==0.2.0` 将 messages/tools/response_format/`thinking`/`reasoning_effort`/`effort_budget` 直接编码为准确 `prompt_ids`，并开启 `mutate_body=False` 保护原始请求、`include={"messages", "response_format", "tool_choice"}` 裁剪 `model_dump` 开销；
  - **纯 Python Message 级 `tools` 渲染（同步 SGLang `#49514`）**：`DeepSeekRecipe.convert()` 先保留原始 `tool_choice`，再通过 `_take_message_tools()` / `_declare_message_tools()` 支持在 `system`/`developer` 消息上局部声明 `tools`（`defer_loading=True`）并正确映射 `.messages[i]` 报错索引，同时拒绝在不支持该语法的 `dsv4` 上渲染 message `tools`。
- **Kimi-K3（`chat_encoding/serving_kimi_k3.py`, `kimi_k3_wire.py`）**：
  - 直接通过 `encoding_kimi_k3.py` 产出 token 序列（不经过 Jinja 文本模板），并保持 `reasoning_effort="none"` 与模板、推理解析器、结构化文法三处一致。
- **请求校验与结构化约束（`serving_chat.py::_validate_request`, `request_converter.py`）**：
  - 预处理前校验工具定义合法性（含 `validate_tool_parameters_schema` 与 `hoist_json_schema_defs`）、`tool_calls`/`tool` 消息配对、message `tools` 唯一性及约束冲突；
  - `RequestConverter._get_model_tool_constraint()` 与 `KsanaOpenAIServingChat._uses_model_structural_tag()` 统一基于请求作用域 `constraint_cache` 复用结构化文法判定。
