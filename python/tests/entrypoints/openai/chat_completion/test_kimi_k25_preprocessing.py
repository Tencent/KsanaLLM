# Copyright 2026 Tencent Inc. All rights reserved.

from types import SimpleNamespace

import pytest

from openaiapi import openai_adapter
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.serving_chat import KsanaOpenAIServingChat

from .utils import Output, Status, Timing, WEATHER_TOOL


def make_serving(model_type="kimi_k25", plugin=True):
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.tokenizer = SimpleNamespace(encode=lambda prompt, **kwargs: [1, 2])
    serving.config = OpenAIConfig()
    serving.llm_server = SimpleNamespace(
        engine_args=SimpleNamespace(model_type=model_type, trust_remote_code=True, max_token_len=128),
        model=SimpleNamespace(_ksana_plugin=SimpleNamespace(_ksana_plugin=[object()] if plugin else None)),
    )
    serving.use_deepseek_v32_encoding = False
    serving.use_deepseek_v4_encoding = False
    serving.use_deepseek_v41_encoding = False
    serving.use_kimi_k3_encoding = False
    serving.reasoning_parser = None
    serving.tool_parser = None
    serving.chat_template = "server template"
    serving.chat_template_content_format = "string"

    async def tokenize(*args, **kwargs):
        return serving._tokenize_prompt_input(*args, **kwargs)

    serving._tokenize_prompt_input_async = tokenize
    return serving


def request_with_image(**kwargs):
    return ChatCompletionRequest(
        model="test",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "file:///image.png"}},
            ],
        }],
        **kwargs,
    )


@pytest.mark.asyncio
async def test_multimodal_template_options_match_text_precedence(monkeypatch):
    serving = make_serving()
    request = request_with_image(reasoning_effort="high", max_completion_tokens=11)
    tools = [WEATHER_TOOL]
    kwargs = {
        "chat_template": "server template",
        "chat_template_content_format": "string",
        "tool_dicts": tools,
        "documents": [{"title": "document", "text": "context"}],
        "add_generation_prompt": True,
        "continue_final_message": False,
        "chat_template_kwargs": {
            "chat_template": "request override",
            "add_generation_prompt": False,
            "continue_final_message": True,
            "thinking": False,
            "reasoning_effort": "low",
        },
        "truncate_prompt_tokens": 40,
        "add_special_tokens": True,
    }
    _, _, prompts = await serving._preprocess_chat(request, serving.tokenizer, request.messages, **kwargs)
    options = prompts[0]["chat_template_options"]

    calls = []

    def render(tokenizer, conversation, trust_remote_code, **template_kwargs):
        calls.append(template_kwargs)
        return "prompt"

    monkeypatch.setattr(openai_adapter, "apply_hf_chat_template", render)
    monkeypatch.setattr(openai_adapter, "resolve_chat_template_content_format", lambda *args, **kwargs: "string")
    monkeypatch.setattr(
        openai_adapter, "parse_chat_messages_futures", lambda messages, *args, **kwargs: (messages, None)
    )
    text_messages = [{"role": "user", "content": "describe"}]
    await serving._preprocess_chat(request, serving.tokenizer, text_messages, **kwargs)

    assert options["template_kwargs"] == calls[0]
    assert options["template_kwargs"]["chat_template"] == "request override"
    assert options["template_kwargs"]["tools"] == tools
    assert options["template_kwargs"]["reasoning_effort"] == "high"
    assert options["template_kwargs"]["thinking"] is False
    assert options["template_kwargs"]["continue_final_message"] is True
    assert options["add_special_tokens"] is True
    assert options["truncate_prompt_tokens"] == 40
    assert options["max_model_len"] == 128
    assert options["max_tokens"] == 11
    assert "truncate_prompt_tokens" not in options["template_kwargs"]


@pytest.mark.asyncio
async def test_other_multimodal_plugins_keep_existing_adapter_contract():
    serving = make_serving(model_type="qwen2_vl")
    request = request_with_image(additional_params={"max_pixels": 8000})
    _, _, prompts = await serving._preprocess_chat(
        request, serving.tokenizer, request.messages,
        chat_template="template", chat_template_content_format="string",
    )
    assert prompts == [{"prompt_token_ids": [], "multi_modal_data": []}]
    assert "additional_params" not in serving._convert_to_ksana_request(request)


@pytest.mark.asyncio
async def test_missing_multimodal_plugin_rejects_request():
    serving = make_serving(plugin=False)
    request = request_with_image()
    with pytest.raises(ValueError, match="not supported"):
        await serving._preprocess_chat(
            request, serving.tokenizer, request.messages,
            chat_template="template", chat_template_content_format="string",
        )


@pytest.mark.asyncio
async def test_kimi_media_request_normalizes_tool_history_preserving_arguments():
    serving = make_serving()
    history = [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "functions.get_weather:0", "type": "function",
            "function": {"name": "get_weather", "arguments": '{ "city" : "北京" }'},
        }]},
        {"role": "tool", "tool_call_id": "functions.get_weather:0", "content": [
            {"type": "text", "text": "sunny"}, {"type": "text", "text": "warm"},
        ]},
    ]
    request = ChatCompletionRequest(model="test", messages=history + request_with_image().messages)
    conversation, _, _ = await serving._preprocess_chat(
        request, serving.tokenizer, request.messages,
        chat_template="template", chat_template_content_format="string",
    )
    assert conversation[0]["tool_calls"][0]["function"]["arguments"] == {"city": "北京"}
    assert conversation[0]["content"] == ""
    assert conversation[1]["content"] == "sunny\nwarm"
    assert conversation[1]["tool_call_id"] == "functions.get_weather:0"
    assert conversation[2] == request.messages[2]
    assert isinstance(request.messages[0]["tool_calls"], list)
    assert request.messages[0]["tool_calls"][0]["function"]["arguments"] == '{ "city" : "北京" }'
    assert request.messages[1]["content"] == history[1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["kimi_k25", "qwen2_vl"])
async def test_serving_carries_template_and_tokenization_options_to_engine(model_type):
    serving = make_serving(model_type=model_type)
    request = request_with_image(
        tools=[WEATHER_TOOL], tool_choice="none", chat_template="request template",
        chat_template_kwargs={"thinking": False}, max_tokens=8, max_completion_tokens=12,
        truncate_prompt_tokens=20, add_special_tokens=False,
        additional_params={"max_pixels": 8000},
    )
    received = []

    async def accept_model(request):
        return None

    async def generate(request_dict, **kwargs):
        received.append(request_dict)
        return Status(), Output("answer"), Timing()

    async def respond(*args, **kwargs):
        return "completed"

    serving._check_model = accept_model
    serving._get_model_name = lambda model: model
    serving.llm_server.model.generate = generate
    serving._chat_completion_full_generator = respond
    response = await serving.create_chat_completion(request)

    assert response == "completed"
    if model_type != "kimi_k25":
        assert "additional_params" not in received[0]
        assert "chat_template_options" not in received[0]
        return
    assert received[0]["additional_params"] == {"max_pixels": 8000}
    options = received[0]["chat_template_options"]
    assert options["template_kwargs"]["chat_template"] == "request template"
    assert options["template_kwargs"]["tools"][0]["function"]["name"] == "get_weather"
    assert options["template_kwargs"]["thinking"] is False
    assert options["add_special_tokens"] is False
    assert options["truncate_prompt_tokens"] == 20
    assert options["max_tokens"] == received[0]["sampling_config"]["max_new_tokens"] == 8
    assert received[0]["messages"] == request.messages
