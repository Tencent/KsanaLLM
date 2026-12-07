import json

from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    SglangExtensionInfo,
    SpecTokensDetails,
)
from openaiapi.request_converter import RequestConverter


def test_chat_request_accepts_spec_tokens_details_flag():
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        return_spec_tokens_details=True,
    )

    assert request.return_spec_tokens_details is True


def test_stream_final_chunk_has_sglang_compatible_spec_details():
    details = SpecTokensDetails(
        spec_num_correct_drafts=11,
        spec_num_proposed_drafts=21,
        spec_verify_ct=3,
    )
    chunk = RequestConverter().format_chat_completion_stream_chunk(
        request_id="chatcmpl-test",
        model_name="test-model",
        finish_reason="stop",
        sglext=SglangExtensionInfo(spec_tokens_details=details),
    )

    payload = json.loads(chunk.removeprefix("data: "))
    assert payload["sglext"]["spec_tokens_details"] == {
        "spec_num_correct_drafts": 11,
        "spec_num_proposed_drafts": 21,
        "spec_verify_ct": 3,
    }


def test_stream_chunk_omits_spec_details_by_default():
    chunk = RequestConverter().format_chat_completion_stream_chunk(
        request_id="chatcmpl-test",
        model_name="test-model",
        content="hello",
    )

    payload = json.loads(chunk.removeprefix("data: "))
    assert "sglext" not in payload
