# Fixtures

`dsml_missing_think_end.json`: the 29 DeepSeek-V4.1 outputs from KSAN-697 that lack
`</think>` (16 SGLang + 13 vLLM samples, decoded with `skip_special_tokens=False`;
one user path segment anonymized in text and expected arguments alike).
`expected_tool_calls` are the arguments produced by SGLang + deepseek-recipe 0.2.0 on the
same token ids; one case (`sglang_sample_high_073`) has no tool section.
