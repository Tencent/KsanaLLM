# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""``PlainChatEncoding``: chat template only; no reasoning or tool parsing.

Named / required tool choices still work through the guided JSON parser, as in v1.
"""

from typing import Optional

from .delegating_chat_encoding import DelegatingChatEncoding


class PlainChatEncoding(DelegatingChatEncoding):
    name = "plain"

    def __init__(self, tokenizer, model_config=None, chat_template: Optional[str] = None, *,
                 enable_tools: bool = False, **_):
        super().__init__(tokenizer, model_config, chat_template, enable_tools=enable_tools)
