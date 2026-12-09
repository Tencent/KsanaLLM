# Copyright 2026 Tencent Inc.  All rights reserved.
# Adapted from SGLang sglang/srt/environ.py for OpenAI API parser alignment.

import os
import warnings
from contextlib import contextmanager
from enum import IntEnum
from typing import Any


class EnvField:
    _allow_set_name = True

    def __init__(self, default: Any, secret: bool = False):
        self.default = default
        self._set_to_none = False
        self.secret = secret
        self.name = ""

    def __set_name__(self, owner, name):
        assert EnvField._allow_set_name, "Usage like `a = envs.A` is not allowed"
        self.name = name

    def parse(self, value: str) -> Any:
        raise NotImplementedError()

    def _resolve_default(self) -> Any:
        return self.default() if callable(self.default) else self.default

    def get(self) -> Any:
        value = os.getenv(self.name)
        if self._set_to_none:
            assert value == str(None)
            return None
        if value is None:
            return self._resolve_default()
        try:
            return self.parse(value)
        except ValueError as e:
            default = self._resolve_default()
            warnings.warn(
                f'Invalid value for {self.name}: {e}, using default "{default}"'
            )
            return default

    def is_set(self) -> bool:
        return self.name in os.environ

    def set(self, value: Any) -> None:
        self._set_to_none = value is None
        os.environ[self.name] = str(value)

    @contextmanager
    def override(self, value: Any):
        backup_present = self.name in os.environ
        backup_value = os.environ.get(self.name)
        backup_set_to_none = self._set_to_none
        self.set(value)
        try:
            yield
        finally:
            if backup_present and backup_value is not None:
                os.environ[self.name] = backup_value
            else:
                os.environ.pop(self.name, None)
            self._set_to_none = backup_set_to_none

    def clear(self) -> None:
        os.environ.pop(self.name, None)
        self._set_to_none = False

    def __bool__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )

    def __len__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )


class EnvStr(EnvField):
    def parse(self, value: str) -> str:
        return value


class EnvBool(EnvField):
    def parse(self, value: str) -> bool:
        lower = value.lower()
        if lower in ["true", "1", "yes", "y"]:
            return True
        if lower in ["false", "0", "no", "n"]:
            return False
        raise ValueError(f'"{value}" is not a valid boolean value')


class EnvInt(EnvField):
    def parse(self, value: str) -> int:
        try:
            return int(value)
        except ValueError:
            raise ValueError(f'"{value}" is not a valid integer value')


class ToolStrictLevel(IntEnum):
    """Defines the strictness levels for tool call parsing and validation.

    OFF: No strict validation
    FUNCTION: Enables structural tag constraints for all tools
    PARAMETER: Enforces strict parameter validation for all tools
    """

    OFF = 0
    FUNCTION = 1
    PARAMETER = 2


class Envs:
    KSANA_FORWARD_UNKNOWN_TOOLS = EnvBool(False)
    KSANA_TOOL_STRICT_LEVEL = EnvInt(ToolStrictLevel.OFF)
    KSANA_DEFAULT_THINKING = EnvBool(False)
    KSANA_DSV4_REASONING_EFFORT = EnvStr("")
    KSANA_DSV41_REASONING_EFFORT = EnvStr("")
    KSANA_ENABLE_CHAT_TEMPLATE_CACHE = EnvBool(False)
    KSANA_CHAT_TEMPLATE_CACHE_MAX_SIZE = EnvInt(256)
    KSANA_TRUST_REQUEST_CHAT_TEMPLATE = EnvBool(True)


envs = Envs()
