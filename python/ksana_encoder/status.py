# Copyright 2026 Tencent Inc. All rights reserved.
"""编码客户端与服务共用的状态码；与 csrc/utils/ret_code.h 的 RetCode 保持一致。"""

RET_SUCCESS = 0
RET_INVALID_ARGUMENT = 2000
RET_REQUEST_TERMINATED = 2004
RET_ENCODER_UNAVAILABLE = 2005
RET_REQUEST_TIMEOUT = 3004
RET_RUNTIME_FAILED = 3010
