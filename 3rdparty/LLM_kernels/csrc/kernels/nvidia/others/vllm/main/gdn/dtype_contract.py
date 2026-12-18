# Copyright 2026 Tencent Inc. All rights reserved.
#
# GDN kernel dtype contract: FP32_PARAMS 恒 fp32；SSM_PARAMS 指向 rec state 池（恒 bf16）；
# 其余跟随 model dtype。

import torch

# rec state 池存储 dtype（恒 bf16，与 conv 同）。token 进 cubin 名末段 _SSM_*。
STATE_DTYPE = torch.bfloat16
STATE_DTYPE_TOKEN = "bf16"

# (kernel_name, param_name) → always fp32 regardless of model dtype.
FP32_PARAMS: set[tuple[str, str]] = {
    ("fused_post_conv",           "g"),
    ("fused_post_conv",           "beta"),
    ("chunk_local_cumsum_scalar", "s"),
    ("chunk_scaled_dot_kkt",      "A"),
    ("chunk_scaled_dot_kkt",      "g"),
    ("chunk_scaled_dot_kkt",      "beta"),
    ("solve_tril_64",             "A"),
    ("wy_fast_recompute",         "beta"),
    ("wy_fast_recompute",         "g"),
    ("chunk_h",                   "g"),
    ("chunk_o",                   "g"),
    ("fused_recurrent_fwd",       "g"),
    ("fused_recurrent_fwd",       "beta"),
    ("fused_conv_post_c1",        "g"),
    ("fused_conv_post_c1",        "beta"),
    ("fused_conv_post_c1",        "A_log"),
    ("fused_conv_post_c1",        "dt_bias"),
    ("packed_decode",             "A_log"),
    ("packed_decode",             "dt_bias"),
    ("rmsnorm_gated",             "rstd"),
}

# 指向 rec state 池的参数。h0 与 ht 是同一池行，必须同 dtype：kernel 对两者加同一个
# 整数偏移，元素宽度不同则步进字节数不同。
SSM_PARAMS: set[tuple[str, str]] = {
    ("chunk_h", "h0"),
    ("chunk_h", "ht"),
    ("fused_recurrent_fwd", "h0"),
    ("fused_recurrent_fwd", "ht"),
    ("packed_decode", "h0"),
    ("packed_decode", "ht"),
}


def resolve(kernel: str, param: str, model_dtype: torch.dtype) -> torch.dtype:
    if (kernel, param) in SSM_PARAMS:
        return STATE_DTYPE
    return torch.float32 if (kernel, param) in FP32_PARAMS else model_dtype
