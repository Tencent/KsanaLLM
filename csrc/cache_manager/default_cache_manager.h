/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <type_traits>

#include "cache_manager/direct_cache_manager.h"
#include "cache_manager/kunlun_direct_cache_manager.h"
#include "cache_manager/kunlun_prefix_cache_manager.h"
#include "cache_manager/prefix_cache_manager.h"
#include "device/device_types.h"

namespace ksana_llm {

// Select the backend implementation at compile time. Kunlun reserves ATB page
// 0 as a dummy KV page; other backends retain the standard cache managers.
using DefaultDirectCacheManager =
    std::conditional_t<ACTIVE_DEVICE_TYPE == DEVICE_TYPE_KUNLUN, KunlunDirectCacheManager, DirectCacheManager>;
using DefaultPrefixCacheManager =
    std::conditional_t<ACTIVE_DEVICE_TYPE == DEVICE_TYPE_KUNLUN, KunlunPrefixCacheManager, PrefixCacheManager>;

}  // namespace ksana_llm
