/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <cstring>

#include "global_cache_connector/sha256_lite.h"

namespace ksana_llm {

// 全局 cache 每个 value 的头部：magic(4) + version(4) + 完整 SHA-256 摘要(32) = 40 字节。
//
// 存储布局：[40B 头部][原来的 KV block 数据]，因此每个 block 在远端多占 40 字节
// （32 字节原始摘要 + 8 字节定长 magic/version）。摘要按 SHA-256 原生输出存二进制，
// 不转 hex 字符串：存 hex 要 64 字节且每次多一次编解码，纯浪费。
// 头部的作用：
//   1) 完整摘要校验：key 里的 prefix_hash 可以按 KSANA_GLOBAL_CACHE_HASH_HEX_LEN 截短，
//      截短后不同前缀可能撞到同一个 key；取回 value 后用 32 字节完整摘要再比一次，
//      不匹配就按 miss 处理，冲突退化成 miss 而不是把别人的 KV 当自己的用。
//   2) magic/version：把「旧格式条目（value 里没有头部）」和「读错位置」与正常条目区分开，
//      校验失败一律按 miss 处理，绝不下发到设备。
inline constexpr uint32_t kGcValueMagic = 0x3143474B;  // 定长整数标记（"KGC1" 小端），不用字符串
inline constexpr uint32_t kGcValueVersion = 1;
// 完整 SHA-256 摘要按原生输出存 32 字节二进制；不转 hex（hex 要 64 字节且多一次编解码）。
inline constexpr size_t kGcValueDigestBytes = sha256_detail::kSha256DigestBytes;
// 头部总长 = 8 字节 magic/version + 32 字节原始摘要 = 40 字节。
inline constexpr size_t kGcValueHeaderBytes = sizeof(uint32_t) * 2 + kGcValueDigestBytes;

struct GcValueHeader {
  uint32_t magic;
  uint32_t version;
  uint8_t digest[kGcValueDigestBytes];
};

static_assert(kGcValueDigestBytes == 32, "value 头部存 32 字节原始 SHA-256 摘要，不是 64 字符 hex 串");
static_assert(sizeof(GcValueHeader) == kGcValueHeaderBytes, "GcValueHeader 必须是 40 字节");

// value 头部校验结果，用于区分「旧格式/未命中」「摘要不匹配」等打点口径。
enum class GcValueCheckResult {
  kOk = 0,              // 头部合法且完整摘要匹配
  kMagicMismatch = 1,   // magic 不对：旧格式条目或读到了非 value 区域
  kVersionMismatch = 2,  // version 不认识
  kDigestMismatch = 3,  // 截短 key 撞了别的前缀：完整摘要不一致
};

/**
 * @brief 校验结果转可读字符串，用于日志与打点。
 *
 * @param result 校验结果
 * @return 静态字符串
 */
inline const char* GcValueCheckResultName(GcValueCheckResult result) {
  switch (result) {
    case GcValueCheckResult::kOk:
      return "ok";
    case GcValueCheckResult::kMagicMismatch:
      return "magic_mismatch";
    case GcValueCheckResult::kVersionMismatch:
      return "version_mismatch";
    case GcValueCheckResult::kDigestMismatch:
      return "digest_mismatch";
  }
  return "unknown";
}

/**
 * @brief 在 value 头部写入 magic / version 与完整 SHA-256 摘要。
 *
 * @param header 指向 value 起始处，至少 kGcValueHeaderBytes 字节可写
 * @param digest 该 block 前缀的完整 32 字节 SHA-256 摘要
 */
inline void FillGcValueHeader(void* header, const uint8_t digest[kGcValueDigestBytes]) {
  GcValueHeader value_header{};
  value_header.magic = kGcValueMagic;
  value_header.version = kGcValueVersion;
  std::memcpy(value_header.digest, digest, kGcValueDigestBytes);
  std::memcpy(header, &value_header, sizeof(value_header));
}

/**
 * @brief 校验 value 头部：magic / version / 完整摘要逐项比对。
 *
 * 用 memcpy 而非 reinterpret_cast 读取，避免 staging buffer 上非对齐访问的未定义行为；
 * 只读头部 kGcValueHeaderBytes 字节，调用方必须保证 buffer 至少有这么多字节，
 * 否则不能调用（读取路径上 buffer 按 block + kGcValueHeaderBytes 申请）。
 *
 * @param header 指向 value 起始处
 * @param expected_digest 该 block 前缀的完整 32 字节 SHA-256 摘要
 * @return 校验结果，kOk 表示可以安全使用这份 value
 */
inline GcValueCheckResult CheckGcValueHeader(const void* header, const uint8_t expected_digest[kGcValueDigestBytes]) {
  if (header == nullptr) {
    return GcValueCheckResult::kMagicMismatch;
  }
  GcValueHeader value_header{};
  std::memcpy(&value_header, header, sizeof(value_header));
  if (value_header.magic != kGcValueMagic) {
    return GcValueCheckResult::kMagicMismatch;
  }
  if (value_header.version != kGcValueVersion) {
    return GcValueCheckResult::kVersionMismatch;
  }
  if (std::memcmp(value_header.digest, expected_digest, kGcValueDigestBytes) != 0) {
    return GcValueCheckResult::kDigestMismatch;
  }
  return GcValueCheckResult::kOk;
}

}  // namespace ksana_llm
