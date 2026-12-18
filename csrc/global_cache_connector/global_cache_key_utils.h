/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "global_cache_connector/sha256_lite.h"
#include "utils/logger.h"

namespace ksana_llm {

// prefix_hash 十六进制串的默认长度：取 SHA-256 摘要前 8 字节（64-bit 等价），即 16 位十六进制。
inline constexpr int kGlobalCacheDefaultHashHexLen = 16;
// prefix_hash 十六进制串的最大长度：SHA-256 摘要共 32 字节，全量转十六进制为 64 位字符。
inline constexpr int kGlobalCacheMaxHashHexLen = 64;
// 读取该长度的环境变量名，取值必须落在 [1, 64] 且为偶数（按整字节截取）。
inline constexpr const char* kGlobalCacheHashHexLenEnv = "KSANA_GLOBAL_CACHE_HASH_HEX_LEN";

// 完整 SHA-256 摘要（32 字节）。key 只用截短后的十六进制串，value 头部存完整摘要用于取回校验。
using GcDigest = std::array<uint8_t, sha256_detail::kSha256DigestBytes>;

/**
 * @brief 判断 prefix_hash 十六进制长度是否合法。
 *
 * 合法值必须落在 [1, 64] 且为偶数：长度按整字节截取，奇数长度无法对齐字节边界。
 *
 * @param hex_len 待校验的十六进制长度
 * @return 合法返回 true
 */
inline bool IsValidGlobalCacheHashHexLen(int hex_len) {
  if (hex_len < 1 || hex_len > kGlobalCacheMaxHashHexLen) {
    return false;
  }
  return hex_len % 2 == 0;
}

/**
 * @brief 解析 KSANA_GLOBAL_CACHE_HASH_HEX_LEN 的原始取值，未设置或非法时回落默认长度。
 *
 * 独立成纯函数，单测可直接喂入各种非法取值，不必依赖进程环境变量的设置时序。
 *
 * @param raw 环境变量原始字符串，nullptr 或空串表示未设置
 * @param[out] applied 非空时写入「该取值是否被采纳」（未设置/非法均为 false）
 * @return 实际生效的十六进制长度
 */
inline int ParseGlobalCacheHashHexLen(const char* raw, bool* applied = nullptr) {
  int hex_len = kGlobalCacheDefaultHashHexLen;
  bool ok = false;
  if (raw != nullptr && raw[0] != '\0') {
    char* end = nullptr;
    errno = 0;
    const bool starts_with_digit = raw[0] >= '0' && raw[0] <= '9';
    const int64_t parsed = starts_with_digit ? std::strtoll(raw, &end, 10) : 0;
    // 必须是以数字开头的纯十进制整数、无溢出，且落在合法区间
    if (starts_with_digit && errno == 0 && end != nullptr && *end == '\0' && parsed >= 1 &&
        parsed <= kGlobalCacheMaxHashHexLen && parsed % 2 == 0) {
      hex_len = static_cast<int>(parsed);
      ok = true;
    }
  }
  if (applied != nullptr) {
    *applied = ok;
  }
  return hex_len;
}

/**
 * @brief 取实际生效的 prefix_hash 十六进制长度，环境变量只读取一次并缓存。
 *
 * HashTokenPrefixesIncremental 是每个 block 一次摘要的热路径，不能在每次调用里 getenv，
 * 因此这里用函数内 static 缓存首次结果（C++11 保证初始化线程安全）。
 * 未设置时静默使用默认值；设置了非法值则回落默认值，并打印日志说明实际生效的长度。
 *
 * @return 实际生效的十六进制长度
 */
inline int GetGlobalCacheHashHexLen() {
  static const int cached_hex_len = []() {
    const char* raw = std::getenv(kGlobalCacheHashHexLenEnv);
    bool applied = false;
    const int hex_len = ParseGlobalCacheHashHexLen(raw, &applied);
    if (raw != nullptr && raw[0] != '\0' && !applied) {
      KLLM_LOG_WARNING << "invalid " << kGlobalCacheHashHexLenEnv << "=" << raw
                       << ", expect an even value in [1, 64], fall back to " << hex_len;
    }
    KLLM_LOG_INFO << kGlobalCacheHashHexLenEnv << " in effect: prefix_hash is " << hex_len
                  << " hex chars (first " << hex_len / 2 << " bytes of the SHA-256 digest)";
    return hex_len;
  }();
  return cached_hex_len;
}

/**
 * @brief 把 SHA-256 摘要的前 hex_len/2 字节转成 hex_len 位十六进制字符串。
 *
 * @param digest 32 字节摘要
 * @param hex_len 期望的十六进制字符数；超出 [2, 64] 或非偶数时按实际可截取的整字节数收敛
 * @return 十六进制字符串，长度等于实际截取的字节数 × 2
 */
inline std::string DigestToHex(const uint8_t digest[32], int hex_len) {
  static const char kHexDigits[] = "0123456789abcdef";
  const int bytes = std::clamp(hex_len / 2, 0, static_cast<int>(sizeof(uint8_t) * 32));
  std::string hex;
  hex.reserve(static_cast<size_t>(bytes) * 2);
  for (int i = 0; i < bytes; ++i) {
    hex.push_back(kHexDigits[digest[i] >> 4]);
    hex.push_back(kHexDigits[digest[i] & 0x0F]);
  }
  return hex;
}

/**
 * @brief SHA256 摘要转 prefix_hash：长度由 KSANA_GLOBAL_CACHE_HASH_HEX_LEN 决定。
 *
 * 函数名沿用历史命名，实际长度默认为 16 位（前 8 字节），可通过环境变量配置为 1..64 的偶数。
 *
 * @param digest 32 字节摘要
 * @return prefix_hash 十六进制字符串
 */
inline std::string DigestToHex16(const uint8_t digest[32]) {
  // GetGlobalCacheHashHexLen 内部已是「读一次 + static 缓存」，热路径只多一次初始化守卫检查
  return DigestToHex(digest, GetGlobalCacheHashHexLen());
}

/**
 * @brief 取摘要的前若干位十六进制，用于上传日志里的「短 hash」标识。
 *
 * @param digest 完整 32 字节摘要
 * @param hex_len 需要的十六进制位数（偶数；调用方一般传 4）
 * @return 十六进制字符串
 */
inline std::string GcDigestShortHex(const uint8_t digest[32], int hex_len) {
  return DigestToHex(digest, hex_len);
}

/**
 * @brief 对 token 前缀做 SHA-256，按配置长度截取后返回十六进制 prefix_hash。
 *
 * Uses SHA256 for collision safety (aligned with vLLM v0.11 default).
 *
 * @param data token 数组
 * @param len token 个数
 * @return prefix_hash 十六进制字符串
 */
inline std::string HashTokenPrefix(const int* data, size_t len) {
  uint8_t digest[32];
  sha256_detail::Sha256(reinterpret_cast<const uint8_t*>(data), len * sizeof(int), digest);
  return DigestToHex16(digest);
}

/**
 * @brief 对 token 前缀做 SHA-256，同时给出截短后的十六进制 prefix_hash 与完整 32 字节摘要。
 *
 * 写入全局 cache 时既要用截短的 hex 组 key，又要用完整摘要填 value 头部，
 * 一次 SHA-256 同时产出两者，避免重复计算。
 *
 * @param data token 数组
 * @param len token 个数
 * @param[out] out_digest 完整 32 字节摘要
 * @return prefix_hash 十六进制字符串（长度由 KSANA_GLOBAL_CACHE_HASH_HEX_LEN 决定）
 */
inline std::string HashTokenPrefixWithDigest(const int* data, size_t len, uint8_t out_digest[32]) {
  sha256_detail::Sha256(reinterpret_cast<const uint8_t*>(data), len * sizeof(int), out_digest);
  return DigestToHex(out_digest, GetGlobalCacheHashHexLen());
}

/**
 * @brief 同 HashTokenPrefix，但显式指定十六进制长度，供单测/离线工具使用。
 *
 * @param data token 数组
 * @param len token 个数
 * @param hex_len 十六进制长度，须为 [1, 64] 内的偶数（调用方自行保证）
 * @return prefix_hash 十六进制字符串
 */
inline std::string HashTokenPrefixWithLen(const int* data, size_t len, int hex_len) {
  uint8_t digest[32];
  sha256_detail::Sha256(reinterpret_cast<const uint8_t*>(data), len * sizeof(int), digest);
  return DigestToHex(digest, hex_len);
}

/**
 * @brief 按 block 增量 SHA256，产出 [start_block, end_block) 每个 block 的 prefix hash 与（可选）完整摘要。
 *
 * out_hashes[i] 对应 block (start_block + i)，语义等同
 * HashTokenPrefixWithLen(data, min((bi+1)*block_size, total_tokens), hex_len)。
 * 复杂度 O(total_tokens)，避免对每个 prefix 全量重算。
 *
 * @param data token 数组
 * @param total_tokens token 总数
 * @param block_size 每个 block 的 token 数
 * @param start_block 起始 block（含）
 * @param end_block 结束 block（不含）
 * @param[out] out_hashes 每个 block 的 prefix hash
 * @param hex_len 十六进制长度
 * @param[out] out_digests 非空时同时输出每个 block 的完整 32 字节摘要（与 out_hashes 一一对应）
 */
inline void HashTokenPrefixesIncrementalWithLen(const int* data, int total_tokens, int block_size, int start_block,
                                                int end_block, std::vector<std::string>& out_hashes, int hex_len,
                                                std::vector<GcDigest>* out_digests = nullptr) {
  out_hashes.clear();
  if (out_digests != nullptr) {
    out_digests->clear();
  }
  if (data == nullptr || total_tokens <= 0 || block_size <= 0 || start_block >= end_block) {
    return;
  }
  const int needed = end_block - start_block;
  out_hashes.reserve(static_cast<size_t>(needed));
  if (out_digests != nullptr) {
    out_digests->reserve(static_cast<size_t>(needed));
  }

  const int token_blocks = (total_tokens + block_size - 1) / block_size;
  // 全部落在 token 末尾之后：与 HashTokenPrefix(data, total_tokens) 一致，复用同一 digest
  if (start_block >= token_blocks) {
    uint8_t digest[32];
    sha256_detail::Sha256(reinterpret_cast<const uint8_t*>(data), static_cast<size_t>(total_tokens) * sizeof(int),
                          digest);
    out_hashes.assign(static_cast<size_t>(needed), DigestToHex(digest, hex_len));
    if (out_digests != nullptr) {
      GcDigest value_digest{};
      std::memcpy(value_digest.data(), digest, value_digest.size());
      out_digests->assign(static_cast<size_t>(needed), value_digest);
    }
    return;
  }

  const int clamped_end = std::min(end_block, token_blocks);
  sha256_detail::Sha256Context ctx;
  const size_t seed_tok = static_cast<size_t>(start_block) * static_cast<size_t>(block_size);
  if (seed_tok > 0) {
    ctx.Update(reinterpret_cast<const uint8_t*>(data), seed_tok * sizeof(int));
  }

  for (int bi = start_block; bi < clamped_end; ++bi) {
    const size_t tok_start = static_cast<size_t>(bi) * static_cast<size_t>(block_size);
    const size_t tok_end =
        std::min(static_cast<size_t>(bi + 1) * static_cast<size_t>(block_size), static_cast<size_t>(total_tokens));
    if (tok_start >= tok_end) {
      break;
    }
    ctx.Update(reinterpret_cast<const uint8_t*>(data + tok_start), (tok_end - tok_start) * sizeof(int));
    uint8_t digest[32];
    ctx.FinalizeTo(digest);
    out_hashes.push_back(DigestToHex(digest, hex_len));
    if (out_digests != nullptr) {
      GcDigest value_digest{};
      std::memcpy(value_digest.data(), digest, value_digest.size());
      out_digests->push_back(value_digest);
    }
  }

  // 超出有效 token block 的尾部：旧逻辑仍用 prefix_len=total_tokens，digest 与最后一档相同
  while (static_cast<int>(out_hashes.size()) < needed) {
    out_hashes.push_back(out_hashes.back());
    if (out_digests != nullptr) {
      out_digests->push_back(out_digests->back());
    }
  }
}

/**
 * @brief 按 block 增量 SHA256，产出 [start_block, end_block) 每个 block 的 prefix hash。
 *
 * 长度由 KSANA_GLOBAL_CACHE_HASH_HEX_LEN 决定（读一次后缓存），默认 16 位。
 *
 * @param data token 数组
 * @param total_tokens token 总数
 * @param block_size 每个 block 的 token 数
 * @param start_block 起始 block（含）
 * @param end_block 结束 block（不含）
 * @param[out] out_hashes 每个 block 的 prefix hash
 * @param[out] out_digests 非空时同时输出每个 block 的完整 32 字节摘要
 */
inline void HashTokenPrefixesIncremental(const int* data, int total_tokens, int block_size, int start_block,
                                         int end_block, std::vector<std::string>& out_hashes,
                                         std::vector<GcDigest>* out_digests = nullptr) {
  HashTokenPrefixesIncrementalWithLen(data, total_tokens, block_size, start_block, end_block, out_hashes,
                                      GetGlobalCacheHashHexLen(), out_digests);
}

// 单机也写 _pp0。v1 旧格式 kv_/skv_ 不再生成、不读、不迁，v2 与 v1 key 空间天然隔离。
/**
 * @brief 拼出主 KV block 的 key（v2 版本化前缀）。
 *
 * @param prefix_hash 前缀哈希
 * @param tp_rank TP rank
 * @param pp_rank PP rank
 * @param layer_index 层号
 * @param block_idx block 序号
 * @return 形如 kv2_{prefix_hash}_tp{t}_pp{p}_l{l}_b{b} 的 key
 */
inline std::string MakeBlockKey(const std::string& prefix_hash, int tp_rank, int pp_rank, int layer_index,
                                int block_idx) {
  return "kv2_" + prefix_hash + "_tp" + std::to_string(tp_rank) + "_pp" + std::to_string(pp_rank) + "_l" +
         std::to_string(layer_index) + "_b" + std::to_string(block_idx);
}

/**
 * @brief SWA block 的 key，与主 KV 共用同一个前缀哈希，只靠 "skv2_" 前缀区分命名空间。
 *
 * 共用前缀哈希使得「主 KV 命中」与「SWA 命中」可以按同一个 block index 直接对齐比较。
 * 格式同样带 pp_rank 与 v2 版本前缀，与主 KV 一起整体换新。
 *
 * @param prefix_hash 前缀哈希
 * @param tp_rank TP rank
 * @param pp_rank PP rank
 * @param layer_index 层号
 * @param block_idx block 序号
 * @return 形如 skv2_{prefix_hash}_tp{t}_pp{p}_l{l}_b{b} 的 key
 */
inline std::string MakeSwaBlockKey(const std::string& prefix_hash, int tp_rank, int pp_rank, int layer_index,
                                   int block_idx) {
  return "skv2_" + prefix_hash + "_tp" + std::to_string(tp_rank) + "_pp" + std::to_string(pp_rank) + "_l" +
         std::to_string(layer_index) + "_b" + std::to_string(block_idx);
}

/**
 * @brief first token 的 key，用于按首 token 命中。
 *
 * @param prefix_hash 前缀哈希
 * @return 形如 ft_{prefix_hash} 的 key
 */
inline std::string MakeFirstTokenKey(const std::string& prefix_hash) { return "ft_" + prefix_hash; }

// key 里 hash 段的起始字节偏移：由 key 前缀决定（"kv2_"=4 / "skv2_"=5），零字符串解析。
inline constexpr size_t kGcKeyHashOffsetKv2 = 4;
inline constexpr size_t kGcKeyHashOffsetSwa = 5;

/**
 * @brief 定长切片比对 key 中的前缀哈希段与 32 字节 SHA-256 摘要，不做字符串搜索或堆分配。
 *
 * @param key 全局 cache key（如 kv2_{hash}_... 或 skv2_{hash}_...）
 * @param key_hash_offset hash 段在 key 中的固定起始字节偏移
 * @param hex_len 期望比对的十六进制长度（需为偶数且不超过 64）
 * @param digest 完整 32 字节 SHA-256 摘要
 * @return 匹配返回 true
 */
inline bool GcDigestMatchesKeyAtOffset(const std::string& key, size_t key_hash_offset, uint32_t hex_len,
                                       const uint8_t digest[sha256_detail::kSha256DigestBytes]) {
  if (digest == nullptr || hex_len == 0 || (hex_len % 2) != 0 ||
      hex_len > sha256_detail::kSha256DigestBytes * 2 || key.size() < key_hash_offset + hex_len) {
    return false;
  }
  static const char kHexDigits[] = "0123456789abcdef";
  const size_t nbytes = static_cast<size_t>(hex_len / 2);
  for (size_t i = 0; i < nbytes; ++i) {
    if (key[key_hash_offset + i * 2] != kHexDigits[digest[i] >> 4] ||
        key[key_hash_offset + i * 2 + 1] != kHexDigits[digest[i] & 0x0F]) {
      return false;
    }
  }
  return true;
}

/**
 * @brief 格式化单行 [GC-PUT-INFO] 上传信息日志（完整输出本批全部 b<idx>:<4-hex>，不做省略截断）。
 *
 * @param tag 上传类别（如 "kv" 或 "swa"）
 * @param device_id 卡号
 * @param executor_id 执行器编号
 * @param tp_rank TP rank
 * @param pp_rank PP rank
 * @param layer_index 层号
 * @param req_len 本次请求 token_ids 长度
 * @param block_size 每 block token 数
 * @param block_bytes 单 block 净数据字节数
 * @param nb 本批上传块数
 * @param guard_skip 写前语义自检跳过块数
 * @param batch_hash_tags 每块 "b<idx>:<4-hex>" 标签列表
 * @return 单行 [GC-PUT-INFO] 日志字符串
 */
inline std::string FormatGcPutInfoLog(const char* tag, int device_id, int32_t executor_id, int tp_rank, int pp_rank,
                                      int layer_index, size_t req_len, int block_size, size_t block_bytes, size_t nb,
                                      int guard_skip, const std::vector<std::string>& batch_hash_tags) {
  std::string out = "[GC-PUT-INFO] tag=";
  out += (tag != nullptr ? tag : "kv");
  out += " dev=" + std::to_string(device_id);
  out += " exec=" + std::to_string(executor_id);
  out += " tp=" + std::to_string(tp_rank);
  out += " pp=" + std::to_string(pp_rank);
  out += " layer=" + std::to_string(layer_index);
  out += " req_len=" + std::to_string(req_len);
  out += " block_size=" + std::to_string(block_size);
  out += " block_bytes=" + std::to_string(block_bytes);
  out += " nb=" + std::to_string(nb);
  out += " guard_skip=" + std::to_string(guard_skip);
  out += " hashes=";
  for (size_t i = 0; i < batch_hash_tags.size(); ++i) {
    if (i != 0) {
      out += ',';
    }
    out += batch_hash_tags[i];
  }
  return out;
}

}  // namespace ksana_llm
