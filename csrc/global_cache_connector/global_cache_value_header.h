/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>

#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

#include "global_cache_connector/crc32c.h"
#include "global_cache_connector/sha256_lite.h"

namespace ksana_llm {

// 全局 cache v2 value 布局（总开销 128 字节：64B 头 + payload + 64B 尾）：
//
// +--------------------------------------------------------------------------+
// | Head (64B)                                                               |
// |   +0   4B  magic          = "KGC2" (0x3243474B)                          |
// |   +4   2B  version        = 2 (绑定 CRC32C)                              |
// |   +6   2B  reserved0      = 0                                            |
// |   +8  32B  digest         = token 前缀完整 SHA-256（原始二进制）           |
// |   +40  8B  ts_ms          = 写入时刻 epoch 毫秒（CLOCK_REALTIME）          |
// |   +48  4B  ip             = 写入方 IPv4（网络字节序）                      |
// |   +52  4B  executor_id    = 写入方 executor（KSANA_EXECUTOR_ID，未设 -1）  |
// |   +56  4B  req_len        = 请求 token 长度                              |
// |   +60  4B  reserved1      = 0                                            |
// +--------------------------------------------------------------------------+
// | Payload (block_byte_size / swa_block_byte_size, 起点保持 64B 对齐)       |
// +--------------------------------------------------------------------------+
// | Tail (64B, 尾部按 64B 对齐)                                              |
// |   +0   4B  magic          = "KGCT" (0x5443474B)                          |
// |   +4   4B  crc32c         = 覆盖 Head(64B) + Payload 全部字节            |
// |   +8  56B  reserved       = 0                                            |
// +--------------------------------------------------------------------------+
//
// 设计要点：
//   1) key 同步升级为 kv2_ / skv2_，与一期 KGC1 (kv_ / skv_) 永不碰撞，无需兼容分支。
//   2) 写入方元数据（ts_ms / ip / executor_id / req_len）放在 64B 头部内，尾部同样按
//      64B 对齐（总开销 128B），使任何 64B 对齐的 payload（如 412,160B → 412,288B）在
//      连续 staging 池内天然保持每块起点与 payload 起点 64B 对齐；同时本地槽位仍走
//      GcStagingStrideBytes 兜底非对齐测试长度，且 CRC32C 一次连续扫完 head + payload。
//   3) 读回无条件强制校验：长度 → magic/version → prefix_sha256（防截短 key 冲突）→
//      尾部 magic & CRC32C（防内容损坏）；任一项失败均按 miss 处理并打印 [GC-VALUE-BAD]，
//      绝不下发显存。
inline constexpr uint32_t kGcValueMagic = 0x3243474Bu;    // "KGC2" 小端
inline constexpr uint16_t kGcValueVersion = 2;            // version=2 绑定 CRC32C
inline constexpr uint32_t kGcTrailerMagic = 0x5443474Bu;  // "KGCT" 小端
inline constexpr size_t kGcValueDigestBytes = sha256_detail::kSha256DigestBytes;
inline constexpr size_t kGcValueHeaderBytes = 64;
inline constexpr size_t kGcValueTrailerBytes = 64;
inline constexpr size_t kGcValueOverheadBytes = kGcValueHeaderBytes + kGcValueTrailerBytes;

struct GcValueHeader {
  uint32_t magic;                       // +0  (4B) "KGC2"
  uint16_t version;                     // +4  (2B) = 2（绑定 CRC32C）
  uint16_t reserved0;                   // +6  (2B) = 0
  uint8_t digest[kGcValueDigestBytes];  // +8  (32B) token 前缀完整 SHA-256 摘要
  uint64_t ts_ms;                       // +40 (8B) 写入时刻，epoch 毫秒（与日志对齐）
  uint32_t ip;                          // +48 (4B) 写入方 IPv4（网络字节序）
  int32_t executor_id;                  // +52 (4B) 写入方 executor（KSANA_EXECUTOR_ID，未设置 -1）
  uint32_t req_len;                     // +56 (4B) 请求 token 长度
  uint32_t reserved1;                   // +60 (4B) = 0
};

struct GcValueTrailer {
  uint32_t magic;        // +0 (4B) "KGCT"
  uint32_t crc32c;       // +4 (4B) 覆盖 head 64B + payload 全部字节
  uint8_t reserved[56];  // +8 (56B) = 0（凑齐 64B 对齐尾部）
};

static_assert(kGcValueDigestBytes == 32, "value 头部存 32 字节原始 SHA-256 摘要");
static_assert(sizeof(GcValueHeader) == kGcValueHeaderBytes, "GcValueHeader 必须是 64 字节");
static_assert(offsetof(GcValueHeader, digest) == 8, "digest 偏移必须为 8（入库校验回读按此偏移取 32B）");
static_assert(offsetof(GcValueHeader, ts_ms) == 40, "ts_ms 偏移必须为 40");
static_assert(offsetof(GcValueHeader, ip) == 48, "ip 偏移必须为 48");
static_assert(offsetof(GcValueHeader, executor_id) == 52, "executor_id 偏移必须为 52");
static_assert(offsetof(GcValueHeader, req_len) == 56, "req_len 偏移必须为 56");
static_assert(sizeof(GcValueTrailer) == kGcValueTrailerBytes, "GcValueTrailer 必须是 64 字节");
static_assert(offsetof(GcValueTrailer, crc32c) == 4, "crc32c 偏移必须为 4");
static_assert(offsetof(GcValueTrailer, reserved) == 8, "reserved 偏移必须为 8");

// 写入方元数据（写路径填进 64B 头部，读路径校验失败时打进日志）。
struct GcValueMeta {
  uint64_t ts_ms = 0;
  uint32_t ip = 0;
  int32_t executor_id = -1;
  uint32_t req_len = 0;
};

// value 校验结果，用于区分「截短 key 冲突」「CRC 损坏」「旧格式/截断」等口径。
enum class GcValueCheckResult {
  kOk = 0,                   // 头部、摘要、尾部 CRC32C 均合法
  kMagicMismatch = 1,        // 头部 magic 不对
  kVersionMismatch = 2,      // 头部 version 不认识
  kDigestMismatch = 3,       // 截短 key 撞了别的前缀：完整摘要不一致
  kTrailerMagicMismatch = 4,  // 尾部 magic 不对（尾部截断或覆盖）
  kCrcMismatch = 5,          // CRC32C 不匹配（传输/存储内容损坏）
  kSizeMismatch = 6,         // 取回长度不足或不等于预期整条 value 长度
};

// value 校验明细：校验失败时提供 expect_crc/got_crc/digest_ok 及写入方信息供日志打印。
/**
 * @brief 把 32 字节摘要编码成 64 位十六进制字符串（就地写进 buf，buf 至少 65 字节）。
 *
 * 放在本头文件是为了让校验明细自带摘要原文；不引 key_utils 的 DigestToHex，
 * 因为 key_utils 反过来依赖本文件（避免循环包含）。
 *
 * @param digest 32 字节摘要
 * @param[out] buf 输出缓冲，至少 kGcValueDigestBytes*2+1 字节
 */
inline void GcDigestToHexString(const uint8_t digest[kGcValueDigestBytes], char* buf) {
  static const char kHex[] = "0123456789abcdef";
  for (size_t i = 0; i < kGcValueDigestBytes; ++i) {
    buf[i * 2] = kHex[digest[i] >> 4];
    buf[i * 2 + 1] = kHex[digest[i] & 0x0F];
  }
  buf[kGcValueDigestBytes * 2] = '\0';
}

struct GcValueCheckDetail {
  GcValueCheckResult result = GcValueCheckResult::kOk;
  bool header_valid = false;
  bool digest_ok = false;
  bool trailer_valid = false;
  uint32_t expect_crc = 0;
  uint32_t got_crc = 0;
  uint64_t ts_ms = 0;
  uint32_t ip = 0;
  int32_t executor_id = -1;
  uint32_t req_len = 0;
  // 从 value 头部读出的完整 32 字节 SHA-256 原文（64 位十六进制 + '\0'）。
  // 线上排查 digest_mismatch 时最需要的就是它：可以和服务报错 key 里的 hash、
  // 以及读方算出的期望摘要直接逐字符对照，一眼看出是「谁的数据串进来了」。
  char stored_digest_hex[kGcValueDigestBytes * 2 + 1] = {0};
  // 读方本次算出的期望摘要（同一格式），与 stored_digest_hex 并排打印便于对比。
  char expected_digest_hex[kGcValueDigestBytes * 2 + 1] = {0};
};

/**
 * @brief 计算单条完整 value（64B 头 + payload + 64B 尾）的总字节数。
 *
 * @param payload_bytes KV 或 SWA block 净数据字节数
 * @return 含头尾开销（128B）的总字节数
 */
inline constexpr size_t GcValueBytes(size_t payload_bytes) { return payload_bytes + kGcValueOverheadBytes; }

/**
 * @brief 将本地 staging buffer 槽位步长向上取整到 64 字节边界。
 *
 * 仅作用于本地 staging 池内存间距；当 payload 为 64B 倍数时与 GcValueBytes(payload_bytes)
 * （payload + 128）天然相等，非 64B 对齐的测试长度也可保持本地槽位及 payload 起点 64B 对齐。
 *
 * @param bytes 单条 value 实际字节数
 * @return 64B 对齐后的本地缓冲槽位步长
 */
inline constexpr size_t GcStagingStrideBytes(size_t bytes) { return (bytes + 63) & ~size_t(63); }

/**
 * @brief 取当前 epoch 毫秒时间戳（CLOCK_REALTIME，与日志时间对齐）。
 *
 * @return 毫秒时间戳
 */
inline uint64_t GetGcValueEpochMs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
          .count());
}

/**
 * @brief 解析 executor_id 字符串（未设置或非法返回 -1）。
 *
 * @param raw 环境变量字符串
 * @return executor_id 整数，无效返回 -1
 */
inline int32_t ParseGcExecutorId(const char* raw) {
  if (raw == nullptr || raw[0] == '\0') {
    return -1;
  }
  char* end = nullptr;
  const int64_t val = std::strtoll(raw, &end, 10);
  if (end == raw || *end != '\0' || val < INT32_MIN || val > INT32_MAX) {
    return -1;
  }
  return static_cast<int32_t>(val);
}

/**
 * @brief 将点分十进制 IPv4 字符串解析为网络字节序 uint32_t（非法返回 0）。
 *
 * @param ip_str 点分十进制 IPv4 字符串
 * @return 网络序 IPv4 地址
 */
inline uint32_t ParseIpv4NetworkOrder(const std::string& ip_str) {
  struct in_addr addr{};
  if (ip_str.empty() || inet_pton(AF_INET, ip_str.c_str(), &addr) != 1) {
    return 0;
  }
  return static_cast<uint32_t>(addr.s_addr);
}

/**
 * @brief 将网络字节序 IPv4 格式化为点分十进制字符串。
 *
 * @param ip_net_order 网络序 IPv4 地址
 * @return 点分十进制 IP 字符串
 */
inline std::string FormatIpv4(uint32_t ip_net_order) {
  struct in_addr addr{};
  addr.s_addr = ip_net_order;
  char buf[INET_ADDRSTRLEN] = {0};
  if (inet_ntop(AF_INET, &addr, buf, sizeof(buf)) == nullptr) {
    return "0.0.0.0";
  }
  return std::string(buf);
}

/**
 * @brief 将 epoch 毫秒时间戳格式化为本地时间 YYYY-MM-DD HH:MM:SS.mmm。
 *
 * @param ts_ms epoch 毫秒时间戳
 * @return 格式化后的时间字符串
 */
inline std::string FormatGcTimestampMs(uint64_t ts_ms) {
  const std::time_t sec = static_cast<std::time_t>(ts_ms / 1000);
  const uint32_t ms = static_cast<uint32_t>(ts_ms % 1000);
  struct tm tm_buf{};
  localtime_r(&sec, &tm_buf);
  char buf[96];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%03u", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1,
                tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec, ms);
  return std::string(buf);
}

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
    case GcValueCheckResult::kTrailerMagicMismatch:
      return "trailer_magic_mismatch";
    case GcValueCheckResult::kCrcMismatch:
      return "crc_mismatch";
    case GcValueCheckResult::kSizeMismatch:
      return "size_mismatch";
  }
  return "unknown";
}

/**
 * @brief 填充整条 value 的 64B 头部与 64B 尾部（含覆盖 head+payload 的 CRC32C）。
 *
 * 调用方须保证 payload 已写到 value_buf + kGcValueHeaderBytes，且 value_buf
 * 总长度至少为 GcValueBytes(payload_bytes)。
 *
 * @param value_buf 整条 value 起始指针
 * @param payload_bytes payload 净数据字节数
 * @param digest 该 block 前缀的完整 32 字节 SHA-256 摘要
 * @param meta 写入方元数据（ts_ms / ip / executor_id / req_len）
 */
inline void FillGcValue(void* value_buf, size_t payload_bytes, const uint8_t digest[kGcValueDigestBytes],
                        const GcValueMeta& meta) {
  GcValueHeader header{};
  header.magic = kGcValueMagic;
  header.version = kGcValueVersion;
  header.reserved0 = 0;
  std::memcpy(header.digest, digest, kGcValueDigestBytes);
  header.ts_ms = meta.ts_ms;
  header.ip = meta.ip;
  header.executor_id = meta.executor_id;
  header.req_len = meta.req_len;
  header.reserved1 = 0;
  std::memcpy(value_buf, &header, sizeof(header));

  const size_t covered_bytes = kGcValueHeaderBytes + payload_bytes;
  GcValueTrailer trailer{};
  trailer.magic = kGcTrailerMagic;
  trailer.crc32c = Crc32c(value_buf, covered_bytes);
  std::memcpy(static_cast<uint8_t*>(value_buf) + covered_bytes, &trailer, sizeof(trailer));
}

/**
 * @brief 校验整条 value：长度 → head magic/version → 32B 摘要 → tail magic/CRC32C。
 *
 * 用 memcpy 读取 head/tail，避免非对齐访问 UB。
 *
 * @param value_buf 整条 value 起始指针
 * @param buf_bytes 缓冲区/预期整条 value 字节数（Mock 传入真实 get_into 长度可触发
 *                  kSizeMismatch；真机 BatchGet 不回传单对象长度，传入预期 GcValueBytes）
 * @param payload_bytes 预期 payload 净数据字节数
 * @param expected_digest 该 block 前缀的完整 32 字节 SHA-256 摘要
 * @param[out] detail 可选输出校验明细（含失败时写入方信息与期望/实算 CRC）
 * @return 校验结果，kOk 表示可以安全下发显存
 */
inline GcValueCheckResult CheckGcValue(const void* value_buf, size_t buf_bytes, size_t payload_bytes,
                                       const uint8_t expected_digest[kGcValueDigestBytes],
                                       GcValueCheckDetail* detail = nullptr) {
  GcValueCheckDetail local_detail{};
  auto finish = [&](GcValueCheckResult res) {
    local_detail.result = res;
    if (detail != nullptr) {
      *detail = local_detail;
    }
    return res;
  };

  if (value_buf == nullptr || expected_digest == nullptr) {
    return finish(GcValueCheckResult::kMagicMismatch);
  }
  const size_t expected_total = GcValueBytes(payload_bytes);
  if (buf_bytes < kGcValueHeaderBytes) {
    return finish(GcValueCheckResult::kSizeMismatch);
  }

  GcValueHeader header{};
  std::memcpy(&header, value_buf, sizeof(header));
  const bool magic_ok = (header.magic == kGcValueMagic);
  const bool version_ok = magic_ok && (header.version == kGcValueVersion);
  if (version_ok) {
    local_detail.header_valid = true;
    local_detail.ts_ms = header.ts_ms;
    local_detail.ip = header.ip;
    local_detail.executor_id = header.executor_id;
    local_detail.req_len = header.req_len;
    // 把 value 里的摘要原文与读方期望摘要都留在明细里，失败日志会一起打出来。
    GcDigestToHexString(header.digest, local_detail.stored_digest_hex);
    GcDigestToHexString(expected_digest, local_detail.expected_digest_hex);
    local_detail.digest_ok = (std::memcmp(header.digest, expected_digest, kGcValueDigestBytes) == 0);
  }
  if (buf_bytes != expected_total) {
    return finish(GcValueCheckResult::kSizeMismatch);
  }
  if (!magic_ok) {
    return finish(GcValueCheckResult::kMagicMismatch);
  }
  if (!version_ok) {
    return finish(GcValueCheckResult::kVersionMismatch);
  }
  if (!local_detail.digest_ok) {
    return finish(GcValueCheckResult::kDigestMismatch);
  }

  const size_t covered_bytes = kGcValueHeaderBytes + payload_bytes;
  GcValueTrailer trailer{};
  std::memcpy(&trailer, static_cast<const uint8_t*>(value_buf) + covered_bytes, sizeof(trailer));
  if (trailer.magic != kGcTrailerMagic) {
    return finish(GcValueCheckResult::kTrailerMagicMismatch);
  }
  local_detail.trailer_valid = true;
  local_detail.expect_crc = trailer.crc32c;
  local_detail.got_crc = Crc32c(value_buf, covered_bytes);
  if (local_detail.got_crc != trailer.crc32c) {
    return finish(GcValueCheckResult::kCrcMismatch);
  }

  return finish(GcValueCheckResult::kOk);
}

/**
 * @brief 将校验失败详情格式化为单行 [GC-VALUE-BAD] 诊断日志（含写入方信息）。
 *
 * @param tag 数据类型标签（如 "kv" 或 "swa"）
 * @param key 对应的全局 cache key
 * @param detail CheckGcValue 输出的校验明细
 * @return 格式化后的日志字符串
 */
inline std::string FormatGcValueBadLog(const char* tag, const std::string& key, const GcValueCheckDetail& detail) {
  std::string out = "[GC-VALUE-BAD] tag=";
  out += (tag != nullptr ? tag : "kv");
  out += " reason=";
  out += GcValueCheckResultName(detail.result);
  out += " key=";
  out += key;
  if (detail.trailer_valid) {
    char crc_buf[64];
    std::snprintf(crc_buf, sizeof(crc_buf), " expect_crc=0x%08x got_crc=0x%08x", detail.expect_crc, detail.got_crc);
    out += crc_buf;
  }
  out += " digest_ok=";
  out += (detail.digest_ok ? "1" : "0");
  if (detail.header_valid) {
    out += " ts=";
    out += FormatGcTimestampMs(detail.ts_ms);
    out += " ip=";
    out += FormatIpv4(detail.ip);
    out += " executor=";
    out += std::to_string(detail.executor_id);
    out += " req_len=";
    out += std::to_string(detail.req_len);
    // value 里实际存的摘要原文，以及读方期望的摘要；两者不同即语义不一致。
    out += " value_digest=";
    out += (detail.stored_digest_hex[0] != '\0' ? detail.stored_digest_hex : "-");
    out += " expect_digest=";
    out += (detail.expected_digest_hex[0] != '\0' ? detail.expected_digest_hex : "-");
  }
  return out;
}

/**
 * @brief 将读侧 [GC-VALUE-BAD] 与读方请求输入长度（in_len）拼成单行日志。
 *
 * `key` 本身已携带 `_b{idx}`，`FormatGcValueBadLog` 已打印写方 `req_len`，
 * 再补充读方 `in_len` 即可直接对比两侧长度。
 *
 * @param tag 数据类型标签（如 "kv" 或 "swa"）
 * @param key 对应的全局 cache key
 * @param detail CheckGcValue 输出的校验明细
 * @param in_len 读方请求 token_ids 长度
 * @return 格式化后的完整诊断日志行
 */
inline std::string FormatGcValueBadReadLog(const char* tag, const std::string& key, const GcValueCheckDetail& detail,
                                           size_t in_len) {
  std::string out = FormatGcValueBadLog(tag, key, detail);
  out += " in_len=" + std::to_string(in_len);
  return out;
}

}  // namespace ksana_llm
