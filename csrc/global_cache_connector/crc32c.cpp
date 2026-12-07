/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "global_cache_connector/crc32c.h"

#ifdef __ARM_FEATURE_CRC32
#  include <arm_acle.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ksana_llm {

// Castagnoli 反射多项式（CRC32C / iSCSI）。
static constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

struct Crc32cTables {
  uint32_t t[8][256]{};
};

// 编译期生成 slice-by-8 查表，避免运行期初始化竞态或手写魔数表。
static constexpr Crc32cTables MakeCrc32cTables() {
  Crc32cTables tbl{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) {
      c = (c & 1u) != 0 ? ((c >> 1) ^ kCrc32cPoly) : (c >> 1);
    }
    tbl.t[0][i] = c;
  }
  for (int slice = 1; slice < 8; ++slice) {
    for (uint32_t i = 0; i < 256; ++i) {
      tbl.t[slice][i] = (tbl.t[slice - 1][i] >> 8) ^ tbl.t[0][tbl.t[slice - 1][i] & 0xFFu];
    }
  }
  return tbl;
}

static constexpr Crc32cTables kCrc32cTables = MakeCrc32cTables();

#if defined(__x86_64__) || defined(_M_X64)
// 3 路并行单段长度（8KB）：3 段共 24KB 可常驻 L1D 缓存，且分块边界仅需少量 GF(2) 移位合并。
static constexpr size_t kCrc32cChunkBytes = 8192;

struct Crc32cGf2Matrix {
  uint32_t m[32]{};
};

struct Crc32cByteLookupMat {
  uint32_t t[4][256]{};
};

// 编译期 GF(2) 矩阵乘向量：将 32 位 CRC 乘以状态转移矩阵。
static constexpr uint32_t Gf2MatrixTimes(const uint32_t* mat, uint32_t vec) {
  uint32_t sum = 0;
  for (int bit = 0; bit < 32; ++bit) {
    if ((vec & (1u << bit)) != 0) {
      sum ^= mat[bit];
    }
  }
  return sum;
}

// 编译期 GF(2) 矩阵平方：square = mat * mat。
static constexpr void Gf2MatrixSquare(uint32_t* square, const uint32_t* mat) {
  for (int n = 0; n < 32; ++n) {
    square[n] = Gf2MatrixTimes(mat, mat[n]);
  }
}

// 编译期构造将 CRC 推后 len_bytes 个零字节的 32x32 GF(2) 矩阵，并展开为 4x256 字节查表。
static constexpr Crc32cByteLookupMat MakeCrc32cCombineMat(size_t len_bytes) {
  Crc32cGf2Matrix cur{};
  cur.m[0] = kCrc32cPoly;
  uint32_t row = 1;
  for (int n = 1; n < 32; ++n) {
    cur.m[n] = row;
    row <<= 1;
  }
  // 连续三次平方把「1 bit 零扩展矩阵」升到「1 byte (8 bits) 零扩展矩阵」。
  uint32_t tmp1[32]{};
  uint32_t tmp2[32]{};
  Gf2MatrixSquare(tmp1, cur.m);
  Gf2MatrixSquare(tmp2, tmp1);
  Gf2MatrixSquare(cur.m, tmp2);

  uint32_t acc[32]{};
  for (int n = 0; n < 32; ++n) {
    acc[n] = (1u << n);
  }
  size_t k = len_bytes;
  while (k > 0) {
    if ((k & 1u) != 0) {
      uint32_t next[32]{};
      for (int n = 0; n < 32; ++n) {
        next[n] = Gf2MatrixTimes(cur.m, acc[n]);
      }
      for (int n = 0; n < 32; ++n) {
        acc[n] = next[n];
      }
    }
    k >>= 1;
    if (k > 0) {
      uint32_t sq[32]{};
      Gf2MatrixSquare(sq, cur.m);
      for (int n = 0; n < 32; ++n) {
        cur.m[n] = sq[n];
      }
    }
  }

  Crc32cByteLookupMat bm{};
  for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
    for (uint32_t val = 0; val < 256; ++val) {
      uint32_t s = 0;
      for (int bit = 0; bit < 8; ++bit) {
        if (((val >> bit) & 1u) != 0) {
          s ^= acc[byte_idx * 8 + bit];
        }
      }
      bm.t[byte_idx][val] = s;
    }
  }
  return bm;
}

static constexpr Crc32cByteLookupMat kCombineMat1Chunk = MakeCrc32cCombineMat(kCrc32cChunkBytes);
static constexpr Crc32cByteLookupMat kCombineMat2Chunks = MakeCrc32cCombineMat(kCrc32cChunkBytes * 2);

// 按 4 字节查表应用 GF(2) 移位矩阵（仅 4 次查表 + 3 次异或）。
static inline uint32_t ApplyCombineMat(const Crc32cByteLookupMat& bm, uint32_t v) {
  return bm.t[0][v & 0xFFu] ^ bm.t[1][(v >> 8) & 0xFFu] ^ bm.t[2][(v >> 16) & 0xFFu] ^
         bm.t[3][(v >> 24) & 0xFFu];
}

// 单路 SSE4.2 硬件 CRC32C（用于小块尾部收尾及等价性基准对照）。
__attribute__((target("sse4.2"))) static uint32_t Crc32cSse42SingleWay(const void* data, size_t len,
                                                                        uint32_t init_crc) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = init_crc ^ 0xFFFFFFFFu;
  while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0) {
    crc = __builtin_ia32_crc32qi(crc, *p++);
    --len;
  }
  uint64_t crc64 = crc;
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    crc64 = __builtin_ia32_crc32di(crc64, v);
    p += 8;
    len -= 8;
  }
  crc = static_cast<uint32_t>(crc64);
  while (len > 0) {
    crc = __builtin_ia32_crc32qi(crc, *p++);
    --len;
  }
  return crc ^ 0xFFFFFFFFu;
}

// 单线程 3 路指令级并行（ILP）SSE4.2 CRC32C：同循环内 3 个独立累加器并发发射 crc32q，
// 每 24KB（3 * 8KB）通过编译期 GF(2) 查表矩阵精确合并，结果与单路逐字节等价。
__attribute__((target("sse4.2"))) static uint32_t Crc32cSse42ThreeWay(const void* data, size_t len,
                                                                      uint32_t init_crc) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = init_crc ^ 0xFFFFFFFFu;
  while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0) {
    crc = __builtin_ia32_crc32qi(crc, *p++);
    --len;
  }
  while (len >= kCrc32cChunkBytes * 3) {
    uint64_t c0 = crc;
    uint64_t c1 = 0;
    uint64_t c2 = 0;
    const uint8_t* p0 = p;
    const uint8_t* p1 = p + kCrc32cChunkBytes;
    const uint8_t* p2 = p + kCrc32cChunkBytes * 2;
    for (size_t i = 0; i < kCrc32cChunkBytes / 8; ++i) {
      uint64_t v0 = 0;
      uint64_t v1 = 0;
      uint64_t v2 = 0;
      std::memcpy(&v0, p0 + i * 8, sizeof(v0));
      std::memcpy(&v1, p1 + i * 8, sizeof(v1));
      std::memcpy(&v2, p2 + i * 8, sizeof(v2));
      c0 = __builtin_ia32_crc32di(c0, v0);
      c1 = __builtin_ia32_crc32di(c1, v1);
      c2 = __builtin_ia32_crc32di(c2, v2);
    }
    crc = ApplyCombineMat(kCombineMat2Chunks, static_cast<uint32_t>(c0)) ^
          ApplyCombineMat(kCombineMat1Chunk, static_cast<uint32_t>(c1)) ^ static_cast<uint32_t>(c2);
    p += kCrc32cChunkBytes * 3;
    len -= kCrc32cChunkBytes * 3;
  }
  uint64_t crc64 = crc;
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    crc64 = __builtin_ia32_crc32di(crc64, v);
    p += 8;
    len -= 8;
  }
  crc = static_cast<uint32_t>(crc64);
  while (len > 0) {
    crc = __builtin_ia32_crc32qi(crc, *p++);
    --len;
  }
  return crc ^ 0xFFFFFFFFu;
}
#endif

#ifdef __ARM_FEATURE_CRC32
// ARMv8 硬件 CRC32C 指令路径：按 8 字节对齐后主循环走 __crc32cd。
static uint32_t Crc32cArm(const void* data, size_t len, uint32_t init_crc) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = init_crc ^ 0xFFFFFFFFu;
  while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0) {
    crc = __crc32cb(crc, *p++);
    --len;
  }
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    crc = __crc32cd(crc, v);
    p += 8;
    len -= 8;
  }
  while (len > 0) {
    crc = __crc32cb(crc, *p++);
    --len;
  }
  return crc ^ 0xFFFFFFFFu;
}
#endif

// 首次调用通过 CPUID 探测 SSE4.2（或编译期 ARM 宏）并缓存结果，热路径无重复探测开销。
bool Crc32cHasHardwareSupport() {
#if defined(__x86_64__) || defined(_M_X64)
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("sse4.2") > 0;
  }();
  return supported;
#elif defined(__ARM_FEATURE_CRC32)
  return true;
#else
  return false;
#endif
}

// 纯软件 slice-by-8：先把指针按 8 字节对齐，再用 8 张表一次吞掉 8 字节，最后逐字节收尾。
uint32_t Crc32cSoftware(const void* data, size_t len, uint32_t init_crc) {
  if (data == nullptr || len == 0) {
    return init_crc;
  }
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = init_crc ^ 0xFFFFFFFFu;
  while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0) {
    crc = (crc >> 8) ^ kCrc32cTables.t[0][(crc ^ *p++) & 0xFFu];
    --len;
  }
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    const uint32_t lo = static_cast<uint32_t>(v) ^ crc;
    const uint32_t hi = static_cast<uint32_t>(v >> 32);
    crc = kCrc32cTables.t[7][lo & 0xFFu] ^ kCrc32cTables.t[6][(lo >> 8) & 0xFFu] ^
          kCrc32cTables.t[5][(lo >> 16) & 0xFFu] ^ kCrc32cTables.t[4][(lo >> 24) & 0xFFu] ^
          kCrc32cTables.t[3][hi & 0xFFu] ^ kCrc32cTables.t[2][(hi >> 8) & 0xFFu] ^
          kCrc32cTables.t[1][(hi >> 16) & 0xFFu] ^ kCrc32cTables.t[0][(hi >> 24) & 0xFFu];
    p += 8;
    len -= 8;
  }
  while (len > 0) {
    crc = (crc >> 8) ^ kCrc32cTables.t[0][(crc ^ *p++) & 0xFFu];
    --len;
  }
  return crc ^ 0xFFFFFFFFu;
}

// 单路硬件实现入口：供单测与 3 路结果做逐字节等价对照及性能基线比对。
uint32_t Crc32cSingleWay(const void* data, size_t len, uint32_t init_crc) {
  if (data == nullptr || len == 0) {
    return init_crc;
  }
#if defined(__x86_64__) || defined(_M_X64)
  if (Crc32cHasHardwareSupport()) {
    return Crc32cSse42SingleWay(data, len, init_crc);
  }
#elif defined(__ARM_FEATURE_CRC32)
  return Crc32cArm(data, len, init_crc);
#endif
  return Crc32cSoftware(data, len, init_crc);
}

// 统一入口：空指针或零长度直接返回 init_crc；命中硬件支持时走 3 路并行路径，否则回落软件路径。
uint32_t Crc32c(const void* data, size_t len, uint32_t init_crc) {
  if (data == nullptr || len == 0) {
    return init_crc;
  }
#if defined(__x86_64__) || defined(_M_X64)
  if (Crc32cHasHardwareSupport()) {
    return Crc32cSse42ThreeWay(data, len, init_crc);
  }
#elif defined(__ARM_FEATURE_CRC32)
  return Crc32cArm(data, len, init_crc);
#endif
  return Crc32cSoftware(data, len, init_crc);
}

}  // namespace ksana_llm
