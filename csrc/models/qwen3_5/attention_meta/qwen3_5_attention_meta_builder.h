/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/attention_meta/flash_attention_meta_builder.h"
#include "models/base/attention_meta/paged_attention_meta_builder.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"

namespace ksana_llm {

// Qwen3.5/3.6 GDN flash builder：标准 flash 构建（FA 层）+ GDN prefill 元数据
// （slot / cu_seqlens / 清零 / prefill kernel 元数据，一次构建全层复用）。
// decode/spec 元数据在 Qwen35PagedAttentionMetaBuilder（PrepareDecode 路径）。
class Qwen35FlashAttentionMetaBuilder : public StandardFlashAttentionMetaBuilder {
 public:
  explicit Qwen35FlashAttentionMetaBuilder(const AttentionBuilderConfig& config)
      : StandardFlashAttentionMetaBuilder(config) {}

  void Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta, size_t dp_total_prefix_len) override;

 private:
  // prefill slot 绑定 / cu_seqlens / 清零 + H2D。
  void PrepareGdnPrefillMeta(Qwen35FlashAttentionMeta& meta, Qwen35SharedAttentionMeta& shared);

  // prefill chunk/conv varlen 元数据（指纹缓存，命中跳过 H2D）。
  // CUDA 使用 GdnPrefillMetaDevBuf 惰性缓冲，DCU 使用 INT64 AITER 元数据；昆仑不走此路径。
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  void PreparePrefillKernelMeta(Qwen35FlashAttentionMeta& meta, Qwen35SharedAttentionMeta& shared);
#endif
};

// Qwen3.5/3.6 GDN paged builder：标准 paged 构建 + GDN decode 元数据
// （decode slot 追加 / spec-decode 行，逐 page_meta bucket 累积进 shared meta）。
// 与 K3 同构：prefill 侧在 flash builder，decode 侧在 paged builder。
class Qwen35PagedAttentionMetaBuilder : public StandardPagedAttentionMetaBuilder {
 public:
  explicit Qwen35PagedAttentionMetaBuilder(const AttentionBuilderConfig& config)
      : StandardPagedAttentionMetaBuilder(config) {}

  void Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) override;

 private:
  // 本 bucket decode 请求的 slot / spec 元数据追加 + H2D。
  void PrepareGdnDecodeMeta(PagedAttentionMeta& meta, Qwen35SharedAttentionMeta& shared);
};

}  // namespace ksana_llm
