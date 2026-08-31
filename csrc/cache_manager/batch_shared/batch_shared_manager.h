/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace ksana_llm {

struct BatchSharedNode {
  const int value;                                     // 节点值
  int64_t id;                                          // 节点id
  bool valid;                                          // 节点是否可被共享
  std::unordered_map<int, BatchSharedNode*> children;  // 子节点映射

  BatchSharedNode(const int value, const int64_t id, const bool valid) : value(value), id(id), valid(valid) {}
};

// 输入数据结构体
struct BatchSharedInput {
  const std::vector<int>& tokens;  // 要插入的序列
  const int64_t id;                // 序列对应的id
  const int start;                 // 记录可以开始共享的位置（闭）
  const int end;                   // 记录序列的结束位置（开）

  BatchSharedInput(const std::vector<int>& tokens, const int64_t id, const int start, const int end)
      : tokens(tokens), id(id), start(start), end(end) {}
};

struct BatchSharedOutput {
  std::vector<int64_t> shared_ids;  // 共享的req_id
};

class BatchSharedTrie {
 public:
  BatchSharedTrie();
  ~BatchSharedTrie();

  void Insert(const BatchSharedInput& input, BatchSharedOutput& output);

  void Clear();

 private:
  void DeleteNode(BatchSharedNode* node);

  BatchSharedNode* root_;
};

}  // namespace ksana_llm
