/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "cache_manager/batch_shared/batch_shared_manager.h"

namespace ksana_llm {

// BatchSharedTrie公有方法实现
BatchSharedTrie::BatchSharedTrie() { root_ = new BatchSharedNode(-1, -1, /*valid*/ false); }

BatchSharedTrie::~BatchSharedTrie() {
  Clear();
  delete root_;
}

void BatchSharedTrie::Clear() {
  for (const auto& [_, child] : root_->children) {
    DeleteNode(child);
  }
  root_->children.clear();
}

void BatchSharedTrie::Insert(const BatchSharedInput& input, BatchSharedOutput& output) {
  BatchSharedNode* current = root_;

  for (int i = 0; i < input.end; i++) {
    const int value = input.tokens[i];

    if (auto iter = current->children.find(value); iter == current->children.end()) {
      auto new_child = new BatchSharedNode(value, input.id, /*valid*/ i >= input.start);
      current->children.emplace(value, new_child);
      current = new_child;
    } else {
      current = iter->second;
      if (i >= input.start) {
        if (!current->valid) {
          // This token can now be shared (after prefix cache)
          current->id = input.id;
          current->valid = true;
        } else if (i + 1 < input.end) {
          // Ensure at least one token remains
          output.shared_ids.push_back(current->id);
        }
      }
    }
  }
}

// BatchSharedTrie私有方法实现
void BatchSharedTrie::DeleteNode(BatchSharedNode* node) {
  if (!node) {
    return;
  }
  for (const auto& [_, child] : node->children) {
    DeleteNode(child);
  }
  delete node;
}

}  // namespace ksana_llm
