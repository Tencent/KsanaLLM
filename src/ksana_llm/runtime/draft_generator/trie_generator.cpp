/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/runtime/draft_generator/trie_generator.h"

namespace ksana_llm {
Trie::Trie() {}

Trie::~Trie() { Prune(0); }

void Trie::Put(const std::vector<int>& tokens, const size_t begin, const size_t end) {
  Node* current_node = &root_;
  for (size_t i = begin; i < end; ++i) {
    const auto token = tokens[i];
    const auto& [node_it, is_new] = current_node->children.try_emplace(token, new Node);
    if (is_new) {
      ++node_num_;
    }
    ++(node_it->second->freq);
    current_node = node_it->second;
  }
}

void Trie::Search(const std::vector<int>& tokens, const size_t begin, const size_t end, const size_t max_result,
                  std::vector<int>& result, std::vector<size_t>& depth) {
  result.clear();
  depth.clear();
  if (max_result == 0) {
    return;
  }

  size_t match_begin = begin;
  do {
    const auto& matched_node = Match(tokens, match_begin, end);
    DfsSearch(matched_node, max_result, result, depth);
  } while (result.empty() && ++match_begin < end);
}

void Trie::DfsSearch(const Node* node, const size_t max_result, std::vector<int>& result,
                     std::vector<size_t>& depth_info) {
  if (node == nullptr) {
    return;
  }

  if (result.size() >= max_result) {
    return;
  }

  std::vector<decltype(node->children)::const_iterator> candidates;
  candidates.reserve(node->children.size());
  for (auto it = node->children.cbegin(); it != node->children.cend(); ++it) {
    candidates.emplace_back(it);
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a->second->freq > b->second->freq; });

  const size_t depth = depth_info.empty() ? 0 : depth_info.back() + 1;
  for (const auto& node_it : candidates) {
    result.emplace_back(node_it->first);
    depth_info.emplace_back(depth);
    DfsSearch(node_it->second, max_result, result, depth_info);
  }
}

Trie::Node* Trie::Match(const std::vector<int>& tokens, const size_t begin, const size_t end) {
  Node* node = &root_;
  for (size_t i = begin; i < end; ++i) {
    const auto it = node->children.find(tokens[i]);
    if (it == node->children.end()) {
      return nullptr;
    }
    node = it->second;
  }
  return node;
}

bool Trie::DfsDelete(Node* node, const size_t target_node_num) {
  if (target_node_num >= node_num_) {
    return false;
  }

  if (node->children.empty()) {
    delete node;
    --node_num_;
    return true;
  }

  std::vector<decltype(node->children)::const_iterator> sorted_children;
  sorted_children.reserve(node->children.size());
  for (auto it = node->children.cbegin(); it != node->children.cend(); ++it) {
    sorted_children.emplace_back(it);
  }
  std::sort(sorted_children.begin(), sorted_children.end(),
            [](const auto& a, const auto& b) { return a->second->freq < b->second->freq; });

  std::vector<int> delete_child;
  for (const auto& node_it : sorted_children) {
    const bool is_delete = DfsDelete(node_it->second, target_node_num);
    if (is_delete) {
      delete_child.emplace_back(node_it->first);
    }
  }

  for (const auto& token : delete_child) {
    node->children.erase(token);
  }

  if (node->children.empty() && node_num_ > target_node_num && node != &root_) {
    delete node;
    --node_num_;
    return true;
  }
  return false;
}

void Trie::Prune(const size_t max_nodes) { DfsDelete(&root_, max_nodes); }

void TrieGenerator::GenerateDraft(const std::vector<int>& input_tokens, int step, int suggested_draft_num,
                                  std::vector<int>& draft_tokens) {
  KLLM_CHECK(input_tokens.size() >= 1);
  const size_t usable_length = input_tokens.size() - 1 /* one generated_token */;
  size_t update_begin = 0;
  if (step > 1 && usable_length + kStepGenerateTokenNum > kMaxDepth) {
    update_begin = usable_length - kMaxDepth + kStepGenerateTokenNum;
  }

  // TODO(lijiajieli): avoid copy
  thread_local std::vector<int> tokens;
  KLLM_CHECK(input_tokens.size() >= update_begin);
  tokens.assign(input_tokens.begin() + update_begin, input_tokens.end());
  Update(tokens, update_begin, tokens.size());

  std::vector<size_t> depth_result;  // not use now
  Predict(tokens, 0, tokens.size(), suggested_draft_num, draft_tokens, depth_result);
}

void TrieGenerator::Update(const std::vector<int>& token, const size_t begin, const size_t end) {
  for (size_t i = begin; i < end; ++i) {
    trie_.Put(token, i, std::min(i + kMaxDepth, end));
  }
  trie_.Prune(kMaxTrieSize);
}

void TrieGenerator::Predict(const std::vector<int>& tokens, const size_t begin, const size_t end,
                            const size_t max_draft_length, std::vector<int>& result, std::vector<size_t>& depth) {
  const size_t kMaxMatchDepth = kMaxDepth - max_draft_length;
  const size_t serach_begin = end - begin > kMaxMatchDepth ? end - kMaxMatchDepth : begin;
  trie_.Search(tokens, serach_begin, end, max_draft_length, result, depth);

  // only support one possible draft now, need support custom mask
  for (size_t i = 0; i < depth.size(); ++i) {
    if (i != depth[i]) {
      depth.resize(i);
      break;
    }
  }
  result.resize(depth.size());
}

}  // namespace ksana_llm