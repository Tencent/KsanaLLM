/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <vector>

#include "ksana_llm/runtime/draft_generator/draft_generator_interface.h"

namespace ksana_llm {

class Trie {
  struct Node {
    size_t freq = 0;
    std::unordered_map<int, Node*> children;
  };

 public:
  Trie();
  ~Trie();
  void Put(const std::vector<int>& tokens, const size_t begin, const size_t end);
  void Search(const std::vector<int>& tokens, const size_t begin, const size_t end, const size_t max_result,
              std::vector<int>& result, std::vector<size_t>& depth);
  void Prune(const size_t max_nodes);

 private:
  void DfsSearch(const Node* node, const size_t max_result, std::vector<int>& result, std::vector<size_t>& depth_info);
  Node* Match(const std::vector<int>& tokens, const size_t begin, const size_t end);
  bool DfsDelete(Node* node, const size_t target_node_num);

 private:
  Node root_;
  size_t node_num_ = 0;
};

class TrieGenerator : public DraftGeneratorInterface {
 public:
  TrieGenerator() {}
  ~TrieGenerator() {}

  void GenerateDraft(const std::vector<int>& input_tokens, int step, int suggested_draft_num,
                     std::vector<int>& draft_tokens) override;

 private:
  void Update(const std::vector<int>& token, const size_t begin, const size_t end);

  void Predict(const std::vector<int>& tokens, const size_t begin, const size_t end, const size_t max_draft_length,
               std::vector<int>& result, std::vector<size_t>& depth);

 private:
  Trie trie_;
  static constexpr size_t kMaxTrieSize = 1 << 18;
  static constexpr size_t kMaxDepth = 8;
};
}  // namespace ksana_llm