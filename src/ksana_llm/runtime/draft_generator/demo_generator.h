/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/runtime/draft_generator/draft_generator_interface.h"

namespace ksana_llm {

class Trie {
 public:
  Trie() {}
  void Update(const std::vector<int>::iterator &begin, const std::vector<int>::iterator &end);
  void Generate(const int input_token, std::vector<int> &draft_tokens);

 private:
  std::unordered_map<int, int> dummy_decision_;
};

class DemoGenerator : public DraftGeneratorInterface {
 public:
  DemoGenerator() {}
  ~DemoGenerator() {}
  void GenerateDraft(InferRequest &req) override;

 private:
  Trie trie_;  // TODO(lijiajieli): demo, will be supported soon
};
}  // namespace ksana_llm