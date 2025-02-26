/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/runtime/draft_generator/demo_generator.h"

namespace ksana_llm {
void Trie::Update(const std::vector<int>::iterator &begin, const std::vector<int>::iterator &end) {
  for (auto it = begin; it != end - 1; ++it) {
    dummy_decision_[*it] = *(it + 1);
  }
}

void Trie::Generate(const int input_tokens, std::vector<int> &draft_tokens) {
  draft_tokens.clear();
  const auto draft_token_it = dummy_decision_.find(input_tokens);
  if (draft_token_it != dummy_decision_.end()) {
    draft_tokens.emplace_back(draft_token_it->second);
  }
}

void DemoGenerator::GenerateDraft(InferRequest &req) {
  trie_.Update(req.forwarding_tokens.begin(), req.forwarding_tokens.end() - req.forwarding_tokens_draft_num);
  trie_.Generate(req.generated_token, req.draft_tokens);
}

}  // namespace ksana_llm