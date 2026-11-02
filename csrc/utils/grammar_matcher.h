/* Copyright 2025 Tencent Inc.  All rights reserved.
Ref:
https://github.com/mlc-ai/xgrammar/blob/v0.2.8/include/xgrammar/matcher.h

==============================================================================*/
#pragma once

#include <memory>

#include "xgrammar/xgrammar.h"

namespace ksana_llm {

using CompiledGrammar = xgrammar::CompiledGrammar;

// 语法匹配器抽象基类，用于在文本生成过程中约束token选择，确保输出符合语法规则
class GrammarMatcherWrapper {
 public:
  explicit GrammarMatcherWrapper(std::shared_ptr<CompiledGrammar> compiled_grammar)
      : compiled_grammar_(compiled_grammar) {}
  virtual ~GrammarMatcherWrapper() = default;

  GrammarMatcherWrapper(const GrammarMatcherWrapper&) = delete;
  GrammarMatcherWrapper& operator=(const GrammarMatcherWrapper&) = delete;

  GrammarMatcherWrapper(GrammarMatcherWrapper&&) = delete;
  GrammarMatcherWrapper& operator=(GrammarMatcherWrapper&&) = delete;

  // Pure virtual methods that must be implemented by derived classes
  // A caller-owned single int32 mask row. Null data throws std::invalid_argument;
  // XGrammar requires batch_index=0 for this 1D storage.
  virtual bool FillNextTokenBitmask(void* bitmask_data, int batch_index = 0) = 0;
  virtual bool AcceptToken(int token_id) = 0;
  virtual void Rollback(int rollback_token_num) = 0;
  virtual void Reset() = 0;
  virtual bool IsTerminated() const = 0;
  virtual bool IsCompleted() const = 0;
  virtual bool IsInitialized() const = 0;

  // Create the CPU XGrammar matcher.
  static std::shared_ptr<GrammarMatcherWrapper> Create(std::shared_ptr<CompiledGrammar> compiled_grammar);

 protected:
  std::shared_ptr<CompiledGrammar> compiled_grammar_;
};

}  // namespace ksana_llm
