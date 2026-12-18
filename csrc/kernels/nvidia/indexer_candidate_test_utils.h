/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

namespace ksana_llm {

// CMake fixes this policy when it configures the test target.
inline constexpr bool IndexerCandidateArtifactsOptionalForTest() {
#ifdef KSANA_REQUIRE_INDEXER_CANDIDATE_ARTIFACTS
  return false;
#else
  return true;
#endif
}

}  // namespace ksana_llm
