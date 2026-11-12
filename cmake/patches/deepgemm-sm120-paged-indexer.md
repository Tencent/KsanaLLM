DeepGEMM SM120 V4.1 indexer pages
================================

Applies to vLLM DeepGEMM `e1f418c2a4f20818221f6b0e578b4c2f634d4c3f`.
The upstream files retain their original license.

Ksana V4.1 stores indexer FP8 values and FP32 scales in separate regions of
128-row (C2) or 256-row (C1) physical pages. The pinned SM120 paged MQA kernel
only accepts 64-row pages. Keep its 64-row math tile and 128-row scheduler split,
but distinguish the physical page size in the TMA descriptors and translate each
logical tile to its physical block-table entry and row offset. No KV repacking or
block-table expansion is needed. The 64-row V4 path and FP4 path are unchanged.

CMake applies the patch only within the PRO5000 dependency branch. Both the host
headers compiled into the bridge and the device headers used by DeepJIT come
from this patched source. No installed Python package upgrade is required.

Regression: `DeepSeekDeepGEMMWrapperTest.Sm120PagedV41MatchesReference` compares
weighted ReLU logits to an independent FP32 reference for pages 64/128/256,
noncontiguous page IDs, padded page strides, zero-length requests, next_n
1/2/7/8/9, and context lengths crossing physical page boundaries.
