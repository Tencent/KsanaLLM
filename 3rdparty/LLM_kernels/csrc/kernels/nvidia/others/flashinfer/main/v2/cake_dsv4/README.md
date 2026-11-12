# SM120 DSv4 Cake NVFP4 AOT subset

FlashInfer snapshot: `39576981260641279e81473799407d7d428325c7`.
Generated Cake schedules: `917e54848e82bcb5c39db366caf2ec1acfa27b48`.
Family identity: `9137a41af15f6411febb18aecc9d08948133df1b6988e90e09bddc2d781bcc22`.
Sources are vendored from these versions with local namespace/include integration.
Apache-2.0; see LICENSE.

The original H8/H16 decode and H16 prefill device sources remain vendored.
The framework also compiles the local H8 prefill extension in
`sm_120a/cake_sparse_mla_dsv4_nvfp4_prefill_h8_padding.cu`; declarations for other head
counts in the upstream ABI do not imply framework support.
No TVM-FFI or runtime FlashInfer Python JIT is required.

The adapter is in `sparse_mla_sm120/llm_sm120_cake_mla.*`. It preserves the
original QK/PV, P rounding, sink and log2 LSE conventions. It masks invalid
indices in shared caller-owned workspace, uses the Cake merge, and retains the
H8 planner/stage policy used by the framework. Cache writes use the existing
framework flash/paged/fused writers and the shared DSv4 NVFP4 codec; there is
no separate Cake append writer.

Each page stores B*352 data bytes followed by B*32 scale bytes, including four
padding bytes per scale row. NoPE 448 is packed E2M1 and RoPE 64 is BF16. Q is
BF16; NoPE QK is block-scaled FP4, RoPE QK is BF16, and PV uses FP8.
Model quality, performance and resource acceptance is separate from compiling
this source subset.
