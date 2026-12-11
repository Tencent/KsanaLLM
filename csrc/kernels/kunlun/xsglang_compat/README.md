# xsglang compatibility for the installed XTDK

The code in `3rdparty/xsglang` is unchanged from xsglang commit
`30f17e5c80b9dd81ec53f6d5beb25e164466ab38`; each source and header file has an
added XFA copyright notice, also available in
[`3rdparty/xsglang/NOTICE`](../../../../3rdparty/xsglang/NOTICE).

CMake selects the xsglang API generation from `XHPC_VERSION_DATE`, parsed from
the SDK's `_versions.txt`: versions below `71000000` use generation 706, and
versions at or above it use generation 710. It explicitly sets
`SGL_KLX_XHPC_710=0/1` for the C++ wrappers, device kernels, and host launcher,
and prints the selected generation during configuration. The installed SDK
reports `XHPC: 70601106`, so it uses 706 even though XTDK is based on Clang 15.

These adaptations are kept on the Ksana side:

- `xtdk_compat.h` maps the two `sdnn_rs_col_*_mode0` helpers to the installed
  XTDK 15 intrinsics. Inject it with `-include` when compiling the SDNN kernel.
- `sdnn_accumulation.patch` fixes multi-tile XB output accumulation on this
  toolchain. The original MAC_ACC path discarded earlier KV tiles: a topk=1024
  case had approximately 0.053 output error and LSE 3.48972 instead of the FP64
  reference 7.05067. Alternating output slots and explicit EW accumulation
  reduced the output error to approximately 1.5e-4. The existing
  `HybridCompressedTilesAccumulate` test covers this case.

The local kernel CMake rule applies the patch with `patch --fuzz=0` to
`build/csrc/kernels/xsglang/flash_mla_hybrid_attention_multistream_sdnn.xpu`
and compiles that generated file with the injected header. The vendored
source is never patched in place.
