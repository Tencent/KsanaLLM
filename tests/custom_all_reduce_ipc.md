<!-- Copyright 2026 Tencent Inc. All rights reserved. -->
# Custom AllReduce IPC regression

`custom_all_reduce_ipc_test` is an opt-in integration entry that launches four independent processes from the already-built
`custom_all_reduce_sum_layer_test` executable. Each worker exercises FP32, FP16 and BF16, size-selected and
legacy dispatch, IPC capacity exchange, boundary rejection and a smaller initialized message capacity.

The default `KSANA_ENABLE_FOUR_GPU_INTEGRATION_TESTS=OFF` configuration does not compile the four-rank
worker or register this CTest entry. The normal two-GPU CI runs the capacity/serialization tests and
CPU-only launcher tests without requiring four devices. It does not depend on a four-GPU test being skipped.

The dedicated integration job needs four visible CUDA devices with P2P custom/TRT AllReduce support. It respects
`CUDA_VISIBLE_DEVICES`; it does not acquire devices outside the job allocation. Missing resources return
code 77 and are reported by CTest as skipped, never as a passed four-rank regression.

Enable this only in a separate build directory allocated four supported devices, using the predefined
toolchain and project options. For the H20 integration environment:

```bash
DISABLE_GENERATE_TRITON_KERNEL=1 cmake -S . -B build-gpu4 \
  -DSM=90a -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON -DWITH_STANDALONE_TEST=ON \
  -DWITH_VLLM_FLASH_ATTN=ON -DKSANA_USE_EXISTING_SUBMODULES_ONLY=ON \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DKSANA_ENABLE_FOUR_GPU_INTEGRATION_TESTS=ON
cmake --build build-gpu4 --parallel 16 --target custom_all_reduce_sum_layer_test
```

Run the integration regression after building that target:

```bash
PYTHONPATH=/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
SKIP_TEST_IF_MODEL_NOT_FOUND=1 SKIP_TEST_IF_INVALID_TRITON_VERSION=1 \
ctest --test-dir build-gpu4 -R '^custom_all_reduce_ipc_test$' --output-on-failure
```

CTest runs this case serially. The coordinator stores each rank's stdout, application log and coverage
under a unique directory in the selected build's `log/custom_all_reduce_ipc`; worker application logs use its `log/`
subdirectory. A failed assertion publishes an abort
marker before CUDA-owned locals unwind; the coordinator terminates remaining workers on that marker,
nonzero exit, missing test result, timeout or interruption. Coverage prefixes are distinct per rank.

The CPU-only coordinator tests require neither a C++ rebuild nor GPU allocation:

```bash
python tests/test_custom_all_reduce_ipc_launcher.py -v
```

The direct `RankWorker` GTest is available only in an integration-enabled binary. New launchers use
`KSANA_CUSTOM_ALL_REDUCE_TEST_RANK` and `KSANA_CUSTOM_ALL_REDUCE_TEST_DIR`; legacy environment names remain accepted.
The standard two-GPU CI must keep the integration option off. A dedicated job may select the `gpu4`
label only when it actually allocates four supported devices and must inspect the skipped count
explicitly when declaring IPC coverage. Engram's real TP4 service validation is also external to the
default two-GPU unit-test suite; no four-GPU Engram unit test is added.
