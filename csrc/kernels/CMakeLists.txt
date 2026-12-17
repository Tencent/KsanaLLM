# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================
cmake_minimum_required(VERSION 3.13)

set(nvidia_kernels_LIBS "")
set(nvidia_kernels_SRCS "")

if(WITH_CUDA)
  add_subdirectory(nvidia)

  file(GLOB_RECURSE nvidia_kernels_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/kernels/nvidia/*.cpp)
  list(FILTER nvidia_kernels_SRCS EXCLUDE REGEX ".*test.cpp")
  list(APPEND nvidia_kernels_SRCS ${PROJECT_SOURCE_DIR}/csrc/multimodal/vision_kernel_wrapper.cpp)

  list(APPEND nvidia_kernels_LIBS -lcudart llm_kernels_nvidia_kernel_paged_attention
    llm_kernels_nvidia_kernel_embedding llm_kernels_nvidia_kernel_tokenweave
    llm_kernels_nvidia_kernel_layernorm llm_kernels_nvidia_kernel_gemm_wrapper llm_kernels_nvidia_kernel_vision
    llm_kernels_nvidia_kernel_add llm_kernels_nvidia_kernel_add_mul llm_kernels_nvidia_kernel_activation
    llm_kernels_nvidia_kernel_assemble_tokens_hidden llm_kernels_nvidia_kernel_cast
    llm_kernels_nvidia_kernel_concat llm_kernels_nvidia_kernel_identity
    llm_kernels_nvidia_kernel_rotary_embedding llm_kernels_nvidia_kernel_all_reduce
    llm_kernels_nvidia_kernel_all_gather
    llm_kernels_nvidia_kernel_permute llm_kernels_nvidia_kernel_alibi
    llm_kernels_nvidia_kernel_samplers llm_kernels_nvidia_kernel_asymmetric_gemm
    llm_kernels_nvidia_kernel_gptq_marlin llm_kernels_nvidia_kernel_weight_only_batched_gemv
    llm_kernels_nvidia_kernel_mixture_of_experts llm_kernels_nvidia_kernel_moe_utils
    llm_kernels_nvidia_kernel_blockwise_gemm llm_kernels_nvidia_utils
    llm_kernels_nvidia_kernel_flash_mla llm_kernels_nvidia_kernel_expand
    llm_kernels_nvidia_kernel_flash_sparse_mla llm_kernels_nvidia_kernel_flashinfer_sparse_mla_v2 llm_kernels_nvidia_kernel_gather
    llm_kernels_nvidia_kernel_grouped_topk llm_kernels_nvidia_kernel_vllm_topk_softplus_sqrt
    llm_kernels_nvidia_kernel_sglang_topk_softplus_sqrt llm_kernels_nvidia_kernel_machete
    llm_kernels_nvidia_kernel_moe_wna16 llm_kernels_nvidia_kernel_dequant llm_kernels_nvidia_kernel_dequant_fp4
    llm_kernels_nvidia_kernel_marlin_moe llm_kernels_nvidia_kernel_trt_all_reduce
    llm_kernels_nvidia_kernel_quant_fp8 llm_kernels_nvidia_kernel_fused_add_norm
    llm_kernels_nvidia_kernel_split llm_kernels_nvidia_kernel_sglang_elementwise
    llm_kernels_nvidia_kernel_sglang_deepseek_v32 llm_kernels_nvidia_kernel_sglang_deepseek_v4
    llm_kernels_nvidia_kernel_sglang_deepseek_v41 llm_kernels_nvidia_kernel_sglang_dsa
    llm_kernels_nvidia_kernel_sglang_kimi_k3 llm_kernels_nvidia_kernel_sglang_topk
    llm_kernels_nvidia_kernel_vllm_deepseek_v4 llm_kernels_nvidia_kernel_mhc
    llm_kernels_nvidia_kernel_adjust_mem llm_kernels_nvidia_kernel_gemm
    llm_kernels_nvidia_kernel_moe_cutlass_moe llm_kernels_nvidia_kernel_moe_expert_map
    llm_kernels_nvidia_kernel_moe_per_tensor_quant_by_scale llm_kernels_nvidia_kernel_attention_meta
    llm_kernels_nvidia_kernel_dspark
    llm_kernels_nvidia_kernel_flashinfer_attention
    llm_kernels_nvidia_kernel_sglang_marlin_moe_wna16
    llm_kernels_nvidia_kernel_qknorm_rope
    llm_kernels_nvidia_kernel_sglang_route_radix
    llm_kernels_nvidia_kernel_vllm_single_group_topk
    llm_kernels_nvidia_kernel_hpc_attention
    llm_kernels_nvidia_kernel_hpc_moe
    llm_kernels_nvidia_kernel_sglang_qwen4_exp_hc_combine
    llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple
    llm_kernels_nvidia_kernel_sglang_qwen4_exp_qsa
    llm_kernels_nvidia_kernel_sglang_qwen4_exp_ple
    llm_kernels_nvidia_kernel_qsa_aux llm_kernels_nvidia_kernel_bmm_fp8_prequant
    llm_kernels_nvidia_kernel_fp8_to_mxfp4_quant
    llm_kernels_nvidia_kernel_humming_wfp4afp8_decode_moe)

  if(TARGET llm_kernels_nvidia_kernel_humming)
    list(APPEND nvidia_kernels_LIBS llm_kernels_nvidia_kernel_humming)
  endif()
  if(HAS_SM120 OR HAS_SM120A)
    list(APPEND nvidia_kernels_LIBS llm_kernels_nvidia_kernel_humming_fp4_moe_ops)
    list(APPEND nvidia_kernels_LIBS llm_kernels_nvidia_kernel_dsv4_sparse_idx)
  endif()
endif()


message(STATUS "nvidia_kernels_SRCS: ${nvidia_kernels_SRCS}")

set(ascend_kernels_LIBS "")
set(ascend_kernels_SRCS "")
set(ascend_kernels_test_SRCS "")

if(WITH_ACL)
  file(GLOB_RECURSE ascend_kernels_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/kernels/ascend/*.cpp)
  list(FILTER ascend_kernels_SRCS EXCLUDE REGEX ".*test.cpp")
  list(APPEND ascend_kernels_LIBS ${ACL_SHARED_LIBS} atb_plugin_operations)

  file(GLOB_RECURSE ascend_kernels_test_SRCS ${PROJECT_SOURCE_DIR}/csrc/kernels/ascend/*test.cpp)
endif()

message(STATUS "ascend_kernels_SRCS: ${ascend_kernels_SRCS}")

set(zixiao_kernels_LIBS "")
set(zixiao_kernels_SRCS "")
set(zixiao_kernels_test_SRCS "")

if(WITH_TOPS)
  file(GLOB_RECURSE zixiao_kernels_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/kernels/zixiao/*.cpp)
  list(FILTER zixiao_kernels_SRCS EXCLUDE REGEX ".*test.cpp")
endif()

# NOTE(fangtang, kunlun-adapt): Kunlun XPU kernels.
# Three compilation paths:
#   1. *.cpp (excluding *_launcher.cpp) → g++ (normal C++ wrappers)
#   2. *.xpu → xpu-clang --xpu-arch=xpu3 (device kernels)
#   3. *_launcher.cpp → xpu-clang -x xpu --xpu-host-only (host launch with <<<>>>)
set(kunlun_kernels_LIBS "")
set(kunlun_kernels_SRCS "")
set(kunlun_kernels_test_SRCS "")
set(kunlun_xpu_OBJS "")

if(WITH_KUNLUN)
  # XHPC's SDK version selects the API generation, independently of the XTDK
  # compiler version. Legacy date-style versions also use the bundled 706 API.
  # Vendored headers (e.g. xfa_dtype_map.h) test SGL_KLX_XHPC_710 before
  # including klx_xhpc_compat.h. Define it explicitly on all compile paths
  # to avoid include-order-dependent fallback and -Wundef warnings.
  if(XHPC_VERSION_DATE GREATER_EQUAL 71000000)
    set(_xsglang_xhpc_generation 710)
    set(_xsglang_xhpc_710 1)
  else()
    set(_xsglang_xhpc_generation 706)
    set(_xsglang_xhpc_710 0)
  endif()
  message(STATUS "Kunlun: xsglang XHPC generation=${_xsglang_xhpc_generation} "
    "(XHPC_VERSION_DATE=${XHPC_VERSION_DATE}, SGL_KLX_XHPC_710=${_xsglang_xhpc_710})")

  set(_xsglang_root "${PROJECT_SOURCE_DIR}/3rdparty/xsglang/sgl-kernel")
  set(_xsglang_include "${_xsglang_root}/include")
  set(_xsglang_kernel_dir "${_xsglang_root}/csrc/custom_op/kernel/flash_attention")
  set(_xsglang_launcher
    "${_xsglang_root}/csrc/custom_op/wrapper/flash_attention/hybrid_attention_multistream_xpu3.cpp")
  set(_xsglang_compat_dir "${PROJECT_SOURCE_DIR}/csrc/kernels/kunlun/xsglang_compat")
  file(GLOB_RECURSE _xsglang_headers CONFIGURE_DEPENDS "${_xsglang_include}/*.h")

  # --- 1. 普通 .cpp wrapper (g++ 编译) ---
  # CONFIGURE_DEPENDS：cmake 之后新增的 cpp 也会重新扫描进库（同 cache_manager）。
  file(GLOB_RECURSE kunlun_kernels_SRCS CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/csrc/kernels/kunlun/*.cpp)
  list(FILTER kunlun_kernels_SRCS EXCLUDE REGEX ".*test.cpp")
  list(FILTER kunlun_kernels_SRCS EXCLUDE REGEX ".*_launcher\\.cpp")
  # Standalone smoke binaries have their own main(); keep them out of libkernels.a
  # or gtest executables (kunlun_layer_test) never reach gtest_main.
  list(FILTER kunlun_kernels_SRCS EXCLUDE REGEX ".*_smoke\\.cpp")
  # Untracked leftover shims (e.g. add_one_wrapper_shim.cpp) duplicate
  # XpuAddOneI32/I64 already defined in basic_kernel_wrapper.cpp.
  list(FILTER kunlun_kernels_SRCS EXCLUDE REGEX ".*_shim\\.cpp")

  # --- 2. .xpu device kernel (xpu-clang) ---
  if(DEFINED ENV{XTDK_DIR} AND EXISTS "$ENV{XTDK_DIR}/bin/clang")
    set(XPU_CLANG "$ENV{XTDK_DIR}/bin/clang")
    message(STATUS "Kunlun: XPU_CLANG = ${XPU_CLANG}")

    file(GLOB kunlun_xpu_SRCS CONFIGURE_DEPENDS
      ${PROJECT_SOURCE_DIR}/csrc/kernels/kunlun/*.xpu)
    file(GLOB_RECURSE kunlun_xpu_HDRS CONFIGURE_DEPENDS
      ${PROJECT_SOURCE_DIR}/csrc/kernels/kunlun/*.h)

    # Keep the upstream SDNN source intact; apply the installed XTDK's
    # accumulation fix to a generated copy, with no fuzzy patch matching.
    find_program(_KUNLUN_PATCH_EXECUTABLE NAMES patch)
    if(NOT _KUNLUN_PATCH_EXECUTABLE)
      message(FATAL_ERROR "Kunlun hybrid attention requires the patch executable")
    endif()
    set(_xsglang_sdnn "${CMAKE_CURRENT_BINARY_DIR}/xsglang/flash_mla_hybrid_attention_multistream_sdnn.xpu")
    add_custom_command(OUTPUT "${_xsglang_sdnn}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/xsglang"
      COMMAND ${CMAKE_COMMAND} -E remove -f "${_xsglang_sdnn}"
      COMMAND ${_KUNLUN_PATCH_EXECUTABLE} --batch --fuzz=0 --no-backup-if-mismatch
        -o "${_xsglang_sdnn}"
        "${_xsglang_kernel_dir}/flash_mla_hybrid_attention_multistream_sdnn.xpu"
        "${_xsglang_compat_dir}/sdnn_accumulation.patch"
      DEPENDS "${_xsglang_kernel_dir}/flash_mla_hybrid_attention_multistream_sdnn.xpu"
        "${_xsglang_compat_dir}/sdnn_accumulation.patch"
      COMMENT "Kunlun: applying XTDK compatibility patch to xsglang SDNN build copy"
      VERBATIM)
    list(APPEND kunlun_xpu_SRCS
      "${_xsglang_kernel_dir}/flash_mla_hybrid_attention_multistream_cluster.xpu"
      "${_xsglang_sdnn}")
    # XHPC headers must precede XMLIR's fallback include tree: only XHPC
    # supplies the XB16 SIMD overloads used by these upstream kernels.
    set(_xsglang_flags "-I${_xsglang_include}" "-DXHPC_VERSION_DATE=${XHPC_VERSION_DATE}"
      "-DSGL_KLX_XHPC_710=${_xsglang_xhpc_710}")
    foreach(_inc IN LISTS XPU_INC_DIRS)
      list(APPEND _xsglang_flags "-I${_inc}")
    endforeach()

    # All device kernels use XPU3 SDK branches, including newly added .xpu files.
    # SIMD helper calls require XPU inlining.
    # Keep these flags common so renaming or splitting kernels preserves them.
    set(_xpu_device_flags
      -D__XPU3__ "-I${XMLIR_DIR}/include"
      -fno-builtin -mllvm --xpu-inline-cost -mllvm --xpu-inline-hot-call)
    foreach(xpu_src ${kunlun_xpu_SRCS})
      get_filename_component(kernel_name ${xpu_src} NAME_WE)
      set(_obj ${CMAKE_CURRENT_BINARY_DIR}/kunlun_${kernel_name}.device.o)
      set(_xpu_extra_flags)
      set(_xpu_extra_deps)
      if(xpu_src MATCHES "flash_mla_hybrid_attention_multistream_(cluster|sdnn)\\.xpu$")
        list(APPEND _xpu_extra_flags ${_xsglang_flags})
        list(APPEND _xpu_extra_deps ${_xsglang_headers})
      endif()
      if(xpu_src STREQUAL _xsglang_sdnn)
        list(APPEND _xpu_extra_flags -include "${_xsglang_compat_dir}/xtdk_compat.h")
        list(APPEND _xpu_extra_deps "${_xsglang_compat_dir}/xtdk_compat.h")
      endif()
      add_custom_command(OUTPUT ${_obj}
        COMMAND ${XPU_CLANG} -std=c++17 -O2
          --target=x86_64-baidu-linux-gnu --xpu-arch=xpu3 --xpu-builtin-lib -fPIC
          ${_xpu_extra_flags} ${_xpu_device_flags} -c ${xpu_src} -o ${_obj}
        DEPENDS ${xpu_src} ${kunlun_xpu_HDRS} ${_xpu_extra_deps}
        COMMENT "XPU-CLANG: ${kernel_name}.xpu"
        VERBATIM)
      list(APPEND kunlun_xpu_OBJS ${_obj})
    endforeach()

    # --- 3. launcher .cpp (含 <<<>>>, xpu-clang -x xpu --xpu-host-only) ---
    # xtdk clang 探测不到 TencentOS 的 libstdc++（gcc triple 为 x86_64-TencentOS-linux），
    # host-only 编译会找不到 <cstdint>。把工程 g++ 的隐式头路径显式传给 xpu-clang。
    set(_xpu_host_isystem)
    foreach(_inc IN LISTS CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
      list(APPEND _xpu_host_isystem "-isystem" "${_inc}")
    endforeach()
    if(NOT _xpu_host_isystem)
      message(WARNING "Kunlun: CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES is empty; xpu-clang host compile may miss libstdc++ headers")
    endif()

    file(GLOB kunlun_launcher_SRCS ${PROJECT_SOURCE_DIR}/csrc/kernels/kunlun/*_launcher.cpp)
    file(GLOB kunlun_launcher_HDRS ${PROJECT_SOURCE_DIR}/csrc/kernels/kunlun/*_launcher.h)
    list(APPEND kunlun_launcher_SRCS "${_xsglang_launcher}")
    foreach(launcher_src ${kunlun_launcher_SRCS})
      get_filename_component(launcher_name ${launcher_src} NAME_WE)
      set(_obj ${CMAKE_CURRENT_BINARY_DIR}/kunlun_${launcher_name}.o)
      set(_launcher_extra_flags)
      set(_launcher_extra_deps)
      if(launcher_src STREQUAL _xsglang_launcher)
        set(_launcher_extra_flags ${_xsglang_flags})
        set(_launcher_extra_deps ${_xsglang_headers})
      endif()
      add_custom_command(OUTPUT ${_obj}
        COMMAND ${XPU_CLANG} -std=c++17 -O2
          -x xpu --xpu-host-only -fxpu-launch-return
          --target=x86_64-baidu-linux-gnu -fPIC
          -I${XMLIR_DIR}/xre/include
          -I${PROJECT_SOURCE_DIR}/csrc
          ${_xpu_host_isystem} ${_launcher_extra_flags}
          -c ${launcher_src} -o ${_obj}
        DEPENDS ${launcher_src} ${kunlun_xpu_SRCS} ${kunlun_xpu_HDRS} ${kunlun_launcher_HDRS} ${_launcher_extra_deps}
        COMMENT "XPU-CLANG (launcher): ${launcher_name}"
        VERBATIM)
      list(APPEND kunlun_xpu_OBJS ${_obj})
    endforeach()

    # --- 打包成 .a ---
    if(kunlun_xpu_OBJS)
      set(_kunlun_ar ${CMAKE_CURRENT_BINARY_DIR}/libkunlun_xpu_kernels.a)
      add_custom_command(OUTPUT ${_kunlun_ar}
        # ar rcs retains unlisted members; recreate the archive to drop removed kernels.
        COMMAND ${CMAKE_COMMAND} -E remove -f ${_kunlun_ar}
        COMMAND ${CMAKE_AR} rcs ${_kunlun_ar} ${kunlun_xpu_OBJS}
        DEPENDS ${kunlun_xpu_OBJS}
        COMMENT "AR: libkunlun_xpu_kernels.a")
      add_custom_target(kunlun_xpu_ar DEPENDS ${_kunlun_ar})
      add_library(kunlun_xpu_kernels STATIC IMPORTED GLOBAL)
      set_target_properties(kunlun_xpu_kernels PROPERTIES IMPORTED_LOCATION ${_kunlun_ar})
      add_dependencies(kunlun_xpu_kernels kunlun_xpu_ar)
      list(APPEND kunlun_kernels_LIBS kunlun_xpu_kernels)
    endif()
  else()
    message(FATAL_ERROR "Kunlun kernels require XTDK_DIR pointing to an XTDK installation with bin/clang")
  endif()
endif()

set(hygon_kernels_LIBS "")
set(hygon_kernels_SRCS "")
if(WITH_DCU)
  # This table was tuned on gfx936. Never relabel it as another target architecture.
  if(HIP_ARCHITECTURES STREQUAL "gfx936")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/aiter_moe_gfx936_fp16_shuffle_tuned.config")
    file(READ "${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/aiter_moe_gfx936_fp16_shuffle_tuned.config"
      AITER_MOE_TUNED_CONFIG_CONTENT)
  else()
    set(AITER_MOE_TUNED_CONFIG_CONTENT "")
    message(WARNING "No vendored AITER MoE tuning table for ${HIP_ARCHITECTURES}; using generic solutions")
  endif()
  foreach(kind BF16 W8A8)
    string(TOLOWER "${kind}" kind_lower)
    set(table "${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/aiter_moe_gfx936_${kind_lower}_no_shuffle_tuned.config")
    if(HIP_ARCHITECTURES STREQUAL "gfx936")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${table}")
      file(READ "${table}" AITER_${kind}_MOE_TUNED_CONFIG_CONTENT)
    else()
      set(AITER_${kind}_MOE_TUNED_CONFIG_CONTENT "")
    endif()
  endforeach()
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  configure_file(
    "${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/aiter_moe_tuned_config_data.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/aiter_moe_tuned_config_data.h"
    @ONLY)
  file(GLOB_RECURSE hygon_kernels_SRCS ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/*.cpp)
  list(FILTER hygon_kernels_SRCS EXCLUDE REGEX ".*test.cpp")
  set(hygon_hip_SRCS
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/gather_first_dim.hip
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/dflash_grouped_conv.hip
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/dflash_selector.hip
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/dflash_context_kv.hip
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/qwen_gdn_spec_conv.hip
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/gdn_snapshot.hip
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/qwen_moe_fused_reduce.hip
    ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/fp32_to_fp16.hip)
  # Keep these self-contained wrappers on the C++ link-driver path for standalone tests.
  # Native HIP targets inherit CMAKE_HIP_ARCHITECTURES; this path passes the same validated value.
  set_source_files_properties(${hygon_hip_SRCS} PROPERTIES
    LANGUAGE CXX
    COMPILE_FLAGS "-x hip --offload-arch=${HIP_ARCHITECTURES}")
  list(APPEND hygon_kernels_SRCS ${hygon_hip_SRCS})
  # Match causal-conv's SiLU arithmetic in the MTP convolution path.
  set_property(SOURCE ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/qwen_gdn_spec_conv.hip
    APPEND_STRING PROPERTY COMPILE_FLAGS " -ffast-math")
  set(hygon_aiter_custom_ar_SRC ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/aiter_custom_all_reduce_wrapper.hip)
  set_source_files_properties(${hygon_aiter_custom_ar_SRC} PROPERTIES
    LANGUAGE CXX
    # Keep the project WMMA macro out of OPUS, which uses WMMA as a template parameter.
    # Match the platform selection used by AITER's own
    # module_custom_all_reduce build. Without DTK_ENV the header selects the
    # generic ROCm hipExtLaunchKernel path and references
    # hipExtAddAcquireSystemScope, which DTK does not provide.
    COMPILE_FLAGS "-x hip --offload-arch=${HIP_ARCHITECTURES} -std=c++20 -UWMMA -DDTK_ENV -DUSE_ROCM=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_PLATFORM_HCC__=1 -D__${HIP_ARCHITECTURES}__=1 -U__HIP_NO_HALF_CONVERSIONS__ -U__HIP_NO_HALF_OPERATORS__ -fno-offload-uniform-block -fno-unique-section-names -ffunction-sections -fdata-sections -mllvm --amdgpu-kernarg-preload-count=16 -mllvm --lsr-drop-solution=1 -mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false -mllvm -enable-post-misched=0")
  list(APPEND hygon_kernels_SRCS ${hygon_aiter_custom_ar_SRC})

  list(APPEND hygon_kernels_LIBS
    llm_kernels_hygon_kernel_embedding
    llm_kernels_hygon_kernel_layernorm
    llm_kernels_hygon_kernel_activation
    llm_kernels_hygon_kernel_gemm_wrapper
    llm_kernels_hygon_kernel_add
    llm_kernels_hygon_kernel_assemble
    llm_kernels_hygon_kernel_rotary_embedding
    llm_kernels_hygon_kernel_attention
    llm_kernels_hygon_kernel_argmax
    llm_kernels_hygon_kernel_arithmetic
    llm_kernels_hygon_kernel_permute
    llm_kernels_hygon_kernel_prompt_logprobs
    llm_kernels_hygon_utils
    -lhipblaslt -lhipblas DCU::hip_runtime)
  list(APPEND hygon_kernels_LIBS AITER::cpp_api AITER::asm_moe AITER::moe_sum AITER::gelu CAUSAL_CONV1D::cpp_api
                                  ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
endif()
message(STATUS "hygon_kernels_SRCS: ${hygon_kernels_SRCS}")

message(STATUS "kunlun_kernels_SRCS: ${kunlun_kernels_SRCS}")

add_library(kernels STATIC
  ${nvidia_kernels_SRCS}
  ${ascend_kernels_SRCS}
  ${zixiao_kernels_SRCS}
  ${kunlun_kernels_SRCS}
  ${hygon_kernels_SRCS})
if(WITH_KUNLUN)
  target_include_directories(kernels PRIVATE "${_xsglang_include}")
  target_compile_definitions(kernels PRIVATE "SGL_KLX_XHPC_710=${_xsglang_xhpc_710}")
endif()
if(WITH_DCU)
  target_include_directories(kernels PRIVATE ${AITER_INCLUDE_DIR} ${CAUSAL_CONV1D_INCLUDE_DIR})
  # custom_all_reduce.cuh includes CK-Tile headers directly. These are
  # transitive build dependencies of the installed AITER package, but are not
  # below aiter_meta/csrc/include and therefore must be exposed explicitly for
  # the HIP wrapper translation unit.
  target_include_directories(kernels PRIVATE
    "${AITER_META_PACKAGE_DIR}/3rdparty/composable_kernel/include"
    "${AITER_META_PACKAGE_DIR}/3rdparty/composable_kernel/library/include")
  target_include_directories(kernels PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(kernels PRIVATE KSANA_AITER_ASM_DIR="${AITER_ASM_HSA_DIR}"
                                             KSANA_AITER_GPU_ARCH="${HIP_ARCHITECTURES}")
endif()
target_link_libraries(kernels PUBLIC utils cache_manager ${Python3_LIBRARIES}
  ${nvidia_kernels_LIBS} ${ascend_kernels_LIBS} ${kunlun_kernels_LIBS} ${hygon_kernels_LIBS})


if(WITH_ACL AND WITH_STANDALONE_TEST)
  message(STATUS "ascend_kernels_test_SRCS: ${ascend_kernels_test_SRCS}")
  cpp_test(kernels_test SRCS ${ascend_kernels_test_SRCS} DEPS kernels)
endif()

# Kunlun kernel wrapper unit tests.
if(WITH_KUNLUN AND WITH_TESTING)
  file(GLOB kunlun_kernels_test_SRCS CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/csrc/kernels/kunlun/*test.cpp)
  if(kunlun_kernels_test_SRCS)
    add_executable(kunlun_kernel_test ${kunlun_kernels_test_SRCS})
    set(_KUNLUN_RUNTIME_RPATH
      "${_TORCH_LIB_DIR};${XMLIR_DIR};${XMLIR_DIR}/xre/so;${XMLIR_DIR}/xhpc/xblas/dependency_so")
    # libbkcl.so lives in ${XMLIR_DIR}, but libxpuml/libxpucuda are in xre/so
    # and sometimes xhpc/xblas/dependency_so; make both direct search entries.
    target_link_options(kunlun_kernel_test PRIVATE
      -Wl,--disable-new-dtags
      -Wl,-rpath,${XMLIR_DIR}/xre/so
      -Wl,-rpath,${XMLIR_DIR}/xhpc/xblas/dependency_so)
    target_include_directories(kunlun_kernel_test PRIVATE
      ${PROJECT_SOURCE_DIR}/tests
      ${gtest_SOURCE_DIR}/include
      ${gmock_SOURCE_DIR}/include)
    target_link_libraries(kunlun_kernel_test
      -Wl,--start-group
      kernels device utils cache_manager
      loguru fmt
      gtest gmock
      -Wl,--end-group
      -pthread
      -L${_TORCH_LIB_DIR} -ltorch -ltorch_cpu -lc10
      -L${XMLIR_DIR} -L${XMLIR_DIR}/xre/so
      -lxpu_dnn -lxpuapi -lbkcl -lxpurt -lcudart
      -Wl,--no-as-needed -lxpuml -lxpucuda -Wl,--as-needed)
    # libtorch_cpu.so has a versioned DT_NEEDED for libcupti.so.11.8. The file
    # at /usr/local/cuda*/extras/CUPTI has SONAME libcupti.so.11.7 (mismatch).
    # The copy under the nvidia conda package has the correct SONAME 11.8.
    # find_library can't locate it (no .so symlink); search by filename instead.
    find_file(_CUPTI_LIB_FILE libcupti.so.11.8
      HINTS $ENV{CONDA_PREFIX}/lib/python3.10/site-packages/nvidia/cuda_cupti/lib
            /data/miniconda3/envs/env-3.10/lib/python3.10/site-packages/nvidia/cuda_cupti/lib
      NO_DEFAULT_PATH)
    if(_CUPTI_LIB_FILE)
      get_filename_component(_CUPTI_LIB_DIR "${_CUPTI_LIB_FILE}" DIRECTORY)
    else()
      set(_CUPTI_LIB_DIR "/data/miniconda3/envs/env-3.10/lib/python3.10/site-packages/nvidia/cuda_cupti/lib")
    endif()
    target_link_directories(kunlun_kernel_test PRIVATE ${XPU_LIB_DIRS} ${_TORCH_LIB_DIR} ${_CUPTI_LIB_DIR})
    if(TARGET kunlun_xpu_kernels)
      add_dependencies(kunlun_kernel_test kunlun_xpu_kernels)
    endif()
    set_target_properties(kunlun_kernel_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
      BUILD_RPATH "${_KUNLUN_RUNTIME_RPATH}")
  endif()

  # Kunlun xpuml memory query unit test (device-level).
  set(_xpuml_mem_test_src ${PROJECT_SOURCE_DIR}/csrc/device/kunlun/kunlun_xpuml_mem_test.cpp)
  if(EXISTS ${_xpuml_mem_test_src})
    add_executable(kunlun_xpuml_mem_test ${_xpuml_mem_test_src})
    target_include_directories(kunlun_xpuml_mem_test PRIVATE
      ${PROJECT_SOURCE_DIR}/tests
      ${gtest_SOURCE_DIR}/include
      ${gmock_SOURCE_DIR}/include)
    target_link_libraries(kunlun_xpuml_mem_test
      -Wl,--start-group
      device utils
      loguru fmt
      gtest gmock
      -Wl,--end-group
      -pthread
      -L${XMLIR_DIR}/xre/so -lxpurt -lxpuml)
    target_link_directories(kunlun_xpuml_mem_test PRIVATE ${XPU_LIB_DIRS})
    target_link_options(kunlun_xpuml_mem_test PRIVATE
      -Wl,--disable-new-dtags
      -Wl,-rpath,${XMLIR_DIR}/xre/so)
    set_target_properties(kunlun_xpuml_mem_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
      BUILD_RPATH "${_KUNLUN_RUNTIME_RPATH}")
  endif()
endif()

# Hygon kernel-level tests.
if(WITH_DCU AND WITH_TESTING)
  file(GLOB hygon_kernels_test_SRCS ${PROJECT_SOURCE_DIR}/csrc/kernels/hygon/*test.cpp)
  if(hygon_kernels_test_SRCS)
    # attention_kernel_wrapper_test and qwen_gdn_wrapper pull ATen symbols;
    # keep the DCU test executable linked against the same libtorch ABI as kernels.
    cpp_test(hygon_kernels_test SRCS ${hygon_kernels_test_SRCS} DEPS kernels
             LIBS ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
  endif()
  foreach(_gdn_stage decode prefill verify)
    set(_gdn_test_dir "${PROJECT_SOURCE_DIR}/3rdparty/LLM_kernels/csrc/kernels/hygon/gdn_${_gdn_stage}")
    add_test(NAME hygon_gdn_${_gdn_stage}_test
      COMMAND ${PYTHON_EXECUTABLE} -m pytest -q "${_gdn_test_dir}/test_qwen_gdn_${_gdn_stage}.py")
    set_tests_properties(hygon_gdn_${_gdn_stage}_test PROPERTIES LABELS "DCU;GDN" RUN_SERIAL TRUE TIMEOUT 600)
  endforeach()

endif()
