#!/usr/bin/env bash
# =============================================================================
# regen_triton_kernels.sh
#
# 单独触发重新生成 Triton 算子 (.cubin / .json / .ptx) 的脚本。
#
# 背景:
#   KsanaLLM 在 CMake 构建阶段会通过以下 3 个 creator 脚本生成 Triton kernel:
#     1) 3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/fused_moe/fused_moe_creator.sh
#     2) 3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/fused_moe_kernel_gptq_awq/
#        fused_moe_kernel_gptq_awq_creator.sh
#     3) 3rdparty/LLM_kernels/csrc/kernels/nvidia/moe/fused_moe_gptq_int4_fp8_kernel/
#        fused_moe_gptq_int4_fp8_kernel_creator.sh
#   运行时通过 triton_wrapper.cpp 按如下优先级查找 kernel 目录:
#     $KSANA_TRITON_KERNEL_PATH/triton_kernel_files
#     $HOME/.cache/KsanaLLM/triton_kernel_files
#     ./triton_kernel_files
#
# 用法:
#   bash tools/regen_triton_kernels.sh [options]
#
# 可选参数:
#   -o, --output-dir <dir>   指定输出目录 (默认按照上面的优先级自动选择)
#       --only <name>        只重新生成指定 kernel, name 可选:
#                              fused_moe | gptq_awq | gptq_int4_fp8 | all (默认)
#   -c, --clean              生成前先清空输出目录
#   -h, --help               显示帮助
#
# 透传环境变量:
#   CUDA_VISIBLE_DEVICES     creator 脚本只会使用第一个 GPU
#   DISABLE_EVEN_KS          fused_moe_creator 的 even_Ks 开关
# =============================================================================
set -euo pipefail

# ---------- 解析项目根目录 ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------- 默认参数 ----------
ONLY="all"
CLEAN=0
OUTPUT_DIR=""

usage() {
  sed -n '2,33p' "$0"
  exit "${1:-0}"
}

# ---------- 解析命令行参数 ----------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --only)
      ONLY="$2"; shift 2 ;;
    -c|--clean)
      CLEAN=1; shift ;;
    -h|--help)
      usage 0 ;;
    *)
      echo "[ERROR] unknown option: $1" >&2
      usage 1 ;;
  esac
done

# ---------- 确定输出目录 ----------
if [[ -z "${OUTPUT_DIR}" ]]; then
  if [[ -n "${KSANA_TRITON_KERNEL_PATH:-}" ]]; then
    OUTPUT_DIR="${KSANA_TRITON_KERNEL_PATH}/triton_kernel_files"
  elif [[ -n "${HOME:-}" ]]; then
    OUTPUT_DIR="${HOME}/.cache/KsanaLLM/triton_kernel_files"
  else
    OUTPUT_DIR="${PROJECT_ROOT}/build/triton_kernel_files"
  fi
fi

# 转为绝对路径
OUTPUT_DIR="$(mkdir -p "${OUTPUT_DIR}" && cd "${OUTPUT_DIR}" && pwd)"

echo "======================================================================"
echo "[regen_triton_kernels] PROJECT_ROOT : ${PROJECT_ROOT}"
echo "[regen_triton_kernels] OUTPUT_DIR   : ${OUTPUT_DIR}"
echo "[regen_triton_kernels] ONLY         : ${ONLY}"
echo "[regen_triton_kernels] CLEAN        : ${CLEAN}"
echo "[regen_triton_kernels] CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "[regen_triton_kernels] DISABLE_EVEN_KS     : ${DISABLE_EVEN_KS:-<unset>}"
echo "======================================================================"

# ---------- 检查依赖 ----------
if ! command -v python >/dev/null 2>&1; then
  echo "[ERROR] python not found in PATH" >&2
  exit 1
fi
if ! python -c "import triton" >/dev/null 2>&1; then
  echo "[ERROR] python triton package not installed" >&2
  exit 1
fi

# ---------- 可选清理 ----------
if [[ "${CLEAN}" -eq 1 ]]; then
  echo "[regen_triton_kernels] cleaning ${OUTPUT_DIR} ..."
  rm -rf "${OUTPUT_DIR}"
  mkdir -p "${OUTPUT_DIR}"
fi

# ---------- 定义三个 creator 的运行封装 ----------
KERNELS_ROOT="${PROJECT_ROOT}/3rdparty/LLM_kernels/csrc/kernels/nvidia/moe"

run_creator() {
  local name="$1"          # 友好名
  local subdir="$2"        # kernel 源码子目录
  local script="$3"        # creator 脚本名
  local src_dir="${KERNELS_ROOT}/${subdir}"

  if [[ ! -f "${src_dir}/${script}" ]]; then
    echo "[ERROR] creator not found: ${src_dir}/${script}" >&2
    return 1
  fi

  echo ""
  echo "----------------------------------------------------------------------"
  echo "[regen_triton_kernels] >>> generating [${name}]"
  echo "  src   : ${src_dir}"
  echo "  script: ${script}"
  echo "----------------------------------------------------------------------"

  (
    cd "${src_dir}"
    bash "${script}" "${src_dir}" "${OUTPUT_DIR}"
  )

  echo "[regen_triton_kernels] <<< [${name}] done"
}

# ---------- 按需调度 ----------
run_fused_moe() {
  run_creator "fused_moe" "fused_moe" "fused_moe_creator.sh"
}
run_gptq_awq() {
  run_creator "gptq_awq" "fused_moe_kernel_gptq_awq" "fused_moe_kernel_gptq_awq_creator.sh"
}
run_gptq_int4_fp8() {
  run_creator "gptq_int4_fp8" "fused_moe_gptq_int4_fp8_kernel" "fused_moe_gptq_int4_fp8_kernel_creator.sh"
}

case "${ONLY}" in
  all)
    run_fused_moe
    run_gptq_awq
    run_gptq_int4_fp8
    ;;
  fused_moe)        run_fused_moe ;;
  gptq_awq)         run_gptq_awq ;;
  gptq_int4_fp8)    run_gptq_int4_fp8 ;;
  *)
    echo "[ERROR] invalid --only value: ${ONLY}" >&2
    usage 1
    ;;
esac

echo ""
echo "======================================================================"
echo "[regen_triton_kernels] ALL DONE. kernels in: ${OUTPUT_DIR}"
echo "  .cubin count : $(find "${OUTPUT_DIR}" -maxdepth 1 -name '*.cubin' | wc -l)"
echo "  .json  count : $(find "${OUTPUT_DIR}" -maxdepth 1 -name '*.json'  | wc -l)"
echo "======================================================================"
