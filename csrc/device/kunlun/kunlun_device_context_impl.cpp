/* Copyright 2026 Tencent Inc.  All rights reserved.

   Kunlun XPU DeviceContext extension stub.
==============================================================================*/
#include "device/kunlun/kunlun_device_context_impl.h"

#include <xpu/xdnn.h>

#include <memory>

#include "runtime/xpu_context.h"          // xmlir_rt::getXpuKernelContext
#include "xpu/refactor/xpukernel_math.h"  // xpytorch::xpu::api::Context

#include "device/kunlun/xpu_utils.h"

namespace ksana_llm {

template <>
void DeviceContextT<DEVICE_TYPE_KUNLUN>::InitializeExtension() {
  auto extension = std::make_unique<KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>>(this);
  extension->Initialize();
  ext = extension.release();
}

template <>
void DeviceContextT<DEVICE_TYPE_KUNLUN>::DestroyExtension() {
  ext->Destroy();
  delete ext;
}

template <int T>
void KunlunDeviceContextExtension<T>::Initialize() {
  using XdnnContextPtr = std::unique_ptr<xdnn::Context, decltype(&xdnn::destroy_context)>;
  XdnnContextPtr ctx(xdnn::create_context(), xdnn::destroy_context);
  if (ctx == nullptr) {
    KLLM_LOG_ERROR << "xdnn::create_context() returned nullptr";
    KLLM_THROW("Failed to create xdnn context");
  }
  XdnnContextPtr secondary_ctx(xdnn::create_context(), xdnn::destroy_context);
  KLLM_CHECK_WITH_INFO(secondary_ctx != nullptr, "Failed to create secondary xdnn context");
  // This context always belongs to the secondary compute stream. Bind it once
  // so concurrent getters do not allocate or mutate its stream state.
  secondary_ctx->set_stream(base_ptr_->GetSecondaryComputeStream().Get(), false);

  // Cache the xpukernel context (process-level singleton from xmlir_rt) —
  // required by all xpytorch::xpu::api kernels (argmax, scatter, gather, etc.).
  xpukernel_ctx_ = xmlir_rt::getXpuKernelContext(/*useCpu=*/false);

  xdnn_ctx_ = ctx.release();
  secondary_xdnn_ctx_ = secondary_ctx.release();
}

template <int T>
void* KunlunDeviceContextExtension<T>::GetXdnnContext(void* stream) {
  if (stream == base_ptr_->GetSecondaryComputeStream().Get()) {
    return secondary_xdnn_ctx_;
  }
  auto* ctx = static_cast<xdnn::Context*>(xdnn_ctx_);
  ctx->set_stream(static_cast<XPUStream>(stream), false);
  return xdnn_ctx_;
}

template <int T>
void* KunlunDeviceContextExtension<T>::GetMultiStreamContext() {
  if (multi_stream_ctx_ == nullptr) {
    auto* ctx = xdnn::create_context();
    KLLM_CHECK_WITH_INFO(ctx != nullptr, "Failed to create multi-stream xdnn context");
    try {
      constexpr size_t l3_bytes = 90 * 1024 * 1024;
      void* l3 = nullptr;
      XPU_CHECK(xpu_malloc(&l3, l3_bytes, XPU_MEM_L3));
      const int ret = ctx->_l3_mgr.set(l3, l3_bytes, true);
      if (ret != 0) xpu_free(l3);
      XPU_CHECK(ret);
      multi_stream_ctx_ = ctx;
    } catch (...) {
      xdnn::destroy_context(ctx);
      throw;
    }
  }
  auto* ctx = static_cast<xdnn::Context*>(multi_stream_ctx_);
  ctx->set_stream(base_ptr_->GetPrimaryComputeStream().Get(), false);
  return ctx;
}

template <int T>
void KunlunDeviceContextExtension<T>::Destroy() {
  xpu_wait(base_ptr_->GetPrimaryComputeStream().Get());
  xpu_wait(base_ptr_->GetSecondaryComputeStream().Get());
  if (secondary_xdnn_ctx_) {
    xdnn::destroy_context(static_cast<xdnn::Context*>(secondary_xdnn_ctx_));
    secondary_xdnn_ctx_ = nullptr;
  }
  if (multi_stream_ctx_) {
    xdnn::destroy_context(static_cast<xdnn::Context*>(multi_stream_ctx_));
    multi_stream_ctx_ = nullptr;
  }
  if (xdnn_ctx_) {
    auto* ctx = static_cast<xdnn::Context*>(xdnn_ctx_);
    xdnn::destroy_context(ctx);
    xdnn_ctx_ = nullptr;
  }
  if (bkcl_param_.bkcl_comm != nullptr) {
    DestroyBKCLParam(bkcl_param_);
  }
}

template void* KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::GetXdnnContext(void*);
template void* KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::GetMultiStreamContext();

template <int T>
void* KunlunDeviceContextExtension<T>::GetXpuKernelContext(void* stream) {
  auto* ctx = static_cast<xpytorch::xpu::api::Context*>(xpukernel_ctx_);
  ctx->set_stream(static_cast<XPUStream>(stream), false);
  return xpukernel_ctx_;
}

template void* KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::GetXpuKernelContext(void*);

}  // namespace ksana_llm
