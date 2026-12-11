/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#ifdef ENABLE_KUNLUN

#  include <vector>

#  include "device/device_context.h"
#  include "device/device_utils.h"
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "test.h"

namespace ksana_llm {

TEST(KunlunHybridAttentionWorkspaceTest, FirstUseInitializesSignalsAndReusesBuffers) {
  DeviceContext device(1);
  auto* context = device.ext->GetHybridAttentionContext();
  auto* workspace = device.ext->GetHybridAttentionWorkspace();
  auto* signal_buffer = workspace->signals;
  auto* gathered_buffer = workspace->gathered;
  ASSERT_NE(context, nullptr);
  ASSERT_NE(signal_buffer, nullptr);
  ASSERT_NE(gathered_buffer, nullptr);
  std::vector<int32_t> signals(workspace->signal_elems, -1);
  Memcpy(signals.data(), signal_buffer, signals.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  for (int32_t signal : signals) EXPECT_EQ(signal, 0);

  // Repeated getters must preserve existing signal state as well as the buffers.
  signals[0] = 1;
  Memcpy(signal_buffer, signals.data(), signals.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
  EXPECT_EQ(device.ext->GetHybridAttentionContext(), context);
  EXPECT_EQ(device.ext->GetHybridAttentionWorkspace(), workspace);
  EXPECT_EQ(workspace->signals, signal_buffer);
  EXPECT_EQ(workspace->gathered, gathered_buffer);
  Memcpy(signals.data(), signal_buffer, signals.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(signals[0], 1);
}

}  // namespace ksana_llm

#endif  // ENABLE_KUNLUN
