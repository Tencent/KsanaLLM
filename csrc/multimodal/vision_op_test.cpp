/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "multimodal/vision_op.h"

#ifdef ENABLE_CUDA
#  include <memory>

#  include "gtest/gtest.h"
#  include "pybind11/embed.h"

namespace ksana_llm {
namespace {

class VisionOpTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!Py_IsInitialized()) interpreter_ = std::make_unique<pybind11::scoped_interpreter>();
    auto path = pybind11::module_::import("sys").attr("path");
    path.attr("insert")(0, BINDING_TEST_PYTHON_PACKAGES);
    path.attr("insert")(0, BINDING_TEST_LIBRARY_DIR);
  }
  static void TearDownTestSuite() { interpreter_.reset(); }

  void SetUp() override {
    scope_ = pybind11::dict();
    pybind11::exec(R"(
import torch
import libtorch_serving
ops = libtorch_serving.vision_kernels
)",
                   scope_);
  }
  void TearDown() override { scope_ = pybind11::dict(); }

  void RequireCUDA() {
    ASSERT_TRUE(scope_["torch"].attr("cuda").attr("is_available")().cast<bool>())
        << "vision_op_test requires an available CUDA device";
  }

  static std::unique_ptr<pybind11::scoped_interpreter> interpreter_;
  pybind11::dict scope_;
};

std::unique_ptr<pybind11::scoped_interpreter> VisionOpTest::interpreter_;

TEST_F(VisionOpTest, RejectsCPUInputsAndPythonObjects) {
  pybind11::exec(R"(
x = torch.empty((1, 1024), dtype=torch.bfloat16)
arguments = {
    'rms': (x, torch.ones(1024)),
    'swiglu': (x,),
    'rope': (x, torch.zeros((1, 32)), torch.zeros((1, 32))),
    'linear_fp32': (x, x),
    'pixels': (torch.empty(588, dtype=torch.uint8), torch.zeros((1, 4), dtype=torch.int64),
               torch.empty((1, 3, 14, 14), dtype=torch.bfloat16), 588),
}
for name, args in arguments.items():
    try:
        getattr(ops, name)(*args)
    except RuntimeError as error:
        assert 'CUDA tensor' in str(error)
    else:
        raise AssertionError(name + ' accepted CPU input')
    try:
        getattr(ops, name)(object())
    except TypeError:
        pass
    else:
        raise AssertionError(name + ' accepted a Python object')
)",
                 scope_);
}

TEST_F(VisionOpTest, RMSNormAndSwiGLUMatchBF16Reference) {
  RequireCUDA();
  if (HasFatalFailure()) return;
  pybind11::exec(R"(
torch.manual_seed(31)
x = torch.randn((13, 1024), device='cuda', dtype=torch.bfloat16)
w = torch.rand(1024, device='cuda', dtype=torch.float32) + 0.5
normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
expected = (normalized * w).to(torch.bfloat16)
torch.testing.assert_close(ops.rms(x, w), expected, rtol=0, atol=0)
for hidden in (704, 1408, 2816):
    x = torch.randn((13, hidden * 2), device='cuda', dtype=torch.bfloat16) * 3
    gate, up = x.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    torch.testing.assert_close(ops.swiglu(x), expected, rtol=0, atol=0)
)",
                 scope_);
}

TEST_F(VisionOpTest, QKVRopeMatchesReferenceAndOwnsOutputs) {
  RequireCUDA();
  if (HasFatalFailure()) return;
  pybind11::exec(R"(
torch.manual_seed(23)
for heads in (16, 8, 4):
    x = torch.randn((11, heads * 192), device='cuda', dtype=torch.bfloat16)
    angles = torch.randn((11, 32), device='cuda')
    cos, sin = angles.cos(), angles.sin()
    q, k, v = [part.reshape(11, heads, 64) for part in x.chunk(3, -1)]
    def rotate(part):
        a, b = part.float().chunk(2, -1)
        return torch.cat((a * cos[:, None] - b * sin[:, None],
                          b * cos[:, None] + a * sin[:, None]), -1).to(torch.bfloat16)
    expected = (rotate(q), rotate(k), v.clone())
    actual = ops.rope(x, cos, sin, heads)
    del x
    for output, reference in zip(actual, expected):
        assert output.shape == (11, heads, 64)
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
)",
                 scope_);
}

TEST_F(VisionOpTest, LinearUsesCurrentStreamAndReturnsFP32) {
  RequireCUDA();
  if (HasFatalFailure()) return;
  pybind11::exec(R"(
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    x = torch.randint(-3, 4, (13, 256), device='cuda').to(torch.bfloat16)
    w = torch.randint(-3, 4, (1024, 256), device='cuda').to(torch.bfloat16)
    actual = ops.linear_fp32(x, w)
    expected = x.float() @ w.float().T
    copied = actual.clone()
stream.synchronize()
assert actual.dtype == torch.float32
torch.testing.assert_close(copied, expected, rtol=0, atol=0)
)",
                 scope_);
}

TEST_F(VisionOpTest, PixelsPreservesImageOrderAndUsesCurrentStream) {
  RequireCUDA();
  if (HasFatalFailure()) return;
  pybind11::exec(R"(
sizes = ((28, 42), (14, 28))
images = [torch.arange(h * w * 3).remainder(256).to(torch.uint8).reshape(h, w, 3)
          for h, w in sizes]
expected = torch.cat([((image.float() / 255 - 0.5) * 2).to(torch.bfloat16)
                      .reshape(h // 14, 14, w // 14, 14, 3)
                      .permute(0, 2, 4, 1, 3).reshape(-1, 3, 14, 14)
                      for image, (h, w) in zip(images, sizes)])
offset = 0
descriptors = []
for h, w in sizes:
    descriptors.append([offset, offset, h, w])
    offset += h * w * 3
stream = torch.cuda.Stream()
for pinned in (False, True):
    descriptor = torch.tensor(descriptors, dtype=torch.int64)
    if pinned:
        descriptor = descriptor.pin_memory()
    with torch.cuda.stream(stream):
        rgb = torch.cat([image.flatten() for image in images]).cuda()
        output = torch.empty(expected.shape, device='cuda', dtype=torch.bfloat16)
        ops.pixels(rgb, descriptor, output, max(h * w * 3 for h, w in sizes))
        copied = output.clone()
    stream.synchronize()
    torch.testing.assert_close(copied.cpu(), expected, rtol=0, atol=0)
)",
                 scope_);
}

TEST_F(VisionOpTest, RejectsInvalidTensorLayoutsAndDescriptors) {
  RequireCUDA();
  if (HasFatalFailure()) return;
  pybind11::exec(R"(
x = torch.zeros((2, 1024), device='cuda', dtype=torch.bfloat16)
table = torch.zeros((2, 32), device='cuda')
qkv = torch.zeros((2, 3072), device='cuda', dtype=torch.bfloat16)
rgb = torch.zeros(588, device='cuda', dtype=torch.uint8)
desc = torch.tensor([[0, 0, 14, 14]], dtype=torch.int64)
out = torch.empty((1, 3, 14, 14), device='cuda', dtype=torch.bfloat16)
cases = [
    (ops.rms, (x, torch.ones(1024, device='cuda', dtype=torch.bfloat16)), 'dtype'),
    (ops.swiglu, (x[:, ::2],), 'contiguous'),
    (ops.rms, (x[:, :512].contiguous(), torch.ones(1024, device='cuda')), '1024'),
    (ops.swiglu, (x[:, :17].contiguous(),), 'divisible by 16'),
    (ops.rope, (qkv, table, table, 0), 'heads'),
    (ops.rope, (qkv, table[:1], table[:1]), 'shape'),
    (ops.linear_fp32, (x, x[:, :512].contiguous()), 'input_dim'),
    (ops.pixels, (rgb, desc[:, :3].contiguous(), out, 588), 'batch, 4'),
    (ops.pixels, (rgb, desc, out.flatten(), 588), 'patches'),
    (ops.pixels, (rgb, desc, out, 0), 'max_elements'),
    (ops.pixels, (rgb, torch.tensor([[1, 0, 14, 14]]), out, 588), 'offsets'),
    (ops.pixels, (rgb, torch.tensor([[0, 0, 13, 14]]), out, 588), 'divisible by 14'),
    (ops.pixels, (rgb, desc.cuda(), out, 588), 'CPU int64'),
]
for operation, args, message in cases:
    try:
        operation(*args)
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError('Invalid argument was accepted: ' + message)
)",
                 scope_);
}

TEST_F(VisionOpTest, EmptyInputsReturnEmptyOutputs) {
  RequireCUDA();
  if (HasFatalFailure()) return;
  pybind11::exec(R"(
x = torch.empty((0, 1024), device='cuda', dtype=torch.bfloat16)
assert ops.rms(x, torch.ones(1024, device='cuda')).shape == (0, 1024)
assert ops.swiglu(x).shape == (0, 512)
assert ops.linear_fp32(x, torch.ones((16, 1024), device='cuda', dtype=torch.bfloat16)).shape == (0, 16)
qkv = torch.empty((0, 3072), device='cuda', dtype=torch.bfloat16)
table = torch.empty((0, 32), device='cuda')
assert all(part.shape == (0, 16, 64) for part in ops.rope(qkv, table, table))
ops.pixels(torch.empty(0, device='cuda', dtype=torch.uint8), torch.empty((0, 4), dtype=torch.int64),
           torch.empty((0, 3, 14, 14), device='cuda', dtype=torch.bfloat16), 0)
)",
                 scope_);
}

TEST_F(VisionOpTest, RestoresCurrentDeviceAndRejectsMixedDevices) {
  RequireCUDA();
  if (HasFatalFailure()) return;
  if (scope_["torch"].attr("cuda").attr("device_count")().cast<int>() < 2) {
    GTEST_SKIP() << "需要两张 CUDA 卡验证设备恢复";
  }
  pybind11::exec(R"(
original = torch.cuda.current_device()
try:
    torch.cuda.set_device(0)
    x = torch.ones((2, 1024), device='cuda:1', dtype=torch.bfloat16)
    result = ops.rms(x, torch.ones(1024, device='cuda:1'))
    assert result.device.index == 1 and torch.cuda.current_device() == 0
    try:
        ops.rms(x, torch.ones(1024, device='cuda:0'))
    except RuntimeError as error:
        assert 'same device' in str(error)
    else:
        raise AssertionError('Mixed devices were accepted')
finally:
    torch.cuda.set_device(original)
)",
                 scope_);
}

}  // namespace
}  // namespace ksana_llm
#endif
