# Copyright 2026 Tencent Inc.  All rights reserved.

"""Build contracts for GDN verify and its C++ launch ABI."""

import ctypes
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


spec = importlib.util.spec_from_file_location("qwen_gdn_verify", Path(__file__).with_name("qwen_gdn_verify.py"))
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="Kernel generation requires HIP")


@pytest.mark.parametrize("h,hv", [(0, 16), (8, 8), (16, 16), (8, 32)])
def test_unsupported_geometry(tmp_path, h, hv):
    with pytest.raises(ValueError, match="geometry"):
        generator.compile_kernel(tmp_path, "gfx936", h, hv)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field", ["global_scratch_size", "profile_scratch_size"])
def test_unallocated_scratch_is_rejected(field):
    compiled = SimpleNamespace(src=SimpleNamespace(signature=generator.RUNTIME_ARGUMENTS, attrs={}),
                               metadata=SimpleNamespace(name=generator.KERNEL_SYMBOL, **{field: 16}))
    with pytest.raises(RuntimeError, match="scratch buffers"):
        generator.validate_compiled_kernel(compiled)


def test_runtime_state_strides_cannot_be_specialized():
    signature = dict(generator.RUNTIME_ARGUMENTS, stride_indices_seq="constexpr")
    with pytest.raises(RuntimeError, match=r"C\+\+ launch ABI"):
        generator.validate_compiled_kernel(SimpleNamespace(src=SimpleNamespace(signature=signature)))


def test_reordered_arguments_are_rejected():
    signature = dict(reversed(list(generator.RUNTIME_ARGUMENTS.items())))
    with pytest.raises(RuntimeError, match=r"C\+\+ launch ABI"):
        generator.validate_compiled_kernel(SimpleNamespace(src=SimpleNamespace(signature=signature)))


def test_sample_allocation_cannot_limit_pointer_range():
    source = SimpleNamespace(signature=generator.RUNTIME_ARGUMENTS, attrs={(0,): [["tt.pointer_range", 32]]})
    with pytest.raises(RuntimeError, match="pointer ranges"):
        generator.validate_compiled_kernel(SimpleNamespace(src=source))


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("gdn_verify")
    for h, hv in generator.DEFAULT_SPECS:
        generator.compile_kernel(directory, "gfx936", h, hv)
    return directory


def launch_artifact(directory, h, hv, values, requests):
    """Exercise the explicit argument-pointer ABI used by the C++ launcher."""
    hip = ctypes.CDLL("libamdhip64.so")
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    hip.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleUnload.argtypes = [ctypes.c_void_p]
    hip.hipModuleLaunchKernel.argtypes = ([ctypes.c_void_p] + [ctypes.c_uint] * 7 +
                                        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p])
    path = directory / (generator.artifact_stem(h, hv) + ".hsaco")
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert hip.hipModuleLoad(ctypes.byref(module), str(path).encode()) == 0
    try:
        assert hip.hipModuleGetFunction(ctypes.byref(function), module, generator.KERNEL_SYMBOL.encode()) == 0
        scalars = []
        for name, dtype in generator.RUNTIME_ARGUMENTS.items():
            value = values[name]
            if dtype.startswith("*"):
                scalars.append(ctypes.c_void_p(value.data_ptr()))
            else:
                scalar = {"fp32": ctypes.c_float, "i32": ctypes.c_int32, "i64": ctypes.c_int64}[dtype]
                scalars.append(scalar(value))
        scalars += [ctypes.c_void_p(), ctypes.c_void_p()]
        args = (ctypes.c_void_p * len(scalars))(*(ctypes.addressof(value) for value in scalars))
        stream = torch.cuda.current_stream().cuda_stream
        block_x = metadata["num_warps"] * metadata["warp_size"]
        shared = metadata["shared_memory"]
        assert hip.hipModuleLaunchKernel(function, 1, 4, requests * hv, block_x, 1, 1, shared, stream, args, None) == 0
        torch.cuda.synchronize()
    finally:
        assert hip.hipModuleUnload(module) == 0


@requires_gpu
@pytest.mark.parametrize("h,hv", generator.DEFAULT_SPECS)
@pytest.mark.parametrize("requests,queries,versions,padding", [(1, 1, 1, 0), (2, 2, 4, 16), (8, 4, 7, 16)])
def test_artifact_against_fp64_reference(artifacts, h, hv, requests, queries, versions, padding):
    torch.manual_seed(42)
    tokens, stride = requests * queries, hv * 128 * 128 + padding
    q = torch.randn(tokens, h, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn_like(q)
    v = torch.randn(tokens, hv, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    a = torch.randn(tokens, hv, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    a_log = torch.randn(hv, device="cuda") * 0.1
    dt_bias = torch.randn_like(a_log) * 0.1
    state = torch.randn(requests * versions, stride, device="cuda") * 0.01
    state[:, hv * 128 * 128:] = -7
    expected_state = state.double().cpu()
    output = torch.full_like(v, float("nan"))
    indices = torch.arange(requests * versions, dtype=torch.int32, device="cuda").reshape(requests, versions)
    accepted = torch.arange(requests, dtype=torch.int32, device="cuda") % versions + 1
    offsets = torch.arange(requests + 1, dtype=torch.int32, device="cuda") * queries
    q_ref, k_ref, v_ref, a_ref, b_ref = [t.double().cpu() for t in (q, k, v, a, b)]
    a_log_ref, dt_bias_ref = a_log.double().cpu(), dt_bias.double().cpu()
    expected = torch.empty_like(v_ref)
    for request in range(requests):
        initial = request * versions + int(accepted[request]) - 1
        hidden = expected_state[initial, :hv * 128 * 128].reshape(hv, 128, 128).clone()
        for step in range(queries):
            row = request * queries + step
            query, key = [x[row].repeat_interleave(hv // h, 0) for x in (q_ref, k_ref)]
            query /= torch.sqrt(query.square().sum(-1, keepdim=True) + 1e-6)
            key /= torch.sqrt(key.square().sum(-1, keepdim=True) + 1e-6)
            z = a_ref[row] + dt_bias_ref
            gate = -a_log_ref.exp() * torch.where(z <= 20, torch.log1p(z.exp()), z)
            hidden *= gate.exp()[:, None, None]
            residual = (v_ref[row] - (hidden * key[:, None, :]).sum(-1)) * b_ref[row].sigmoid()[:, None]
            hidden += residual[:, :, None] * key[:, None, :]
            expected[row] = (hidden * (query * 128**-0.5)[:, None, :]).sum(-1)
            expected_state[request * versions + step, :hv * 128 * 128] = hidden.flatten()
    values = dict(A_log=a_log, a=a, b=b, dt_bias=dt_bias, beta=1.0, threshold=20.0,
                  q=q, k=k, v=v, o=output, h0=state, ht=state, cu_seqlens=offsets,
                  ssm_state_indices=indices, num_accepted_tokens=accepted, scale=128**-0.5,
                  N=requests, T=tokens, stride_init_state_token=stride,
                  stride_final_state_token=stride, stride_indices_seq=versions)
    launch_artifact(artifacts, h, hv, values, requests)
    torch.testing.assert_close(output.cpu(), expected.to(torch.bfloat16), atol=0.001, rtol=0.01)
    torch.testing.assert_close(state.cpu(), expected_state.float(), atol=2e-5, rtol=2e-4)
    saved_state, saved_output = state.clone(), output.clone()
    accepted.zero_()
    launch_artifact(artifacts, h, hv, values, requests)
    assert torch.equal(state, saved_state) and torch.equal(output, saved_output)
    accepted.fill_(1)
    offsets.zero_()
    launch_artifact(artifacts, h, hv, values, requests)
    assert torch.equal(state, saved_state) and torch.equal(output, saved_output)
    offsets.copy_(torch.arange(requests + 1, dtype=torch.int32, device="cuda") * queries)
    indices.fill_(-1)
    launch_artifact(artifacts, h, hv, values, requests)
    assert torch.equal(state, saved_state) and torch.equal(output, saved_output)
