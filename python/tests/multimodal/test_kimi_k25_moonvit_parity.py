"""MoonViT 权重和数值对拍：CPU 单媒体容差 1e-4，FA2 容差 1e-2。

参考 checkpoint 的 eager 实现未屏蔽跨媒体注意力，因此 CPU 多媒体使用独立的
合批与逐媒体一致性测试。缺 checkpoint 时仅跳过标记为 kimi_checkpoint 的测试；
专用验证命令带 --require-kimi-checkpoint 时，缺资源会在测试开始前失败。
"""

import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

CHECKPOINT = os.environ.get("KSANA_KIMI_K25_CHECKPOINT", "/data1/models/Kimi-K2.6-w4a8")
HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "ksana_plugin", "kimi_k25"))
PLUGIN_PARENT = os.path.dirname(PLUGIN_DIR)

_MOONVIT = None


def _load_moonvit():
    global _MOONVIT  # pylint: disable=global-statement
    if _MOONVIT is None:
        spec = importlib.util.spec_from_file_location(
            "_moonvit_under_test", os.path.join(PLUGIN_DIR, "moonvit.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _MOONVIT = module
    return _MOONVIT


def _load_plugin_modeling():
    """Import ``modeling.py`` the way ``ksana_plugin.py`` does (by path)."""
    if PLUGIN_PARENT not in sys.path:
        sys.path.insert(0, PLUGIN_PARENT)
    name = "_ksana_kimi_k25_modeling_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(PLUGIN_DIR, "modeling.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _vision_config_dict():
    with open(os.path.join(CHECKPOINT, "config.json"), encoding="utf-8") as handle:
        return json.load(handle)["vision_config"]


def _load_reference():
    """Import the checkpoint's ``modeling_kimi_k25`` through a synthetic package."""
    if not os.path.isdir(CHECKPOINT):
        pytest.skip(f"Kimi-K2.5 checkpoint not available at {CHECKPOINT}")

    # The reference module imports modeling_deepseek, which wants a symbol that
    # transformers >= 5.8 removed.
    import transformers.utils.import_utils as import_utils
    if not hasattr(import_utils, "is_torch_fx_available"):
        def is_torch_fx_available():
            return importlib.util.find_spec("torch.fx") is not None

        import_utils.is_torch_fx_available = is_torch_fx_available

    package = "_kimi_k25_ref_" + hashlib.sha256(CHECKPOINT.encode()).hexdigest()[:8]
    if package not in sys.modules:
        spec = importlib.machinery.ModuleSpec(package, None, is_package=True)
        spec.submodule_search_locations = [CHECKPOINT]
        sys.modules[package] = importlib.util.module_from_spec(spec)
    return importlib.import_module(package + ".modeling_kimi_k25")


def _pair(attn_implementation):
    """Build the checkpoint model and ours, then mirror the weights into ours."""
    reference = _load_reference()
    raw = _vision_config_dict()
    model_class = reference.MoonViT3dPretrainedModel
    # transformers >= 5.8 renamed the capability flag, and reads implementation
    # markers the config may not define. These are the same shims the plugin
    # used before the port; here they only exist so the *reference* builds.
    if not getattr(model_class, "_supports_flash_attn", False):
        model_class._supports_flash_attn = True
    reference_config = SimpleNamespace(**raw)
    reference_config._attn_implementation = attn_implementation
    tower_config = reference.VisionTowerConfig(reference_config)
    for attr in ("_attn_implementation_internal", "_experts_implementation_internal"):
        if not hasattr(tower_config, attr):
            setattr(tower_config, attr, None)
    if not hasattr(reference.MoonViT3dEncoder, "use_deterministic_attn"):
        reference.MoonViT3dEncoder.use_deterministic_attn = False

    official = model_class(tower_config).eval()
    ours = _load_moonvit().MoonViT3dModel(
        _load_moonvit().VisionTowerConfig(raw),
        attn_implementation=attn_implementation,
    ).eval()
    ours.load_state_dict(official.state_dict(), strict=True)
    return official, ours


def _pixel_and_grid(grid_thws, device, dtype):
    total = sum(t * h * w for t, h, w in grid_thws)
    pixel_values = torch.randn(total, 3, 14, 14, device=device, dtype=dtype)
    grid = torch.tensor(grid_thws, dtype=torch.int32)
    return pixel_values, grid


GRIDS = (
    [(1, 8, 8)],               # single image
    [(1, 8, 8), (1, 6, 10)],   # two images, different aspect ratios
    [(2, 6, 6)],               # two-frame video
)


@pytest.mark.kimi_checkpoint
def test_state_dict_keys_match_reference():
    """权重名和形状与参考一致，保证 checkpoint 能严格加载。"""
    official, ours = _pair("eager")
    official_sd = official.state_dict()
    ours_sd = ours.state_dict()
    assert set(official_sd) == set(ours_sd)
    for name, tensor in official_sd.items():
        assert ours_sd[name].shape == tensor.shape, name


@pytest.mark.kimi_checkpoint
@pytest.mark.parametrize("grid_thws", [[(1, 8, 8)], [(1, 6, 10)], [(2, 6, 6)]])
def test_eager_forward_matches_reference(grid_thws):
    """CPU 单媒体（含两帧视频）与参考在 1e-4 容差内一致。"""
    official, ours = _pair("eager")
    pixel_values, grid = _pixel_and_grid(grid_thws, "cpu", torch.float32)

    with torch.no_grad():
        expected = official(pixel_values, grid)
        actual = ours(pixel_values, grid)

    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.kimi_checkpoint
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("grid_thws", GRIDS)
def test_flash_attention_2_forward_matches_reference(grid_thws):
    """Production path: bf16 + the platform's FA2 varlen kernel."""
    official, ours = _pair("flash_attention_2")
    official = official.to(device="cuda", dtype=torch.bfloat16)
    ours = ours.to(device="cuda", dtype=torch.bfloat16)
    pixel_values, grid = _pixel_and_grid(grid_thws, "cuda", torch.bfloat16)

    with torch.no_grad():
        expected = official(pixel_values, grid)
        actual = ours(pixel_values, grid)

    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)


@pytest.mark.kimi_checkpoint
@pytest.mark.skipif(not os.path.isdir(CHECKPOINT), reason="checkpoint not available")
def test_real_checkpoint_weights_load_strictly():
    """The plugin's real loader must accept the checkpoint with ``strict=True``."""
    modeling = _load_plugin_modeling()
    model = modeling.build_vision_model(CHECKPOINT)
    model.load_weights(CHECKPOINT)
    assert model.attention_backend in ("flash_attention_2", "flash_attention_3")


def test_moonvit_does_not_import_transformers():
    """The whole point of the port: no transformers in the vision path."""
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('_mv', {os.path.join(PLUGIN_DIR, 'moonvit.py')!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "leaked = sorted(n for n in sys.modules if n == 'transformers' or n.startswith('transformers.'))\n"
        "print(','.join(leaked))\n"
        "sys.exit(1 if leaked else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", script],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"moonvit imported transformers: {result.stdout.strip()}"


def _small_vision_config():
    return dict(patch_size=14, init_pos_emb_height=8, init_pos_emb_width=8,
                init_pos_emb_time=4, pos_emb_type='divided_fixed', vt_num_attention_heads=2,
                vt_num_hidden_layers=2, vt_hidden_size=16, vt_intermediate_size=32,
                merge_kernel_size=(2, 2), video_attn_type='spatial_temporal', merge_type='sd2_tpool')


@pytest.mark.parametrize('q_lengths,k_lengths', [([1, 1], [1, 1]), ([2, 3], [3, 1])])
def test_eager_attention_matches_independent_sequences(q_lengths, k_lengths):
    """合批结果必须与各序列独立计算一致，包括 q/k 长度不同的情况。"""
    attention = _load_moonvit().eager_attention
    generator = torch.Generator().manual_seed(42)
    q = torch.randn(sum(q_lengths), 2, 4, generator=generator)
    k = torch.randn(sum(k_lengths), 2, 4, generator=generator)
    v = torch.randn(sum(k_lengths), 2, 4, generator=generator)
    q_cu = torch.tensor([0] + q_lengths).cumsum(0)
    k_cu = torch.tensor([0] + k_lengths).cumsum(0)
    actual = attention(q, k, v, q_cu, k_cu)
    expected = []
    for qi, ki, vi in zip(q.split(q_lengths), k.split(k_lengths), v.split(k_lengths)):
        weights = torch.softmax(qi.transpose(0, 1) @ ki.transpose(0, 1).transpose(-2, -1) / 2, dim=-1)
        expected.append((weights @ vi.transpose(0, 1)).transpose(0, 1).flatten(1))
    torch.testing.assert_close(actual, torch.cat(expected))


def test_eager_attention_does_not_mix_images():
    attention = _load_moonvit().eager_attention
    cu = torch.tensor([0, 1, 2])
    result = attention(torch.zeros(2, 1, 1), torch.zeros(2, 1, 1),
                       torch.tensor([1., 9.]).reshape(2, 1, 1), cu, cu)
    torch.testing.assert_close(result.flatten(), torch.tensor([1., 9.]))


@pytest.mark.parametrize('grids', [[(1, 8, 8), (1, 6, 10)], [(2, 6, 6), (1, 8, 8)]])
def test_small_eager_tower_matches_independent_media(grids):
    """无 checkpoint 的两层小模型验证完整 tower 的图片和视频隔离。"""
    moonvit = _load_moonvit()
    tower = moonvit.MoonViT3dModel(moonvit.VisionTowerConfig(_small_vision_config()), 'eager').eval()
    pixels, grid = _pixel_and_grid(grids, 'cpu', torch.float32)
    with torch.no_grad():
        actual = tower(pixels, grid)
        expected, offset = [], 0
        for index, (t, h, w) in enumerate(grids):
            count = t * h * w
            expected.extend(tower(pixels[offset:offset + count], grid[index:index + 1]))
            offset += count
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
