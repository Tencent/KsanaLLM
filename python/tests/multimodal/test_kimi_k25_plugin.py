# Copyright 2026 Tencent Inc. All rights reserved.

import copy
import gc
import hashlib
import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import jinja2
import numpy as np
import pytest
import torch
from PIL import Image

PLUGIN_PATH = Path(__file__).parents[2] / 'ksana_plugin' / 'kimi_k25' / 'ksana_plugin.py'
spec = importlib.util.spec_from_file_location('_kimi_k25_plugin_test', PLUGIN_PATH)
plugin_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin_module)
Plugin = plugin_module.KsanaPlugin
PAD = 163605


def image_messages(**params):
    return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'image.png'}, **params}]}]


def bare_plugin():
    plugin = Plugin.__new__(Plugin)
    plugin.device = torch.device('cpu')
    plugin.precision = torch.bfloat16
    plugin.text_hidden_size = 8
    plugin.media_placeholder_token_id = PAD
    plugin.default_max_pixels = None
    plugin.enable_fast_image_processor = False
    plugin.model_path = '/synthetic/checkpoint'
    plugin.cache_hits = plugin.cache_misses = 0
    plugin._cache_metrics_lock = threading.Lock()
    return plugin


@pytest.mark.parametrize('name', ['max_pixels'])
@pytest.mark.parametrize('value', [True, False, 0, -1, 3.7, '32'])
def test_parameters_reject_invalid_types_before_media_io(name, value):
    messages = image_messages(**{name: value}) if name == 'max_pixels' else [
        {'role': 'user', 'content': [{'video_url': {'url': 'video.mp4'}, name: value}]}]
    with pytest.raises(ValueError, match='positive integer'):
        Plugin.convert_openai_messages(messages, None)


@pytest.mark.parametrize('fps', [0, -1, True, float('nan'), float('inf'), '1'])
def test_fps_rejects_invalid_values(fps):
    messages = [{'role': 'user', 'content': [{'video_url': {'url': 'video.mp4'}, 'fps': fps}]}]
    with pytest.raises(ValueError, match='does not support explicit fps'):
        Plugin.convert_openai_messages(messages, {})


def test_request_parameters_preserve_input_and_cap_server_budget():
    messages = image_messages(max_pixels=5000)
    original = copy.deepcopy(messages)
    normalized = Plugin.convert_openai_messages(messages, {'max_pixels': 8000}, 2000)
    assert normalized[0]['content'][0]['max_pixels'] == 2000
    assert messages == original
    assert Plugin.convert_openai_messages(messages, {'max_pixels': None})[0]['content'][0]['max_pixels'] == 5000
    with pytest.raises(TypeError, match='additional_params'):
        Plugin.convert_openai_messages(messages, [])


@pytest.mark.parametrize('additional_params', [{}, {'nframes': 2}])
def test_nframes_below_minimum_fails_before_video_io(additional_params):
    messages = [{'role': 'user', 'content': [{
        'type': 'video_url', 'video_url': {'url': 'unused'}, 'nframes': 3, 'min_frames': 5,
    }]}]
    with pytest.raises(ValueError, match='does not support explicit'):
        Plugin.convert_openai_messages(messages, additional_params)


@pytest.mark.parametrize('control', ['min_pixels', 'resized_height', 'resized_width'])
def test_undefined_resize_controls_are_explicitly_rejected(control):
    with pytest.raises(ValueError, match='does not support explicit'):
        Plugin.convert_openai_messages(image_messages(**{control: 28}), {})


@pytest.mark.parametrize('length', [1, 2, 3, 16, 131])
@pytest.mark.parametrize('offset', [0, 60, 61, 62, 63, 64])
def test_media_expansion_keeps_small_and_cross_block_spans_equal_length(length, offset):
    plugin = bare_plugin()
    tokens, starts = plugin._expand_media_pads([1] * offset + [PAD, 2], [length])
    assert starts == [offset]
    assert tokens == [1] * offset + [PAD] * length + [2]
    native = SimpleNamespace(input_tokens=[], input_refit_embedding=SimpleNamespace())
    embeddings = plugin._scatter_embeds({'embeds': torch.ones(length, 8, dtype=torch.bfloat16)}, starts, [length])
    plugin._write_to_ksana_input(native, tokens, starts, embeddings, [])
    assert not hasattr(native, 'kv_cache_shareable_token_num')
    assert native.input_refit_embedding.embedding_tensors[0].shape == (length, 8)
    assert native.input_refit_embedding.pos == starts


def test_mainline_native_input_needs_no_cache_a_field():
    native = SimpleNamespace(input_tokens=[1, 2], input_refit_embedding=SimpleNamespace(pos=[9]))
    Plugin._write_to_ksana_input(native, [PAD], [0], [], [])
    assert native.input_tokens == [PAD]
    assert native.input_refit_embedding.pos == [0]
    assert not hasattr(native, 'kv_cache_shareable_token_num')


@pytest.mark.parametrize('embedding', [torch.ones(1, 8), torch.ones(2, 8, dtype=torch.bfloat16),
                                       torch.ones(1, 7, dtype=torch.bfloat16), torch.ones(1, 8, 1)])
def test_bad_refit_shapes_and_dtypes_fail_before_writeback(embedding):
    with pytest.raises(RuntimeError):
        bare_plugin()._scatter_embeds({'embeds': embedding}, [0], [1])


def test_truncation_removes_complete_media_and_shifts_refit():
    grids = torch.tensor([[1, 2, 2], [1, 2, 4]])
    encoder = {'grid_thws': grids, 'pixel_values': torch.arange(12).reshape(12, 1), 'media_cache_keys': [11, 22]}
    tokens, starts, lengths, result = Plugin._truncate_media_inputs(
        [0, PAD, 2, PAD, PAD, 5], [1, 3], [1, 2], encoder, {'truncate_prompt_tokens': 3})
    assert tokens == [PAD, PAD, 5]
    assert starts == [0] and lengths == [2] and result['media_cache_keys'] == [22]
    assert torch.equal(result['pixel_values'], encoder['pixel_values'][4:])
    with pytest.raises(ValueError, match='split a media span'):
        Plugin._truncate_media_inputs([PAD, PAD, 5], [0], [2], result, {'truncate_prompt_tokens': 2})
    _, starts, lengths, result = Plugin._truncate_media_inputs(
        [PAD, PAD, 5], [0], [2], result, {'truncate_prompt_tokens': 1})
    assert starts == [] and lengths == [] and result == {}


def test_processor_packages_are_isolated_and_failed_imports_are_cleaned(tmp_path):
    modules_before = set(sys.modules)
    for name in ['a', 'b']:
        path = tmp_path / name
        path.mkdir()
        (path / 'helper.py').write_text(f'VALUE = "{name}"\n')
        (path / 'kimi_k25_processor.py').write_text('from .helper import VALUE\n')
    try:
        first = plugin_module._load_kimi_processor(str(tmp_path / 'a'))
        second = plugin_module._load_kimi_processor(str(tmp_path / 'b'))
        assert first.VALUE == 'a' and second.VALUE == 'b' and first is not second
        assert plugin_module._load_kimi_processor(str(tmp_path / 'a' / '..' / 'a')) is first
        failure = tmp_path / 'failure'
        failure.mkdir()
        (failure / 'helper.py').write_text('VALUE = 1\n')
        (failure / 'kimi_k25_processor.py').write_text('from .helper import VALUE\nraise ValueError("broken")\n')
        pkg_name = '_kimi_k25_pkg_' + hashlib.sha256(str(failure.resolve()).encode()).hexdigest()
        with pytest.raises(ValueError, match='broken'):
            plugin_module._load_kimi_processor(str(failure))
        assert not any(name == pkg_name or name.startswith(pkg_name + '.') for name in sys.modules)
        (failure / 'kimi_k25_processor.py').write_text('from .helper import VALUE\n')
        assert plugin_module._load_kimi_processor(str(failure)).VALUE == 1
    finally:
        for name in set(sys.modules) - modules_before:
            if name.startswith('_kimi_k25_pkg_'):
                del sys.modules[name]


def test_plugin_ignores_other_plugins_modeling_module(monkeypatch):
    monkeypatch.setitem(sys.modules, 'modeling', SimpleNamespace(build_vision_model='wrong'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.build_vision_model)
    assert module.build_vision_model.__module__.startswith('_ksana_kimi_k25_modeling_')


@pytest.mark.parametrize('channels', [1, 3])
def test_high_bit_depth_decode_matches_checkpoint_pil_rgb(tmp_path, channels):
    import cv2
    shape = (56, 56) if channels == 1 else (56, 56, channels)
    pixels = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) * 17
    path = tmp_path / f'uint16_{channels}.png'
    assert cv2.imwrite(str(path), pixels)
    expected = np.asarray(Image.open(path).convert('RGB'))
    assert np.array_equal(Plugin._decode_local_image_cv(str(path)), expected)


def test_fast_decode_falls_back_to_pil_for_formats_opencv_cannot_read(tmp_path):
    path = tmp_path / 'image.gif'
    Image.fromarray(np.arange(56 * 56 * 3, dtype=np.uint8).reshape(56, 56, 3)).save(path)
    expected = np.asarray(Image.open(path).convert('RGB'))
    assert np.array_equal(Plugin._decode_local_image_cv(str(path)), expected)


class VideoProcessor:
    media_proc_cfg = {'sample_fps': 2, 'temporal_merge_kernel_size': 4, 'timestamp_mode': 'test',
                      'max_num_frames_each_video': None}

    @staticmethod
    def make_chunk_prompt(timestamp):
        return f'{timestamp}:PAD'

    @staticmethod
    def split_video_chunks(video):
        return [{'type': 'video_chunk', 'video_chunk': [], 'prompt': 'checkpoint default'}]


def setup_video_helpers(monkeypatch):
    module = sys.modules[VideoProcessor.__module__]
    calls = []
    monkeypatch.setattr(module, 'VideoReader', object, raising=False)
    monkeypatch.setattr(
        module, 'get_video_meta', lambda video: SimpleNamespace(num_frames=100, fps=25.0), raising=False)
    monkeypatch.setattr(module, 'timestamp_as_str', lambda timestamp, mode: str(timestamp), raising=False)
    monkeypatch.setattr(
        module, 'resampling',
        lambda video, ids: calls.append(ids) or [Image.new('RGB', (28, 28)) for _ in ids], raising=False)
    plugin = bare_plugin()
    plugin.image_processor = VideoProcessor()
    return plugin, calls, module


def test_video_uses_checkpoint_default_flow(monkeypatch):
    plugin, calls, _ = setup_video_helpers(monkeypatch)
    chunks = plugin._split_video_chunks({'type': 'video', 'video': 'unused'})
    assert chunks[0]['prompt'] == 'checkpoint default'
    assert calls == []


def test_missing_video_dependency_fails_before_metadata_or_decode(monkeypatch):
    plugin, calls, module = setup_video_helpers(monkeypatch)
    monkeypatch.setattr(module, 'VideoReader', None)
    monkeypatch.setattr(module, 'get_video_meta', lambda video: pytest.fail('metadata called'))
    with pytest.raises(ImportError, match='mecord'):
        plugin._split_video_chunks({'type': 'video', 'video': 'unused'})
    assert calls == []


class TinyTokenizer:
    def apply_chat_template(self, conversation, tools, chat_template, tokenize, **kwargs):
        assert tokenize is False
        return jinja2.Environment().from_string(chat_template).render(messages=conversation, tools=tools, **kwargs)

    def __call__(self, text, return_tensors, add_special_tokens=True):
        self.last_text = text
        self.last_add_special_tokens = add_special_tokens
        ids = [PAD if item == 'PAD' else 1 for item in text.split()]
        return {'input_ids': torch.tensor([ids])}


class ImageProcessor:
    media_proc_cfg = {'patch_size': 14}

    def preprocess(self, medias, return_tensors):
        return {'grid_thws': torch.tensor([[1, 2, 2]] * len(medias)),
                'pixel_values': torch.ones(len(medias) * 4, 3, 14, 14)}


def rendering_plugin():
    plugin = bare_plugin()
    plugin.tokenizer = TinyTokenizer()
    plugin.image_processor = ImageProcessor()
    plugin.processor = SimpleNamespace(video_placeholder='VIDEO', update_raw_text=lambda text, prompts: text)
    return plugin


def test_real_template_helper_consumes_tools_thinking_and_final_tokenization():
    plugin = rendering_plugin()
    options = {'template_kwargs': {'chat_template': "{{ tools[0]['function']['name'] }} {{ thinking }} PAD END",
                                   'tools': [{'function': {'name': 'lookup'}}], 'thinking': False},
               'add_special_tokens': False, 'max_model_len': 16, 'max_tokens': 2}
    tokens, encoder, context = plugin._prepare_inputs(image_messages(), None, options)
    assert plugin.tokenizer.last_text == 'lookup False PAD END'
    assert plugin.tokenizer.last_add_special_tokens is False
    assert tokens == [1, 1, PAD, 1] and context['vision_srt'] == [2]
    assert encoder['grid_thws'].tolist() == [[1, 2, 2]]
    options['max_model_len'] = 5
    with pytest.raises(ValueError, match='context length'):
        plugin._prepare_inputs(image_messages(), None, options)


def test_image_budget_is_checked_against_final_patch_layout():
    plugin = rendering_plugin()
    options = {'template_kwargs': {'chat_template': 'PAD END', 'tools': []}}
    plugin._prepare_inputs(image_messages(max_pixels=784), {}, options)
    with pytest.raises(ValueError, match='patch layout exceeds max_pixels'):
        plugin._prepare_inputs(image_messages(max_pixels=783), {}, options)


def test_initialization_leaves_readonly_configuration_unchanged(tmp_path, monkeypatch):
    config_path = tmp_path / 'readonly.yaml'
    content = ('reserved_device_memory_ratio: 0.03\n'
               'model_spec:\n  plugin_model:\n    max_pixels: 8000\n'
               '    enable_fast_image_processor: true\n    require_memory_efficient_attention: false\n')
    config_path.write_text(content)
    config_path.chmod(0o444)
    plugin = bare_plugin()
    processor = SimpleNamespace(__package__='_kimi_init_test', KimiK25Processor=lambda **kwargs: object())
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: PAD)

    class Encoder:
        text_hidden_size = 8

        def load_weights(self, *args, **kwargs):
            pass

        # 仿真 torch.nn.Module.to 接口。
        def to(self, **kwargs):  # pylint: disable=invalid-name
            return self

        def eval(self):
            return self

    monkeypatch.setattr(plugin_module, '_load_kimi_processor', lambda path: processor)
    monkeypatch.setitem(sys.modules, '_kimi_init_test.media_utils', SimpleNamespace())
    monkeypatch.setattr(
        plugin_module, 'AutoTokenizer', SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer))
    monkeypatch.setattr(
        plugin_module, 'AutoImageProcessor', SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()))
    monkeypatch.setattr(plugin_module, 'build_vision_model', lambda *args, **kwargs: Encoder())
    monkeypatch.setattr(plugin_module, 'free_cache', lambda: None)
    monkeypatch.setattr(plugin, '_install_max_pixels_support', lambda: None)
    # Catch all writes regardless of root's ability to bypass the file mode.
    monkeypatch.setattr(Path, 'write_text', lambda *args, **kwargs: pytest.fail('configuration write attempted'))
    import builtins
    original_open = builtins.open

    def read_only_open(file, mode='r', *args, **kwargs):
        if str(file) == str(config_path) and any(flag in mode for flag in 'wax+'):
            pytest.fail('configuration write attempted')
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', read_only_open)
    thresholds = gc.get_threshold()
    frozen = gc.get_freeze_count()
    monkeypatch.setattr(gc, 'freeze', lambda: pytest.fail('plugin must not freeze process objects'))
    monkeypatch.setattr(gc, 'set_threshold', lambda *args: pytest.fail('plugin must not change GC thresholds'))
    plugin.init_plugin(preprocess=True, model_path=str(tmp_path), config_file=str(config_path))
    assert gc.get_threshold() == thresholds
    assert gc.get_freeze_count() == frozen
    assert plugin.default_max_pixels == 8000
    assert plugin.enable_fast_image_processor is True
    assert plugin.require_memory_efficient_attention is False
    assert config_path.read_text() == content
    assert config_path.stat().st_mode & 0o222 == 0


def test_conflicting_frame_controls_fail_before_decode():
    messages = [{'role': 'user', 'content': [{'video_url': 'unused', 'fps': 1, 'nframes': 3}]}]
    with pytest.raises(ValueError, match='does not support explicit'):
        Plugin.convert_openai_messages(messages, {})
    messages[0]['content'][0] = {'video_url': 'unused', 'min_frames': 5, 'max_frames': 3}
    with pytest.raises(ValueError, match='does not support explicit'):
        Plugin.convert_openai_messages(messages, {})


def test_direct_engine_call_keeps_tokenizer_defaults():
    plugin = rendering_plugin()
    plugin.tokenizer.get_chat_template = lambda: 'PAD END'
    plugin._prepare_inputs(image_messages(), None)
    assert plugin.tokenizer.last_add_special_tokens is True


def test_mainline_embedding_lru_preserves_media_order_and_isolation():
    from libtorch_serving import EmbeddingStore
    plugin = bare_plugin()
    plugin.embedding_store = EmbeddingStore(4096)
    plugin.cache_hits = plugin.cache_misses = 0
    assert not hasattr(plugin.embedding_store, 'stats')
    plugin.embedding_store.put(11, {'embeds': torch.full((1, 8), 7, dtype=torch.bfloat16)})
    calls = []

    def encode(pixels, grids):
        calls.append((pixels.clone(), grids.clone()))
        return torch.cat([torch.full(((int(g[1]) // 2) * (int(g[2]) // 2), 8), int(g[2]),
                                     dtype=torch.bfloat16) for g in grids])

    plugin._encode_uncached = encode
    inputs = {'pixel_values': torch.arange(12).reshape(-1, 1),
              'grid_thws': torch.tensor([[1, 2, 4], [1, 2, 2]]), 'media_cache_keys': [22, 11]}
    media_embeds = plugin.encode(inputs)['media_embeds']
    assert [span[:, 0].tolist() for span in media_embeds] == [[4, 4], [7]]
    assert len(calls) == 1 and calls[0][0].shape[0] == 8
    assert media_embeds[0].data_ptr() == plugin.embedding_store.get(22)['embeds'].data_ptr()
    assert media_embeds[1].data_ptr() == plugin.embedding_store.get(11)['embeds'].data_ptr()
    assert plugin.embedding_store.get(11)['embeds'][0, 0] == 7
    assert plugin.embedding_store.put(33, {'embeds': torch.ones(100, 8)})['embeds'].shape == (100, 8)


def run_after_encode(enabled, keys, counts=(2, 3)):
    plugin = bare_plugin()
    tokens, starts = plugin._expand_media_pads([1, PAD, 2, PAD, 3], list(counts))
    context = {'input_tokens': tokens, 'vision_srt': starts, 'num_tokens_list': list(counts),
               'media_cache_keys': keys}
    embeds = torch.zeros(sum(counts), plugin.text_hidden_size, dtype=plugin.precision)
    native_input = SimpleNamespace(input_refit_embedding=SimpleNamespace())
    plugin.preprocess_after_encode({'embeds': embeds}, context, ksana_python_input=native_input,
                                   enable_mm_prefix_cache=enabled)
    return native_input, starts


def test_prefix_cache_rewrites_each_media_span_to_its_key_pad():
    from mm_prefix_cache import MM_PAD_SHIFT_VALUE, pad_values
    native_input, starts = run_after_encode(True, [11, 22])
    assert native_input.input_refit_embedding.pos == starts == [1, 4]
    assert native_input.input_tokens == [1, *pad_values(11, 2), 2, *pad_values(22, 3), 3]
    assert all(token >= MM_PAD_SHIFT_VALUE for token in native_input.input_tokens[1:3])


@pytest.mark.parametrize('enabled', [False, None])
def test_prefix_cache_off_keeps_media_placeholders(enabled):
    native_input, _ = run_after_encode(enabled, [11, 22])
    assert native_input.input_tokens == [1, PAD, PAD, 2, PAD, PAD, PAD, 3]


def test_prefix_cache_rejects_missing_media_keys():
    from mm_prefix_cache import MmPrefixCacheError
    with pytest.raises(MmPrefixCacheError, match='content hash count'):
        run_after_encode(True, [11])


def test_media_cache_keys_follow_prompt_truncation():
    pixels = torch.arange(8, dtype=torch.bfloat16).reshape(-1, 1)
    encode_input = {'pixel_values': pixels, 'grid_thws': torch.tensor([[1, 2, 2], [1, 2, 2]]),
                    'media_cache_keys': [11, 22]}
    tokens, starts, counts, kept = Plugin._truncate_media_inputs(
        [PAD, 5, PAD, 6], [0, 2], [1, 1], encode_input, {'truncate_prompt_tokens': 2})
    assert (tokens, starts, counts, kept['media_cache_keys']) == ([PAD, 6], [0], [1], [22])


def test_fa3_attention_matches_checkpoint_contract(monkeypatch):
    modeling = plugin_module._modeling_module
    moonvit = modeling._moonvit
    calls = []

    def fake_varlen(query, k, value, **kwargs):
        calls.append(kwargs)
        return query + value, torch.zeros(1)

    monkeypatch.setattr(moonvit, '_vit_fa3_varlen', fake_varlen)
    query, k, value = (torch.randn(5, 2, 4) for _ in range(3))
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)
    out = moonvit.fa3_multihead_attention(
        query, k, value, cu_seqlens, cu_seqlens, torch.tensor(3), torch.tensor(3), deterministic=True)
    assert out.shape == (5, 8)
    torch.testing.assert_close(out, (query + value).flatten(start_dim=-2))
    assert calls[0]['max_seqlen_q'] == 3 and type(calls[0]['max_seqlen_q']) is int
    assert calls[0]['causal'] is False and 'deterministic' not in calls[0]


def test_fa3_request_without_kernel_fails_before_checkpoint_import(monkeypatch):
    modeling = plugin_module._modeling_module
    monkeypatch.setattr(modeling, '_HAS_VIT_FA3', False)
    with pytest.raises(RuntimeError, match='no FA3 kernel is available'):
        modeling.build_vision_model('/synthetic/checkpoint', attn_implementation='flash_attention_3')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_fa3_attention_matches_fa2_on_moonvit_head_dim():
    modeling = plugin_module._modeling_module
    moonvit = modeling._moonvit
    flash_attn = pytest.importorskip('flash_attn')
    if not modeling._HAS_VIT_FA3:
        pytest.skip('no FA3 kernel available')
    torch.manual_seed(0)
    lengths = [4, 1, 300, 37]
    cu_seqlens = torch.tensor([0, *np.cumsum(lengths)], dtype=torch.int32, device='cuda')
    # MoonViT: 16 heads x 72 head_dim (1152 hidden).
    query, k, value = (torch.randn(sum(lengths), 16, 72, dtype=torch.bfloat16, device='cuda') for _ in range(3))
    max_seqlen = torch.tensor(max(lengths))
    out = moonvit.fa3_multihead_attention(query, k, value, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
    ref = flash_attn.flash_attn_varlen_func(
        query, k, value, cu_seqlens, cu_seqlens, max(lengths), max(lengths), causal=False)
    torch.testing.assert_close(out, ref.flatten(start_dim=-2), atol=1e-2, rtol=1e-2)


def test_parallel_resize_matches_pillow():
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (900, 1500, 3), dtype=np.uint8))
    for size in [(1000, 600), (1500, 437), (733, 900), (1, 1), (1499, 899)]:
        expected = np.asarray(image.resize(size, resample=Image.Resampling.BICUBIC))
        assert np.array_equal(plugin_module._resize_bicubic(image, size), expected), size


def test_fast_decode_matches_pil_for_cmyk_jpeg(tmp_path):
    path = tmp_path / 'cmyk.jpg'
    Image.fromarray(np.arange(56 * 56 * 3, dtype=np.uint8).reshape(56, 56, 3)).convert('CMYK').save(path)
    expected = np.asarray(Image.open(path).convert('RGB'))
    assert np.array_equal(Plugin._decode_local_image_cv(str(path)), expected)


def test_fast_image_path_matches_checkpoint_math(tmp_path):
    rng = np.random.default_rng(1)
    path = tmp_path / 'image.png'
    source = Image.fromarray(rng.integers(0, 256, (900, 1500, 3), dtype=np.uint8))
    source.save(path)
    resize = {'new_width': 1000, 'new_height': 600, 'pad_width': 8, 'pad_height': 16}
    plugin = bare_plugin()
    plugin.image_processor = SimpleNamespace(media_proc_cfg={
        'patch_size': 14, 'image_mean': [0.5] * 3, 'image_std': [0.5] * 3, 'in_patch_limit': 16384,
        'merge_kernel_size': 2, 'patch_limit_on_one_side': 512, 'fixed_output_tokens': None})
    plugin._media_utils = SimpleNamespace(navit_resize_image=lambda *args: resize)
    result = plugin._process_local_images_torch([{'type': 'image', 'image': str(path)}])
    # Checkpoint order: resize, pad, normalize in float, then patchify.
    pixels = np.pad(np.asarray(source.resize((1000, 600), resample=Image.Resampling.BICUBIC)),
                    ((0, 16), (0, 8), (0, 0)))
    pixels = ((pixels / 255.0).astype(np.float32) - np.array([0.5] * 3)) * (1.0 / np.array([0.5] * 3))
    patches = pixels.astype(np.float32).reshape(1, 44, 14, 72, 14, 3).transpose(0, 1, 3, 5, 2, 4)
    expected = torch.from_numpy(patches.reshape(-1, 3, 14, 14)).to(torch.bfloat16)
    assert torch.equal(result['pixel_values'], expected)
    assert result['grid_thws'].tolist() == [[1, 44, 72]]
    # Keys follow file content (request temp files get fresh names) and the pixel budget.
    copy_path = tmp_path / 'copy.png'
    copy_path.write_bytes(path.read_bytes())
    again = plugin._process_local_images_torch([{'type': 'image', 'image': str(copy_path)}])
    budget = plugin._process_local_images_torch([{'type': 'image', 'image': str(path), 'max_pixels': 10 ** 6}])
    assert again['media_cache_keys'] == result['media_cache_keys'] != budget['media_cache_keys']


class TikTokenTokenizer:
    """Slow-tokenizer stand-in: HF splits on added tokens and encodes the rest."""
    split_special_tokens = False
    added_tokens_encoder = {'<a>': 7, '<ab>': 8}
    added_tokens_decoder = {i: SimpleNamespace(lstrip=False, rstrip=False, single_word=False) for i in (7, 8)}
    decoder = {0: 'x', 1: 'y', 7: '<a>', 8: '<ab>'}
    encoder = {'x': 0, 'y': 1}

    def __init__(self, slow_bias=0):
        self.slow_bias = slow_bias
        self.slow_calls = 0

    @staticmethod
    def build_inputs_with_special_tokens(ids):
        return ids

    @staticmethod
    def encode(text):
        return [ord(char) % 2 for char in text]

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        import re
        self.slow_calls += 1
        ids = []
        for index, piece in enumerate(re.split('(<ab>|<a>)', text)):
            ids += [self.added_tokens_encoder[piece] + self.slow_bias] if index % 2 else self.encode(piece)
        return {'input_ids': torch.tensor([ids]) if return_tensors else ids}


@pytest.mark.parametrize('slow_bias, fast', [(0, True), (1, False)])
def test_prompt_tokenizer_uses_added_token_split_only_when_exact(slow_bias, fast):
    plugin = bare_plugin()
    plugin.tokenizer = TikTokenTokenizer(slow_bias)
    plugin._setup_prompt_tokenizer()
    assert (plugin._added_token_split is not None) is fast
    calls = plugin.tokenizer.slow_calls
    text = 'xy<ab><a>yx<a'
    ids = plugin._tokenize_prompt(text, {'add_special_tokens': False})
    assert ids == plugin.tokenizer(text)['input_ids']
    assert (plugin.tokenizer.slow_calls == calls + 1) is fast


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_vision_worker_packs_queued_media_and_isolates_failures():
    started, gate = threading.Event(), threading.Event()
    calls = []

    def model(pixels, grids):
        calls.append(grids.tolist())
        if len(calls) == 1:
            started.set()
            gate.wait(5)
        values = pixels[:, 0, 0, 0].float()
        if (values < 0).any():
            raise RuntimeError('bad media')
        rows, offset = [], 0
        for frames, height, width in grids.tolist():
            rows.append(values[offset].expand((height // 2) * (width // 2), 4))
            offset += frames * height * width
        return torch.cat(rows)

    worker = plugin_module._modeling_module.VisionEncodeWorker(
        model, 'cuda', torch.bfloat16, max_batch_patches=16)

    def submit(value):
        out = torch.empty(2, 4, dtype=torch.bfloat16)
        pixels = torch.full((8, 3, 2, 2), float(value), dtype=torch.bfloat16)
        return worker.submit(pixels, torch.tensor([1, 2, 4]), out), out

    # Queue the rest while the first forward runs: 2 and -1 fill the 16-patch
    # budget together, fail as a pack and are retried alone; 3 runs by itself.
    submitted = [submit(1)]
    assert started.wait(5)
    submitted += [submit(value) for value in (2, -1, 3)]
    gate.set()
    for value, (future, out) in zip((1, 2, -1, 3), submitted):
        if value < 0:
            with pytest.raises(RuntimeError, match='bad media'):
                future.result(5)
        else:
            future.result(5)
            assert out.eq(value).all()
    assert [len(grids) for grids in calls] == [1, 2, 1, 1, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_vision_worker_failure_does_not_leave_requests_waiting():
    worker = plugin_module._modeling_module.VisionEncodeWorker(
        None, torch.device('cuda', torch.cuda.device_count()), torch.bfloat16)
    for _ in range(2):
        future = worker.submit(torch.zeros(4, 3, 2, 2), torch.tensor([1, 2, 2]), torch.empty(1, 4))
        with pytest.raises(RuntimeError, match='vision worker stopped'):
            future.result(5)


@pytest.mark.parametrize('scenario', ['same_key', 'different_keys', 'mixed_hits'])
def test_real_preprocess_concurrent_requests_keep_outputs_and_metrics_independent(tmp_path, scenario):
    """真实预处理和缓存配合 CPU 编码替身，验证并发 miss、hit 和容量淘汰。"""
    from libtorch_serving import EmbeddingStore

    from .utils import PythonInput

    paths = []
    for value in (3, 7, 11):
        path = tmp_path / f'{value}.png'
        Image.new('RGB', (28, 28), (value, value, value)).save(path)
        paths.append(str(path))
    plugin = rendering_plugin()
    capacity = 4096
    plugin.embedding_store = EmbeddingStore(capacity)

    class LocalProcessor:
        media_proc_cfg = {'patch_size': 14}

        def preprocess(self, medias, return_tensors):
            values = []
            for media in medias:
                with Image.open(media['image']) as image:
                    values.append(float(image.getpixel((0, 0))[0]))
            return {'grid_thws': torch.tensor([[1, 2, 2]] * len(medias)),
                    'pixel_values': torch.tensor(values).repeat_interleave(4).reshape(-1, 1)}

    plugin.image_processor = LocalProcessor()
    barrier = threading.Barrier(2)
    synchronize = False

    def encode(pixels, grids):
        if synchronize:
            barrier.wait(timeout=10)
        return torch.stack([chunk[0, 0].expand(8) for chunk in pixels.split(4)]).to(torch.bfloat16)

    plugin._encode_uncached = encode

    def request(media_paths):
        native = PythonInput()
        messages = [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': path}} for path in media_paths]}]
        original = copy.deepcopy(messages)
        plugin.preprocess(ksana_python_input=native, messages=messages,
                          chat_template_options={'template_kwargs': {
                              'chat_template': ' '.join(['PAD'] * len(media_paths)) + ' END', 'tools': []}})
        assert messages == original
        return native

    if scenario == 'mixed_hits':
        request([paths[0]])
        media_groups = [[paths[0], paths[1]], [paths[2], paths[0]]]
        expected_values, expected_counts = [[3, 7], [11, 3]], (2, 3)
    elif scenario == 'same_key':
        media_groups, expected_values, expected_counts = [[paths[0]], [paths[0]]], [[3], [3]], (0, 2)
    else:
        media_groups, expected_values, expected_counts = [[paths[0]], [paths[1]]], [[3], [7]], (0, 2)
    synchronize = True
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(request, group) for group in media_groups]
        outputs = [future.result(timeout=15) for future in futures]
    for native, values in zip(outputs, expected_values):
        assert native.input_tokens == [PAD] * len(values) + [1]
        assert native.input_refit_embedding.pos == list(range(len(values)))
        for embedding, value in zip(native.input_refit_embedding.embedding_tensors, values):
            assert embedding.shape == (1, 8)
            assert embedding.eq(value).all()
    assert (plugin.cache_hits, plugin.cache_misses) == expected_counts
    assert plugin.embedding_store.size() <= capacity
    # Cached embeddings are immutable shared views; removing one request leaves the others valid.
    outputs[0] = None
    for embedding, value in zip(outputs[1].input_refit_embedding.embedding_tensors, expected_values[1]):
        assert embedding.eq(value).all()
    synchronize = False
    again = request(media_groups[1])
    for embedding, value in zip(again.input_refit_embedding.embedding_tensors, expected_values[1]):
        assert embedding.eq(value).all()


def test_concurrent_cache_metrics_count_every_access():
    from libtorch_serving import EmbeddingStore
    plugin = bare_plugin()
    plugin.embedding_store = EmbeddingStore(4096)
    barrier = threading.Barrier(8)

    def record():
        barrier.wait(timeout=10)
        for _ in range(50):
            plugin._record_cache_access(1, 2)

    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(record) for _ in range(8)]
        for future in futures:
            future.result(timeout=15)
    assert (plugin.cache_hits, plugin.cache_misses) == (400, 800)
