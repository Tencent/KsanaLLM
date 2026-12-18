# Copyright 2026 Tencent Inc. All rights reserved.
#
# ==============================================================================
"""Unit tests for multimodal prefix-cache pad ids. No GPU and no plugin load."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from ksana_plugin.mm_prefix_cache import (MM_PAD_SHIFT_VALUE, MmPrefixCacheError, content_hash_from_bytes,  # noqa: E402
                                          hash_image_vision_infos, maybe_replace_image_prefix, pad_values,
                                          replace_image_spans, should_reraise_preprocess_error)


class MmPrefixCacheTest(unittest.TestCase):
    def test_cross_language_golden_vectors(self):
        path = os.path.join(os.path.dirname(__file__), "fixtures", "mm_prefix_cache_v1.json")
        with open(path, encoding="utf-8") as source:
            golden = json.load(source)
        for media in golden["raw_media"]:
            self.assertEqual(content_hash_from_bytes(media["text"].encode()), int(media["content_hash"]))
        for vector in golden["vectors"]:
            expected = vector["tokens"]
            before = list(expected)
            spans, hashes = [], []
            for image in vector["images"]:
                start, count = image["start"], image["count"]
                spans.append((start, start + count - 1))
                hashes.append(int(image["content_hash"]))
                before[start: start + count] = [10] * count
            self.assertEqual(replace_image_spans(before, spans, hashes), expected, vector["name"])
            value = 0
            for index, token in enumerate(expected):
                value ^= (token + 0x9e3779b9 + (value << 6) + (value >> 2)) & ((1 << 64) - 1)
                if (index + 1) % vector["block_size"] == 0:
                    self.assertEqual(str(value), vector["prefix_hashes"][(index + 1) // vector["block_size"] - 1])
            self.assertEqual(str(value), vector["full_hash"])

    def test_every_hash_bit_and_signed_range(self):
        for bit in range(64):
            self.assertNotEqual(pad_values(0, 3), pad_values(1 << bit, 3))
        self.assertEqual(pad_values((1 << 64) - 1, 0), [])
        self.assertTrue(all((1 << 30) <= token < (1 << 31) for token in pad_values((1 << 64) - 1, 9)))

    def test_two_images_get_distinct_pads(self):
        hash_a = content_hash_from_bytes(b"image-a")
        hash_b = content_hash_from_bytes(b"image-b")
        self.assertNotEqual(hash_a, hash_b)
        tokens = [1, 10, 10, 2, 10, 10, 10, 3]
        out = replace_image_spans(tokens, [(1, 2), (4, 6)], [hash_a, hash_b])
        pad_a = pad_values(hash_a, 2)
        pad_b = pad_values(hash_b, 3)
        self.assertNotEqual(pad_a, pad_b)
        self.assertEqual(out, [1, *pad_a, 2, *pad_b, 3])
        self.assertLess(MM_PAD_SHIFT_VALUE + (1 << 30) - 1, 2**31)
        for value in (*pad_a, *pad_b):
            self.assertGreaterEqual(value, MM_PAD_SHIFT_VALUE)
            self.assertLess(value, 2**31)

    def test_disabled_flag_keeps_image_token_id(self):
        tokens = [1, 10, 10, 2]
        out = maybe_replace_image_prefix(False, tokens, [1], [2], 10, None)
        self.assertEqual(out, tokens)

    def test_missing_hash_raises(self):
        with self.assertRaises(MmPrefixCacheError):
            replace_image_spans([10, 10], [(0, 1)], None)
        with self.assertRaises(MmPrefixCacheError):
            replace_image_spans([10, 10], [(0, 1)], [None])
        err = MmPrefixCacheError("missing")
        self.assertTrue(should_reraise_preprocess_error(err))
        self.assertFalse(should_reraise_preprocess_error(RuntimeError("other")))

        class DuplicateMmPrefixCacheError(Exception):
            """另一份模块加载出来的同名异常。"""

        DuplicateMmPrefixCacheError.__name__ = "MmPrefixCacheError"
        self.assertTrue(should_reraise_preprocess_error(DuplicateMmPrefixCacheError("other module")))

    def test_hash_uses_file_bytes_not_resized_pixels(self):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"raw-bytes")
            path = tmp.name
        try:
            hashed = hash_image_vision_infos([{"image": path}])
            self.assertEqual(hashed, [content_hash_from_bytes(b"raw-bytes")])
        finally:
            os.remove(path)

    def test_video_span_gets_its_own_pad(self):
        video_hash = content_hash_from_bytes(b"video-a")
        tokens = [1, 9, 9, 10, 10]
        out = maybe_replace_image_prefix(True, tokens, [1], [2], 9, [video_hash])
        self.assertEqual(out[1:3], pad_values(video_hash, 2))
        self.assertEqual(out[3:5], [10, 10])
        self.assertNotEqual(pad_values(video_hash, 2), pad_values(content_hash_from_bytes(b"video-b"), 2))

    def test_image_replace_leaves_other_modality_tokens(self):
        tokens = [1, 9, 9, 10, 10]
        out = maybe_replace_image_prefix(True, tokens, [1, 3], [2, 4], 10, [content_hash_from_bytes(b"only-image")])
        self.assertEqual(out[1:3], [9, 9])
        self.assertEqual(out[3:5], pad_values(content_hash_from_bytes(b"only-image"), 2))


if __name__ == "__main__":
    unittest.main()
