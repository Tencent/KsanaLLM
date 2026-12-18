# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Encoder 服务命令行入口
配置 `encoder_client: native` 或传入 `--config-json` 时启动 ksana_encoder.service，
否则启动插件编码服务 ksana_encoder.plugin_server。选定后才导入对应实现，入口本身不加载 torch。
已导入引擎的宿主进程应通过 EncoderConfig.command() 启动独立子进程，不直接调用 main。
"""

import argparse
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)


def _native_selected(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    # 关闭缩写并显式保留旧 CLI 的 --config，后端选择不能依赖缩写匹配。
    parser.add_argument('--config_file', '--config')
    parser.add_argument('--config-json')
    args, _ = parser.parse_known_args(argv)
    if args.config_json is not None:
        return True
    from ksana_encoder.config import selected
    return bool(args.config_file) and selected(args.config_file)


def main():
    """按配置选择 native 服务或插件编码服务"""
    if _native_selected(sys.argv[1:]):
        from ksana_encoder.service import main as native_main
        native_main(sys.argv[1:])
        return
    # start_encoder_processes 传入物理 GPU，须在 ksana_llm 导入 torch 前生效。
    encoder_gpu = os.environ.get("ENCODER_GPU")
    if encoder_gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = encoder_gpu
        if "XPU_VISIBLE_DEVICES" in os.environ:
            os.environ["XPU_VISIBLE_DEVICES"] = encoder_gpu
    from ksana_encoder.plugin_server import main as plugin_main
    plugin_main()


if __name__ == "__main__":
    if 'torch' in sys.modules and _native_selected(sys.argv[1:]):
        # python -m ksana_llm.ksana_encoder.encoder_server 已执行 LLM 父包；以脚本方式重新执行，保留 PID 和父进程监督。
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        environment['KSANA_ENCODER_VISIBLE_DEVICES'] = os.environ.get('ENCODER_GPU') or os.environ.get(
            'KSANA_ENCODER_VISIBLE_DEVICES', '')
        os.execve(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]], environment)
    main()
