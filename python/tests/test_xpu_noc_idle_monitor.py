# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""P800 KLRM NOC idle 内核日志巡检的单测。

覆盖三件事：
  1. 内核日志行解析：命中 `wait_for_noc_idle() timeout` 并取到 PCI 地址；
  2. PCI 与 xpu-smi 卡号对应：xpu-smi 的 Bus-Id 与内核日志的 PCI 归一化后能对上；
  3. 退出决策：故障卡属于本进程才退，属于同机其它实例时只记日志。

注意：本文件的 PCI 地址、卡号、机型全部是构造的假数据（domain 依次 1..4），
不要贴任何现网机器的 `xpu-smi` / 内核日志原始输出——格式用合成样本表达即可。
"""

import os
import time

import pytest

from utilize import xpu_noc_idle_monitor as monitor_module
from utilize.xpu_noc_idle_monitor import (
    XpuNocIdleMonitor,
    match_noc_idle_timeout,
    normalize_pci_key,
    parse_bus_id,
    parse_visible_devices,
    parse_xpu_smi_cards,
    parse_xpu_smi_machine_readable,
    read_visible_device_indexes,
    strip_kmsg_header,
)

# kl3 驱动的 NOC idle 超时日志格式（PCI 地址为构造值）。
NOC_IDLE_LINE = (
    "KLRM: (PCI:0003:03:00): [XPUW] kl3_wait_for_noc_idle() timeout, val= 00000007 "
    "mask= 00000008 reg0228= 007ff000"
)

# 命中该日志的卡号（fixture_cards 的第 3 张卡，index=2）。
OUR_CARD_PCI_KEY = "0003:03:00"

# 本机不存在的 PCI 地址，用于"不在卡表里"的用例。
UNKNOWN_PCI_KEY = "0009:09:00"

# `xpu-smi -m` 机器可读输出：每卡一行，第 0 列 PCI、第 1 列 board_id，其余列与建表无关。
# 合成的 4 卡样本：卡号 0..3 分别落在 domain 1..4 的 01/02/03/04 号总线上。
XPU_SMI_MACHINE_OUTPUT = """\
00000001:01:00.0 0 0  40 0 0 0 90 1400 1400 "TEST-MODEL" 0
00000002:02:00.0 1 1  41 0 0 0 91 1400 1400 "TEST-MODEL" 0
00000003:03:00.0 2 2  42 0 0 0 92 1400 1400 "TEST-MODEL" 0
00000004:04:00.0 3 3  43 0 0 0 93 1400 1400 "TEST-MODEL" 0
"""

# `xpu-smi` ASCII 表格输出（老版本不支持 -m 时的退路）：只保留待解析的两列。
XPU_SMI_TABLE_OUTPUT = """\
+-------------------------------+----------------------+----------------------+
| XPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
|===============================+======================+======================|
|   0  TEST-MODEL       N/A   | 00000001:01:00.0 N/A |                    0 |
+-------------------------------+----------------------+----------------------+
|   1  TEST-MODEL       N/A   | 00000002:02:00.0 N/A |                    0 |
+-------------------------------+----------------------+----------------------+
|   2  TEST-MODEL       N/A   | 00000003:03:00.0 N/A |                    0 |
+-------------------------------+----------------------+----------------------+
|   3  TEST-MODEL       N/A   | 00000004:04:00.0 N/A |                    0 |
+-------------------------------+----------------------+----------------------+
"""


def noc_idle_line(pci_key, tag="kl3"):
    """按驱动格式拼一条 NOC idle 超时日志，便于用例指定任意 PCI 地址。"""
    return (f"KLRM: (PCI:{pci_key}): [XPUW] {tag}_wait_for_noc_idle() timeout, "
            f"val= 00000007 mask= 00000008")


@pytest.fixture(name="cards")
def fixture_cards():
    """4 张合成卡的卡表（走老版本表格解析路径）。"""
    return parse_xpu_smi_cards(XPU_SMI_TABLE_OUTPUT)


@pytest.fixture(name="monitor")
def fixture_monitor(cards):
    """未启动线程、只装好卡表的巡检器：卡表与可见卡由用例注入。"""
    instance = XpuNocIdleMonitor()
    instance._set_cards(cards)  # pylint: disable=protected-access
    instance._visible_indexes = [0, 1, 2, 3]  # pylint: disable=protected-access
    return instance


def test_normalize_pci_key_pads_and_lowercases():
    assert normalize_pci_key("0", "0a", "0") == "0000:0a:00"
    assert normalize_pci_key("0001", "bb", "00") == "0001:bb:00"
    # 非十六进制直接判为无法定位，交给调用方按未知处理。
    assert normalize_pci_key("zz", "1c", "00") == ""


def test_parse_bus_id_matches_kernel_format(cards):
    assert parse_bus_id("00000001:01:00.0") == "0001:01:00"
    # 大写十六进制要归一化成小写，才能与内核日志比较。
    assert parse_bus_id("0000000A:0B:00.0") == "000a:0b:00"
    # 格式不符时返回空串，由调用方跳过该行。
    assert parse_bus_id("not-a-bus-id") == ""
    # 卡号顺序即枚举序，但与 bus 号没有固定关系，必须逐卡建表。
    assert {card.index: card.pci_key for card in cards} == {
        0: "0001:01:00",
        1: "0002:02:00",
        2: "0003:03:00",
        3: "0004:04:00",
    }


def test_match_noc_idle_timeout_kl3_and_kl4():
    assert match_noc_idle_timeout(NOC_IDLE_LINE) == OUR_CARD_PCI_KEY
    # kl4 与新驱动会打大写十六进制，归一化后必须与 xpu-smi 对得上。
    assert match_noc_idle_timeout(
        "KLRM: (PCI:0001:0B:00): [XPUW] kl4_wait_for_noc_idle() timeout, val= 00000007"
    ) == "0001:0b:00"
    # 省略 domain 的两段格式按 domain=0 处理。
    assert match_noc_idle_timeout("KLRM: (PCI:05:00): [XPUW] kl3_wait_for_noc_idle() timeout") == "0000:05:00"


def test_match_noc_idle_timeout_ignores_unrelated_lines():
    # 同类但不是 NOC 的超时不能触发退出。
    assert match_noc_idle_timeout(noc_idle_line(OUR_CARD_PCI_KEY).replace("noc_idle", "dma_idle")) is None
    # Xid 是另一类信号，本巡检不处理。
    assert match_noc_idle_timeout(
        "KLRM: Xid (PCI:0003:03:00): 0, pid=1234, name=python, KL_XID_KERNEL_EXCEPTION, ch=10"
    ) is None
    # 有事件串但缺 PCI 地址：无法定位卡，不能命中。
    assert match_noc_idle_timeout("[XPUW] kl3_wait_for_noc_idle() timeout, val= 00000007") is None
    assert match_noc_idle_timeout("random line") is None


def test_match_noc_idle_timeout_handles_kmsg_record_prefix():
    record = "6,12345,678901,-,caller=T123;" + NOC_IDLE_LINE
    assert match_noc_idle_timeout(strip_kmsg_header(record)) == OUR_CARD_PCI_KEY


def test_strip_kmsg_header_variants():
    assert strip_kmsg_header("6,12345,678901,-;hello") == "hello"
    # 新内核的记录头会带 key=value 字典项。
    assert strip_kmsg_header("3,0,0,-,caller=T0;Linux version 6.6.98") == "Linux version 6.6.98"
    # 正文里的 ';' 不能被当成头部切掉。
    assert strip_kmsg_header("6,1,2,-;msg with ; semicolon") == "msg with ; semicolon"
    # 不带头的续片原样返回。
    assert strip_kmsg_header(NOC_IDLE_LINE) == NOC_IDLE_LINE


def test_parse_xpu_smi_machine_readable(cards):
    """-m 机器可读输出：第 0 列是 PCI、行序即卡号，不用解析 ASCII 表格。"""
    machine_cards = parse_xpu_smi_machine_readable(XPU_SMI_MACHINE_OUTPUT)
    assert [(c.index, c.bus_id, c.pci_key) for c in machine_cards] == [
        (0, "00000001:01:00.0", "0001:01:00"),
        (1, "00000002:02:00.0", "0002:02:00"),
        (2, "00000003:03:00.0", "0003:03:00"),
        (3, "00000004:04:00.0", "0004:04:00"),
    ]
    # 与 ASCII 表格解析结果必须一致，保证 -m 与老路径可以互换。
    assert machine_cards == cards


def test_parse_xpu_smi_machine_readable_skips_noise():
    """日志头、空行、其它列都不能被当成卡。"""
    output = "\n==============XPUSMI LOG==============\n\n随机一行\n" + XPU_SMI_MACHINE_OUTPUT
    cards = parse_xpu_smi_machine_readable(output)
    assert [card.index for card in cards] == [0, 1, 2, 3]


def test_card_index_lookup_by_pci_key(cards):
    """PCI 键到卡号是一对一映射，命中路径据此 O(1) 定位。"""
    by_key = {card.pci_key: card for card in cards}
    assert by_key[OUR_CARD_PCI_KEY].index == 2
    assert by_key[OUR_CARD_PCI_KEY].bus_id == "00000003:03:00.0"
    assert by_key["0002:02:00"].index == 1
    # 本机不存在的地址必须查不到，调用方据此只记日志不退出。
    assert UNKNOWN_PCI_KEY not in by_key


def test_read_visible_device_indexes_prefers_xpu_and_falls_back_to_cuda(monkeypatch):
    monkeypatch.delenv("XPU_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")
    assert read_visible_device_indexes() == [3, 4]
    # XPU_VISIBLE_DEVICES 存在时以它为准（运行时口径）。
    monkeypatch.setenv("XPU_VISIBLE_DEVICES", "5")
    assert read_visible_device_indexes() == [5]


def test_parse_visible_devices():
    assert parse_visible_devices(None) == []
    assert parse_visible_devices("") == []
    assert parse_visible_devices("2") == [2]
    assert parse_visible_devices("0, 1,3") == [0, 1, 3]
    # 非法项忽略，但不能把整串解析结果带坏。
    assert parse_visible_devices("x,4") == [4]


def test_handle_kernel_line_exits_on_single_hit(monitor, monkeypatch):
    """一次命中即退出：这条日志出现就代表该卡 NOC 已挂死，不做多次确认。"""
    exit_calls = []
    monkeypatch.setattr(monitor, "_exit_process", lambda: exit_calls.append("exit"))

    # 2 号卡在本进程可见集合里 → 第一条命中就直接退出，等外部重启。
    assert monitor.handle_kernel_line(NOC_IDLE_LINE) is True
    assert exit_calls == ["exit"]


def test_handle_kernel_line_skips_card_of_other_instance(monitor, monkeypatch):
    exit_calls = []
    monkeypatch.setattr(monitor, "_exit_process", lambda: exit_calls.append("exit"))
    # 本进程只拿到 0/1 号卡，2 号卡属于同机另一个实例。
    monitor._visible_indexes = [0, 1]  # pylint: disable=protected-access

    assert monitor.handle_kernel_line(NOC_IDLE_LINE) is True
    assert exit_calls == []


def test_handle_kernel_line_treats_unknown_visibility_as_ours(monitor, monkeypatch):
    exit_calls = []
    monkeypatch.setattr(monitor, "_exit_process", lambda: exit_calls.append("exit"))
    # 可见卡采集失败时按全卡处理：宁可多重启一次，也不漏掉卡死在本进程的情况。
    monitor._visible_indexes = []  # pylint: disable=protected-access

    assert monitor.handle_kernel_line(NOC_IDLE_LINE) is True
    assert exit_calls == ["exit"]


def test_handle_kernel_line_ignores_unknown_pci(monitor, monkeypatch):
    exit_calls = []
    monkeypatch.setattr(monitor, "_exit_process", lambda: exit_calls.append("exit"))

    assert monitor.handle_kernel_line(noc_idle_line(UNKNOWN_PCI_KEY)) is True
    # 地址不在本机卡表里（例如网卡/未枚举卡）：只记日志，绝不退出。
    assert exit_calls == []
    assert monitor.handle_kernel_line("kernel: unrelated line") is False


def test_start_skips_when_env_disabled(monitor, monkeypatch):
    monkeypatch.setenv("KSANA_XPU_NOC_IDLE_MONITOR", "0")
    assert monitor.start() is False
    assert monitor.is_running() is False


def test_start_skips_when_card_roster_unavailable(monkeypatch):
    monkeypatch.delenv("KSANA_XPU_NOC_IDLE_MONITOR", raising=False)
    monkeypatch.setattr(monitor_module, "read_xpu_smi_cards", lambda: [])
    instance = XpuNocIdleMonitor()
    # 没有对照表就不启动：误判会把健康实例杀掉。
    assert instance.start() is False
    assert instance.is_running() is False


def test_start_skips_when_reader_unavailable(monkeypatch, cards):
    """卡表可采集但日志源打不开时：不启动线程，也不抛异常。"""
    monkeypatch.delenv("KSANA_XPU_NOC_IDLE_MONITOR", raising=False)
    monkeypatch.setattr(monitor_module, "read_xpu_smi_cards", lambda: cards)
    monkeypatch.setattr(
        XpuNocIdleMonitor, "_open_reader", lambda self: None, raising=True
    )
    instance = XpuNocIdleMonitor()
    assert instance.start() is False
    instance.stop()
    assert instance.is_running() is False


def test_poll_loop_dispatches_lines_and_stops(monkeypatch, cards):
    """巡检线程把读到的行交给退出决策，stop() 能干净回收。"""
    monkeypatch.delenv("KSANA_XPU_NOC_IDLE_MONITOR", raising=False)
    monkeypatch.setattr(monitor_module, "read_xpu_smi_cards", lambda: cards)
    monkeypatch.setattr(monitor_module, "_POLL_INTERVAL_SECONDS", 0.01)

    seen = []

    class _FakeReader:
        def __init__(self):
            self.sent = False

        def read_lines(self):
            if self.sent:
                return []
            self.sent = True
            return [NOC_IDLE_LINE]

        def close(self):
            seen.append("closed")

    instance = XpuNocIdleMonitor()
    monkeypatch.setattr(instance, "_open_reader", lambda: _FakeReader())
    monkeypatch.setattr(instance, "handle_kernel_line", lambda line: seen.append(line) or True)

    assert instance.start() is True
    deadline = time.time() + 2
    while not seen and time.time() < deadline:
        time.sleep(0.01)
    instance.stop()

    assert NOC_IDLE_LINE in seen
    assert "closed" in seen
    assert instance.is_running() is False


class _NullReader:
    """不做任何 IO 的空日志源，用来隔离 start()/stop() 的生命周期用例。"""

    def read_lines(self):
        return []

    def close(self):
        return None


def test_start_entry_skips_non_kunlun_platform(monkeypatch):
    """非昆仑平台（NVIDIA）上入口必须是 no-op，否则会去调用不存在的 xpu-smi。"""
    monkeypatch.setattr(monitor_module, "_is_kunlun_platform", lambda: False)
    assert monitor_module.start_xpu_noc_idle_monitor() is None


def test_start_entry_creates_and_stops_singleton(monkeypatch, cards):
    """昆仑平台入口：拉起进程级巡检器，stop 入口负责回收。"""
    monkeypatch.delenv("KSANA_XPU_NOC_IDLE_MONITOR", raising=False)
    monkeypatch.setattr(monitor_module, "_is_kunlun_platform", lambda: True)
    monkeypatch.setattr(monitor_module, "read_xpu_smi_cards", lambda: cards)
    monkeypatch.setattr(XpuNocIdleMonitor, "_open_reader", lambda self: _NullReader())

    instance = monitor_module.start_xpu_noc_idle_monitor()
    try:
        assert instance is not None
        assert instance.is_running() is True
        # 重复调用不会起第二个巡检器。
        assert monitor_module.start_xpu_noc_idle_monitor() is instance
    finally:
        monitor_module.stop_xpu_noc_idle_monitor()
    assert instance.is_running() is False
    assert monitor_module._MONITOR is None  # pylint: disable=protected-access


def test_dmesg_follow_reader_streams_and_keeps_partial_line(monkeypatch):
    """dmesg -W 退路：只收新记录、按行切分，半行留在缓冲里等下次拼接。"""
    read_fd, write_fd = os.pipe()
    first_line = "[Wed Dec  9 15:00:00 2026] " + NOC_IDLE_LINE

    class _FakeProcess:
        """把真实管道的读端伪装成 dmesg -W 的 stdout。"""

        def __init__(self):
            self.stdout = os.fdopen(read_fd, "rb", buffering=0)

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=0):
            return 0

        def kill(self):
            return None

    monkeypatch.setattr(monitor_module.subprocess, "Popen", lambda *args, **kwargs: _FakeProcess())
    monkeypatch.setattr(monitor_module, "_DMESG_FOLLOW_STARTUP_GRACE_SECONDS", 0.0)
    reader = monitor_module._DmesgFollowReader()  # pylint: disable=protected-access
    try:
        os.write(write_fd, first_line.encode() + b"\n[Wed Dec  9 15:00:01 2026] par")
        assert reader.read_lines() == [first_line]
        # 半行还没写完，不能当成一条完整记录交给退出决策。
        os.write(write_fd, b"tial line\n")
        assert reader.read_lines() == ["[Wed Dec  9 15:00:01 2026] partial line"]
        assert reader.alive() is True
    finally:
        reader.close()
        os.close(write_fd)


def test_dmesg_follow_reader_disabled_when_popen_fails(monkeypatch):
    """dmesg -W 起不来时返回不可用（start() 据此关掉巡检，而不是空转）。"""

    def _raise(*args, **kwargs):
        raise FileNotFoundError("dmesg not found")

    monkeypatch.setattr(monitor_module.subprocess, "Popen", _raise)
    monkeypatch.setattr(monitor_module, "_DMESG_FOLLOW_STARTUP_GRACE_SECONDS", 0.0)
    reader = monitor_module._DmesgFollowReader()  # pylint: disable=protected-access
    try:
        assert reader.alive() is False
        assert reader.read_lines() == []
    finally:
        reader.close()


def test_repeated_alarms_are_rate_limited(monitor, monkeypatch, caplog):
    """驱动刷屏时同一张卡只完整告警一次，里程碑只报一次，其余只计数。"""
    monkeypatch.setattr(monitor, "_exit_process", lambda: None)
    monitor._visible_indexes = [0, 1]  # pylint: disable=protected-access

    with caplog.at_level("ERROR"):
        for _ in range(10):
            monitor.handle_kernel_line(NOC_IDLE_LINE)
    bodies = [record.getMessage() for record in caplog.records]

    # 2 号卡不属于本进程：10 条事件只全量打印一轮 + 1 条里程碑。
    assert monitor._event_counts[OUR_CARD_PCI_KEY] == 10  # pylint: disable=protected-access
    detect_lines = [body for body in bodies if body.startswith("检测到 KLRM NOC idle 超时")]
    assert len(detect_lines) == 1
    # 里程碑文案在整轮里只能出现一次——一次事件要打多行说明，不能每行都报数。
    milestone_lines = [body for body in bodies if "同类 NOC 告警已累计" in body]
    assert len(milestone_lines) == 1
    assert "10" in milestone_lines[0]


# ---------------------------------------------------------------------------
# 线上真正跑的两段代码：_KmsgReader（/dev/kmsg 读取）与 xpu-smi 的两级退路
# ---------------------------------------------------------------------------
def test_kmsg_reader_reads_records_and_strips_header():
    """主路径：非阻塞读记录、去 kmsg 头、取出记录时间戳。"""
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"6,100,7000000,-;KLRM: (PCI:0003:03:00): junk\n")
    os.write(write_fd, b"6,101,8000000,-,caller=T1;KLRM: (PCI:0004:04:00): junk\n")
    os.close(write_fd)

    reader = monitor_module._KmsgReader(read_fd)  # pylint: disable=protected-access
    try:
        os.set_blocking(read_fd, False)
        records = reader.read_records()  # pylint: disable=protected-access
        # 返回值是 (正文, 记录 seq)：seq 来自记录头第 2 段，用于回放边界。
        assert records == [
            ("KLRM: (PCI:0003:03:00): junk", 100),
            ("KLRM: (PCI:0004:04:00): junk", 101),
        ]
        # 队列读空后再读是空列表（不是异常）。
        assert reader.read_lines() == []
        assert reader.alive() is True
    finally:
        reader.close()
    assert reader.alive() is False


def test_kmsg_reader_raises_on_broken_fd():
    """读失败必须上抛，让巡检线程计入失败并重建，而不是静默空转。"""
    reader = monitor_module._KmsgReader(os.open(os.devnull, os.O_RDONLY))  # pylint: disable=protected-access
    reader.close()  # 关掉后 fd 失效，后续读应报错
    with pytest.raises(OSError):
        reader.read_records()  # pylint: disable=protected-access


def test_read_xpu_smi_cards_prefers_machine_output(monkeypatch):
    """-m 可用时只跑一次，不碰 ASCII 表格。"""
    calls = []

    def _fake_run(executable, args, timeout_seconds):
        calls.append(list(args))
        return XPU_SMI_MACHINE_OUTPUT if args == ["-m"] else XPU_SMI_TABLE_OUTPUT

    monkeypatch.setattr(monitor_module.shutil, "which", lambda _: "/usr/bin/xpu-smi")
    monkeypatch.setattr(monitor_module, "_run_xpu_smi", _fake_run)
    cards = monitor_module.read_xpu_smi_cards()
    assert [card.pci_key for card in cards] == ["0001:01:00", "0002:02:00", "0003:03:00", "0004:04:00"]
    assert calls == [["-m"]]


def test_read_xpu_smi_cards_falls_back_to_ascii_table(monkeypatch):
    """-m 失败（老版本不认）时退回 ASCII 表格解析。"""
    calls = []

    def _fake_run(executable, args, timeout_seconds):
        calls.append(list(args))
        return None if args == ["-m"] else XPU_SMI_TABLE_OUTPUT

    monkeypatch.setattr(monitor_module.shutil, "which", lambda _: "/usr/bin/xpu-smi")
    monkeypatch.setattr(monitor_module, "_run_xpu_smi", _fake_run)
    cards = monitor_module.read_xpu_smi_cards()
    assert [card.index for card in cards] == [0, 1, 2, 3]
    assert calls == [["-m"], []]


def test_read_xpu_smi_cards_empty_when_binary_missing(monkeypatch):
    """xpu-smi 不存在时返回空表（调用方据此不启动巡检，不误杀实例）。"""
    monkeypatch.setattr(monitor_module.shutil, "which", lambda _: None)
    assert monitor_module.read_xpu_smi_cards() == []


def test_machine_parse_ordinals_ignore_non_card_lines():
    """卡号只按卡行编号：日志头/空行/别的输出不占号，映射不会被顶偏。"""
    noisy = ("==============XPUSMI LOG==============\n\n"
             "00000001:01:00.0 0 0  40\n"
             "garbage line without pci\n"
             "00000002:02:00.0 1 1  41\n")
    cards = parse_xpu_smi_machine_readable(noisy)
    assert [(card.index, card.pci_key) for card in cards] == [(0, "0001:01:00"), (1, "0002:02:00")]


def test_poll_loop_rebuilds_dead_reader(monkeypatch):
    """dmesg 常驻进程被杀后，巡检要换新 reader，而不是一直空转。"""
    monkeypatch.delenv("KSANA_XPU_NOC_IDLE_MONITOR", raising=False)
    monkeypatch.setattr(monitor_module, "read_xpu_smi_cards", lambda: parse_xpu_smi_cards(XPU_SMI_TABLE_OUTPUT))
    monkeypatch.setattr(monitor_module, "_POLL_INTERVAL_SECONDS", 0.01)

    class _DeadReader:
        """alive() 立刻为假：模拟 dmesg -W 进程退出。"""

        closed = 0

        def read_lines(self):
            return []

        def alive(self):
            return False

        def close(self):
            _DeadReader.closed += 1

    replaced = []

    instance = XpuNocIdleMonitor()
    monkeypatch.setattr(instance, "_open_reader", lambda backfill=True: _DeadReader())
    monkeypatch.setattr(instance, "_rebuild_reader", lambda: replaced.append(1))

    assert instance.start() is True
    deadline = time.time() + 2
    while not replaced and time.time() < deadline:
        time.sleep(0.01)
    instance.stop()

    assert replaced, "失效的日志源必须触发重建"
    assert _DeadReader.closed >= 1


def test_replay_since_skips_records_from_before_process_start(monkeypatch):
    """init 窗口回放：只处理本进程启动之后的记录，历史崩溃日志不能触发退出。"""
    instance = XpuNocIdleMonitor()
    instance._set_cards(parse_xpu_smi_cards(XPU_SMI_TABLE_OUTPUT))  # pylint: disable=protected-access

    replayed = []
    monkeypatch.setattr(instance, "handle_kernel_line", lambda line: replayed.append(line))

    class _SeqReader:
        """两批记录：模拟"缓冲读完一批还有一批"，回放必须读到 EAGAIN 为止。"""

        def __init__(self):
            self._batches = [
                [
                    (noc_idle_line(OUR_CARD_PCI_KEY), 1000),  # 边界之前
                    (noc_idle_line(OUR_CARD_PCI_KEY), 5000),  # 边界之后
                ],
                [
                    (noc_idle_line(OUR_CARD_PCI_KEY), -1),  # seq 解析不出 → 按历史处理
                ],
                [],
            ]

        def read_records(self):
            return self._batches.pop(0)

        def seek_to_end(self):
            self.seeked = True

    reader = _SeqReader()
    instance._replay_since(reader, 3000)  # pylint: disable=protected-access
    # 只有 seq 严格大于边界的那条被处理；seq 解析不出的保守跳过。
    assert len(replayed) == 1
    # 回放结束必须把读位置对齐到末尾，避免把启动前的积压当成新记录。
    assert reader.seeked is True


def test_replay_since_excludes_record_at_boundary():
    """边界那一刻已有的最后一条属于历史：import 时读到的 seq 本身不能再回放，
    否则"启动前写入、启动时才被看到"的旧告警会让服务一启动就退出。"""
    instance = XpuNocIdleMonitor()
    instance._set_cards(parse_xpu_smi_cards(XPU_SMI_TABLE_OUTPUT))  # pylint: disable=protected-access
    replayed = []
    instance.handle_kernel_line = lambda line: replayed.append(line)  # type: ignore[assignment]

    class _Reader:
        def __init__(self):
            self._batches = [[(noc_idle_line(OUR_CARD_PCI_KEY), 100)], []]

        def read_records(self):
            return self._batches.pop(0)

        def seek_to_end(self):
            return None

    instance._replay_since(_Reader(), 100)  # pylint: disable=protected-access
    assert replayed == []


def test_kmsg_record_seq_parsing():
    """seq 取自记录头第 2 段；解析不出给 -1（按历史处理，宁可少回放）。"""
    record = "12,13704,2503596688965,-,caller=T1;payload"
    assert monitor_module._kmsg_record_seq(record) == 13704  # pylint: disable=protected-access
    assert monitor_module._kmsg_record_seq("12,bogus,1,-;payload") == -1  # pylint: disable=protected-access
    assert monitor_module._kmsg_record_seq("no-header-at-all") == -1  # pylint: disable=protected-access
    # 模块导入时记录的回放边界（读不到 kmsg 时为 None）。
    assert monitor_module._IMPORT_SEQ is None or monitor_module._IMPORT_SEQ >= 0  # pylint: disable=protected-access


def test_kmsg_reader_splits_kernel_escaped_newlines():
    """一次 write 写多行只会产生一条记录、行间是字面量 "\\x0a"，要按逻辑行拆开。"""
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"12,100,7000000,-,caller=T1;first line\\x0asecond line\n")
    os.close(write_fd)

    reader = monitor_module._KmsgReader(read_fd)  # pylint: disable=protected-access
    try:
        os.set_blocking(read_fd, False)
        records = reader.read_records()  # pylint: disable=protected-access
        assert records == [("first line", 100), ("second line", 100)]
    finally:
        reader.close()


class _FakeKlogctlBuffer:
    """模拟内核环形缓冲：供 _KlogctlReader 单测控制 SYSLOG_ACTION_SIZE_BUFFER/READ_ALL。"""

    def __init__(self, initial_lines, buf_size=4096):
        self.lines = list(initial_lines)
        self.buf_size = buf_size
        self.fail_read = False

    def __call__(self, action, buf, length):
        if action == monitor_module._SYSLOG_ACTION_SIZE_BUFFER:  # pylint: disable=protected-access
            return self.buf_size
        if action == monitor_module._SYSLOG_ACTION_READ_ALL:  # pylint: disable=protected-access
            if self.fail_read:
                return -1
            payload = b"\n".join(self.lines) + (b"\n" if self.lines else b"")
            if len(payload) > length:
                # 模拟内核 syslog_print_all：缓冲满时丢掉头部最旧记录，保留尾部最新记录。
                payload = payload[-length:]
                nl = payload.find(b"\n")
                if nl >= 0:
                    payload = payload[nl + 1:]
            buf[:len(payload)] = payload
            return len(payload)
        return -1


def test_klogctl_reader_skips_history_and_reads_incremental_lines():
    """容器无 /dev/kmsg 退路：启动前历史日志跳过，只返回后续新增行。"""
    fake_klogctl = _FakeKlogctlBuffer([
        b"<6>[100.000001][T1] old unrelated boot line",
        b"<4>[101.000002][T2] " + NOC_IDLE_LINE.encode(),
    ])
    reader = monitor_module._KlogctlReader(klogctl_fn=fake_klogctl)  # pylint: disable=protected-access
    try:
        # 无新增日志时应走快路径返回空列表，绝不重放历史 NOC 超时。
        assert reader.read_lines() == []
        assert reader.alive() is True

        new_line = "<4>[102.000003][T3] " + noc_idle_line(OUR_CARD_PCI_KEY)
        fake_klogctl.lines.append(new_line.encode())
        assert reader.read_lines() == [new_line]
        # 再次读取无新行时返回空。
        assert reader.read_lines() == []
    finally:
        reader.close()
    assert reader.alive() is False


def test_klogctl_reader_handles_wraparound_using_monotonic_timestamp():
    """环形缓冲覆写导致旧锚点滑出时，按内核单调时间戳过滤，不重放旧告警。"""
    initial = [f"<6>[{100 + i}.000000][T1] history line {i:04d}".encode() for i in range(40)]
    fake_klogctl = _FakeKlogctlBuffer(initial, buf_size=4096)
    reader = monitor_module._KlogctlReader(klogctl_fn=fake_klogctl)  # pylint: disable=protected-access
    try:
        # 写入足够多新日志，把旧锚点顶出 4KB 缓冲。
        expected = []
        for i in range(120):
            line = f"<6>[{200 + i}.000000][T2] wrapped line {i:04d} padding-xxxxxxx"
            fake_klogctl.lines.append(line.encode())
            expected.append(line)
        lines = reader.read_lines()
        assert all("[1" not in line for line in lines)
        assert expected[-1] in lines
    finally:
        reader.close()


def test_klogctl_reader_backfills_init_window_from_import_snapshot():
    """提供 import 期锚点时，只回放 import 之后、start() 之前的新记录。"""
    fake_klogctl = _FakeKlogctlBuffer([
        b"<6>[100.000001][T1] pre-import history",
    ])
    initial_data = b"<6>[100.000001][T1] pre-import history\n"
    snapshot = (
        monitor_module._make_klogctl_anchor(initial_data),  # pylint: disable=protected-access
        monitor_module._extract_last_klogctl_timestamp(initial_data),  # pylint: disable=protected-access
    )
    init_line = "<4>[101.000002][T2] " + noc_idle_line(OUR_CARD_PCI_KEY)
    fake_klogctl.lines.append(init_line.encode())

    reader = monitor_module._KlogctlReader(  # pylint: disable=protected-access
        initial_snapshot=snapshot,
        klogctl_fn=fake_klogctl,
    )
    try:
        assert reader.read_lines() == [init_line]
    finally:
        reader.close()


def test_klogctl_reader_raises_on_error_and_after_close():
    """klogctl 读失败或关闭后读取必须抛 OSError，不能静默吞错。"""
    fake_klogctl = _FakeKlogctlBuffer([b"<6>[100.000001][T1] line"])
    reader = monitor_module._KlogctlReader(klogctl_fn=fake_klogctl)  # pylint: disable=protected-access
    fake_klogctl.fail_read = True
    with pytest.raises(OSError):
        reader.read_lines()
    reader.close()
    with pytest.raises(OSError):
        reader.read_lines()


def test_open_reader_skips_dmesg_follow_when_dev_kmsg_missing(monkeypatch):
    """无 /dev/kmsg 时走 klogctl；若 klogctl 也不可用，直接返回 None，绝不误起 dmesg -W。"""
    instance = XpuNocIdleMonitor()
    monkeypatch.setattr(instance, "_open_kmsg_reader", lambda backfill=True: None)
    monkeypatch.setattr(instance, "_open_klogctl_reader", lambda backfill=True: None)
    monkeypatch.setattr(monitor_module.os.path, "exists", lambda path: False)

    popen_called = []
    monkeypatch.setattr(monitor_module.subprocess, "Popen", lambda *a, **kw: popen_called.append(1))

    assert instance._open_reader(backfill=True) is None  # pylint: disable=protected-access
    assert popen_called == []


def test_poll_loop_handles_failed_rebuild_without_crashing(monkeypatch, cards):
    """reader 失效且重建返回 None 时，巡检线程不能因 self._reader 为 None 崩溃刷屏。"""
    monkeypatch.delenv("KSANA_XPU_NOC_IDLE_MONITOR", raising=False)
    monkeypatch.setattr(monitor_module, "read_xpu_smi_cards", lambda: cards)
    monkeypatch.setattr(monitor_module, "_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(monitor_module, "_REBUILD_RETRY_INTERVAL_SECONDS", 60.0)

    class _DeadReader:
        def read_lines(self):
            return []

        def alive(self):
            return False

        def close(self):
            return None

    open_calls = []

    def _fake_open_reader(backfill=True):
        open_calls.append(backfill)
        return _DeadReader() if len(open_calls) == 1 else None

    instance = XpuNocIdleMonitor()
    monkeypatch.setattr(instance, "_open_reader", _fake_open_reader)

    assert instance.start() is True
    time.sleep(0.08)
    assert instance.is_running() is True
    instance.stop()
    # 首次启动 1 次 + 失效后重建 1 次；退避期内不应每 100ms 疯狂重连。
    assert len(open_calls) == 2
