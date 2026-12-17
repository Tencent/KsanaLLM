# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""P800（昆仑）服务期 KLRM 内核日志巡检：驱动报 NOC idle 超时就退出进程。

背景：XPU 驱动在 NOC 空闲等待超时时只往内核日志打一行
    KLRM: (PCI:dddd:bb:dd): [XPUW] kl3_wait_for_noc_idle() timeout, val= ... mask= ...
按 KSAN-1380 的要求，出现这条日志就应主动退出进程、由外部服务重启 ksana。
本巡检把这个信号翻译成“哪张卡挂了”（卡号与 xpu-smi 展示的卡号一致）并退出进程。

（驱动打出这条日志时业务侧的具体表现未在本仓库内验证；本模块只依据“驱动报了 NOC
等待超时”这一事实决策，不依赖对业务表现的假设。）

工作方式：
  1. 服务启动完成后调 start()：用 `xpu-smi` 采集本机每张卡的 Bus-Id，得到
     “xpu-smi 卡号 ↔ PCI 地址”对照表（日志里会打印，便于现场核对）；
  2. 后台线程每 100ms 读一次内核日志（优先 /dev/kmsg，容器内无 /dev/kmsg 时退回
     klogctl 环形缓冲增量轮询，仅在 /dev/kmsg 存在但无权打开时再尝试 `dmesg -W`）；
  3. 命中 `wait_for_noc_idle() timeout` 就按 PCI 地址定位到卡并打 ERROR 日志；
     命中的卡属于本进程可见集合（受 XPU_VISIBLE_DEVICES 约束）→ os._exit(70)。

命中一次即退出（不做多次确认）：这条日志出现就代表对应卡的 NOC 已挂死。退出码 70，
沿用仓库既有"不可恢复退出"约定。

环境变量：
  KSANA_XPU_NOC_IDLE_MONITOR=0|off|false  关闭巡检（排障时用，默认开启）

文档：docs/kunlun/noc_idle_monitor.md（日志格式、PCI↔卡号对照、退出决策）
"""

import ctypes
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, List, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

# 轮询周期：需求要求 100ms 一次，即最坏 100ms 内发现驱动打出的 NOC 超时。
_POLL_INTERVAL_SECONDS = 0.1

# 关闭巡检的环境变量；只有明确的关闭取值才关闭。
_ENABLE_ENV_NAME = "KSANA_XPU_NOC_IDLE_MONITOR"
_DISABLED_ENV_VALUES = ("0", "off", "false")

# 事件串：kl3/kl4 用同一段文本，不绑定具体芯片代号。
_NOC_IDLE_EVENT = "wait_for_noc_idle() timeout"

# 内核日志里的卡地址形如 "dddd:bb:dd"（domain:bus:device），十六进制大小写都出现过。
_PCI_IN_LINE_PATTERN = re.compile(r"PCI:\s*([0-9a-fA-F]{1,8}):([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})")

# 少数驱动版本省略 domain，只打 "bus:device"；按 domain=0 兜底。
_PCI_BUS_DEV_IN_LINE_PATTERN = re.compile(r"PCI:\s*([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})(?![0-9a-fA-F:])")

# xpu-smi -m（machine-readable）每卡一行，第 0 列是 PCI 地址、第 1 列是 board_id：
#   "<bus_id> <board_id> ..."（其余列是温度/功耗/显存等，与建表无关）
# 这是取 PCI 最省事的方式：不用解析 ASCII 表格，行序即 xpu-smi 枚举序（= 卡号）。
_XPU_SMI_MACHINE_ROW_PATTERN = re.compile(
    r"^([0-9a-fA-F]{1,8}:[0-9a-fA-F]{1,2}:[0-9a-fA-F]{1,2}\.[0-9a-fA-F])\s+(\d+)\b"
)

# 老版本 xpu-smi 不支持 -m 时的退路：从 ASCII 表格的 "卡号 | Bus-Id" 两列取。
_XPU_SMI_ROW_PATTERN = re.compile(
    r"\|\s*(\d+)\s+[^|]*\|\s*([0-9a-fA-F]{1,8}:[0-9a-fA-F]{1,2}:[0-9a-fA-F]{1,2}\.[0-9a-fA-F])\s"
)

# dmesg 退路参数：-W(follow-new) 只输出启动之后的新记录，--ctime 带上可读时间戳。
_DMESG_FOLLOW_ARGS = ("dmesg", "-W", "--ctime")

# dmesg -W 启动时要先读到环形缓冲末尾才开始跟新，这期间落盘的记录会被它当成"旧记录"
# 丢掉（实测：紧跟 Popen 写入会漏，等 50ms 就稳）。这里给一段就位等待，牺牲一次启动
# 200ms，换掉这个启动窗口。主路径 /dev/kmsg 用 lseek 定位，没有这个窗口。
_DMESG_FOLLOW_STARTUP_GRACE_SECONDS = 0.2

# /dev/kmsg 单条记录读缓冲；单条记录通常 1KB 以内。
_KMSG_READ_SIZE = 8192

# 内核把一条记录里内嵌的换行转义成字面量 "\x0a"（实测：一次 write 写多行只会产生
# 一条记录，行间是这 4 个字符而不是真换行）。解析时按它再切一次，避免把多行当成一行。
_KMSG_ESCAPED_NEWLINE = "\\x0a"

# 同类告警限流的报数节点：1 次全量、之后只在 10/100/1000 条时补一句。
_RATE_LIMIT_MILESTONES = (10, 100, 1000)

# 主动退出的退出码：沿用仓库既有的"异常退出 = 70"约定
# （python/ksana_encoder/worker.py 在不可恢复错误上用的是 os._exit(70)）。
# supervisor 侧据此区分"NOC 硬件挂死主动退出"与普通崩溃（后者是 1）。
_EXIT_CODE = 70

# 读取连续失败多少次就重建日志源（dmesg 常驻进程被杀、fd 失效等）。
_READER_REBUILD_FAILURES = 3

# 重建失败后的退避间隔（秒），避免日志源彻底不可用时每 100ms 刷屏报错。
_REBUILD_RETRY_INTERVAL_SECONDS = 5.0

# klogctl(2) 操作码：容器内无 /dev/kmsg 时通过 syslog 系统调用读环形缓冲。
_SYSLOG_ACTION_READ_ALL = 3
_SYSLOG_ACTION_SIZE_BUFFER = 10

# klogctl 快照增量定位锚点长度（字节）及内核行时间戳匹配。
_KLOGCTL_ANCHOR_BYTES = 2048
_KLOGCTL_TS_PATTERN = re.compile(rb"^<\d+>\[\s*(\d+(?:\.\d+)?)\]")

# init 窗口回放的预算：机器上驱动高频打日志时缓冲一直在滚动，无上限回放会拖慢启动
# （甚至永远读不到末尾）。给足 20k 条 / 0.5s，回放完再把读位置强制对齐到缓冲末尾。
_REPLAY_MAX_RECORDS = 20000
_REPLAY_BUDGET_SECONDS = 0.5


class XpuCard(NamedTuple):
    """一张本机 XPU 卡的启动期快照（卡号与 xpu-smi 一致）。"""

    index: int       # xpu-smi 展示的卡号
    bus_id: str      # xpu-smi 的 Bus-Id 列，形如 "dddddddd:bb:dd.f"
    pci_key: str     # 归一化 PCI 键，与内核日志同格式，形如 "dddd:bb:dd"


def normalize_pci_key(domain: str, bus: str, device: str) -> str:
    """把日志/xpu-smi 里的十六进制 PCI 三段归一化成 "dddd:bb:dd"（小写）。

    内核日志打印 %04x:%02x:%02x，xpu-smi 打印 8 位 domain，只有归一化后才能比较。
    任一字段不是十六进制时返回空串，由调用方按“无法定位”处理。
    """
    try:
        return "%04x:%02x:%02x" % (int(domain, 16), int(bus, 16), int(device, 16))
    except ValueError:
        return ""


def parse_bus_id(bus_id: str) -> str:
    """把 xpu-smi 的 "dddddddd:bb:dd.f" 归一化成 "dddd:bb:dd"；格式不符返回空串。"""
    parts = bus_id.split(":")
    if len(parts) != 3:
        return ""
    device, _, _function = parts[2].partition(".")
    if not device:
        return ""
    return normalize_pci_key(parts[0], parts[1], device)


def match_noc_idle_timeout(kernel_line: str) -> Optional[str]:
    """判定一行内核日志是不是 KLRM NOC idle 超时。

    命中返回故障卡的归一化 PCI 键（如 "dddd:bb:dd"），否则返回 None。日志里缺
    PCI 地址也返回 None——没有卡定位的告警无法决定要不要退出。
    """
    event_pos = kernel_line.find(_NOC_IDLE_EVENT)
    if event_pos < 0:
        return None
    # 卡地址一定在事件串之前；取最靠后的一次匹配，避免取到同一行的其它地址。
    prefix = kernel_line[:event_pos]
    matches = list(_PCI_IN_LINE_PATTERN.finditer(prefix))
    if matches:
        last = matches[-1]
        return normalize_pci_key(last.group(1), last.group(2), last.group(3)) or None
    # 没有三段格式时退回 "bus:device"（domain=0），覆盖省略 domain 的驱动版本。
    matches = list(_PCI_BUS_DEV_IN_LINE_PATTERN.finditer(prefix))
    if matches:
        last = matches[-1]
        return normalize_pci_key("0", last.group(1), last.group(2)) or None
    return None


def parse_xpu_smi_machine_readable(xpu_smi_output: str) -> List[XpuCard]:
    """解析 `xpu-smi -m` 的机器可读输出。

    每卡一行，第 0 列 PCI 地址、第 1 列 board_id；行序就是 xpu-smi 的枚举序，
    也就是 `xpu-smi -L` 里 "XPU N" 的 N。只取这两列，其余 30 列（温度/功耗/显存…）
    与建表无关，不解析。
    """
    cards = []
    card_ordinal = 0
    # 卡号按"卡行"顺序编号：非卡行（日志头、空行）不占号；某张卡解析失败时只跳过它自己，
    # 号留空，不让后面的卡整体前移——这个映射同时决定日志里的卡号和"是不是我的卡"。
    for line in xpu_smi_output.splitlines():
        match = _XPU_SMI_MACHINE_ROW_PATTERN.match(line.strip())
        if match is None:
            continue
        ordinal = card_ordinal
        card_ordinal += 1
        bus_id = match.group(1)
        pci_key = parse_bus_id(bus_id)
        if not pci_key:
            logger.warning("xpu-smi -m 卡序号 %d 无法解析 PCI: %r", ordinal, line.strip())
            continue
        cards.append(XpuCard(index=ordinal, bus_id=bus_id, pci_key=pci_key))
    return cards


def parse_xpu_smi_cards(xpu_smi_output: str) -> List[XpuCard]:
    """从 `xpu-smi` 的 ASCII 表格输出里解析出 "卡号 → Bus-Id" 对照表。

    只在 xpu-smi 不支持 -m 的老版本上使用；表格里的卡号列是权威卡号。
    """
    cards = []
    for match in _XPU_SMI_ROW_PATTERN.finditer(xpu_smi_output):
        bus_id = match.group(2)
        pci_key = parse_bus_id(bus_id)
        if not pci_key:
            continue
        cards.append(XpuCard(index=int(match.group(1)), bus_id=bus_id, pci_key=pci_key))
    return cards


def _run_xpu_smi(executable: str, args: List[str], timeout_seconds: float) -> Optional[str]:
    """跑一次 xpu-smi 并返回 stdout；失败/非零退出返回 None 并记 WARNING。"""
    try:
        completed = subprocess.run(
            [executable] + args,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("执行 xpu-smi %s 失败: %s", " ".join(args), error)
        return None
    if completed.returncode != 0:
        logger.warning("xpu-smi %s 返回 %s: %s", " ".join(args), completed.returncode,
                       (completed.stderr or "").strip())
        return None
    return completed.stdout or ""


def read_xpu_smi_cards(timeout_seconds: float = 10.0) -> List[XpuCard]:
    """采集本机卡表：优先 `xpu-smi -m` 机器可读，退回 ASCII 表格；都失败返回空列表。"""
    executable = shutil.which("xpu-smi")
    if executable is None:
        logger.warning("未找到 xpu-smi，无法建立 PCI 与卡号的对照表")
        return []

    output = _run_xpu_smi(executable, ["-m"], timeout_seconds)
    if output:
        cards = parse_xpu_smi_machine_readable(output)
        if cards:
            return cards

    # 老版本可能不认 -m，退回解析 ASCII 表格。
    output = _run_xpu_smi(executable, [], timeout_seconds)
    if not output:
        return []
    cards = parse_xpu_smi_cards(output)
    if cards:
        logger.info("xpu-smi 不支持 -m 或输出为空，已退回解析 ASCII 表格")
    return cards


def read_visible_device_indexes() -> List[int]:
    """本进程可见卡的 xpu-smi 卡号。

    XPU_VISIBLE_DEVICES 是 XPU 运行时的口径；env_setup 会在 import torch 前把它与
    CUDA_VISIBLE_DEVICES 强制同步，这里同样兜底读一次后者，避免子进程只继承到
    CUDA_VISIBLE_DEVICES 时把可见卡误判成"未知"（未知会按全卡处理）。
    """
    for name in ("XPU_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        indexes = parse_visible_devices(os.environ.get(name))
        if indexes:
            return indexes
    return []


def parse_visible_devices(env_value: Optional[str]) -> List[int]:
    """解析 XPU_VISIBLE_DEVICES，返回本进程可见的 xpu-smi 卡号。

    未设置或解析不出有效卡号时返回空列表，语义是"可见卡未知"，调用方按全卡处理。
    运行时确实按 xpu-smi 卡号解释这个变量（实测 XPU_VISIBLE_DEVICES=7 只能看到
    xpu-smi 的 7 号卡）。
    """
    if not env_value:
        return []
    indexes = []
    for token in env_value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            indexes.append(int(token))
        except ValueError:
            logger.warning("XPU_VISIBLE_DEVICES 里的 %r 不是合法卡号，忽略", token)
    return indexes


def strip_kmsg_header(record: str) -> str:
    """去掉 /dev/kmsg 记录头 "pri,seq,usec,flags[,key=value...];"，返回正文。

    不带该头的记录（长记录被切开的续片）原样返回，避免把正文里的 ';' 当分隔符切掉。
    """
    if not record or not record[0].isdigit():
        return record
    semicolon = record.find(";")
    if semicolon < 0 or semicolon > 128:
        return record
    header = record[:semicolon]
    if "," not in header or any(ch in header for ch in " \t\r\n"):
        return record
    return record[semicolon + 1:]


def split_kmsg_payload(record: str) -> List[str]:
    """把一条 kmsg 记录切成逻辑行：去记录头，并按内嵌换行的转义形式再切一次。"""
    return [part for part in strip_kmsg_header(record).split(_KMSG_ESCAPED_NEWLINE) if part]


def _kmsg_record_seq(record: str) -> int:
    """从 /dev/kmsg 记录头 "pri,seq,usec,flags..." 取出 seq（内核单调递增的记录号）。

    解析不出返回 -1：调用方按"历史记录"处理（宁可少回放，也不要凭来路不明的记录退出）。
    """
    header_end = record.find(";")
    if header_end < 0 or header_end > 128:
        return -1
    fields = record[:header_end].split(",")
    if len(fields) < 2:
        return -1
    try:
        return int(fields[1])
    except ValueError:
        return -1


def _read_latest_kmsg_seq() -> Optional[int]:
    """读一次 /dev/kmsg，返回当前最新记录的 seq；读不到返回 None。

    用于划定"本进程启动之后"的边界：seq 是内核单调递增的记录号，不随时钟漂移，
    比时间戳可靠。本机实测 /dev/kmsg 的 printk 时间戳与 /proc/uptime 相差 20s 以上
    （suspend/boottime 口径不同），按时间戳比较会把旧记录误判成新记录。
    """
    fd = None
    try:
        fd = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return None

    latest = None
    try:
        for _ in range(65536):
            try:
                chunk = os.read(fd, _KMSG_READ_SIZE)
            except BlockingIOError:
                break
            except InterruptedError:
                continue
            if not chunk:
                break
            seq = _kmsg_record_seq(chunk.decode("utf-8", errors="replace").strip())
            if seq >= 0:
                latest = seq
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    return latest


# 模块被 import 时（服务进程启动早期，早于模型 init）记下当时的 kmsg 最新序列号，
# 作为回放边界：只有 seq 更大的记录才算"本进程启动之后"。
# 用 seq 而非时间戳：本机实测 printk 时间戳与
# /proc/uptime 相差 20s 以上（boottime/suspend 口径不同），按时间戳比较会把旧记录
# 误判成新记录、进而在启动时误退出。
_IMPORT_SEQ: Optional[int] = _read_latest_kmsg_seq()


def _load_klogctl() -> Optional[Callable[[int, Optional[object], int], int]]:
    """从当前进程 libc 中加载 klogctl；不可用返回 None。"""
    for lib_name in (None, "libc.so.6"):
        try:
            libc = ctypes.CDLL(lib_name, use_errno=True)
            func = getattr(libc, "klogctl", None)
            if func is not None:
                func.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
                func.restype = ctypes.c_int
                return func
        except OSError:
            continue
    return None


def _make_klogctl_anchor(data: bytes) -> bytes:
    """取 klogctl 快照末尾最多 _KLOGCTL_ANCHOR_BYTES 字节作为下次增量定位的锚点。"""
    if not data:
        return b""
    if len(data) <= _KLOGCTL_ANCHOR_BYTES:
        return data
    tail = data[-_KLOGCTL_ANCHOR_BYTES:]
    # 对齐到完整行起点，避免截断行在缓冲中部误匹配；单行超长时保留原尾巴。
    newline = tail.find(b"\n")
    if 0 <= newline < len(tail) - 1:
        return tail[newline + 1:]
    return tail


def _extract_last_klogctl_timestamp(data: bytes) -> Optional[float]:
    """从 klogctl 快照末尾倒序提取最后一条可解析的内核单调时间戳。"""
    for raw_line in reversed(data.splitlines()):
        match = _KLOGCTL_TS_PATTERN.match(raw_line)
        if match is not None:
            try:
                return float(match.group(1))
            except ValueError:
                continue
    return None


def _filter_klogctl_lines_after_timestamp(data: bytes, since_ts: Optional[float]) -> List[str]:
    """环形缓冲覆写导致锚点丢失时，仅保留时间戳严格大于 since_ts 的记录。"""
    if since_ts is None:
        return []
    result = []
    current_ts: Optional[float] = None
    for raw_line in data.splitlines():
        match = _KLOGCTL_TS_PATTERN.match(raw_line)
        if match is not None:
            try:
                current_ts = float(match.group(1))
            except ValueError:
                current_ts = None
        if current_ts is not None and current_ts > since_ts:
            text = raw_line.decode("utf-8", errors="replace").strip()
            if text:
                result.append(text)
    return result


def _read_klogctl_snapshot() -> Optional[Tuple[bytes, Optional[float]]]:
    """做一次只读 klogctl(3) 快照，返回 (尾部锚点, 末尾时间戳)；不可用返回 None。"""
    klogctl_fn = _load_klogctl()
    if klogctl_fn is None:
        return None
    buf_size = klogctl_fn(_SYSLOG_ACTION_SIZE_BUFFER, None, 0)
    if buf_size <= 0:
        return None
    buf = ctypes.create_string_buffer(buf_size + 1024)
    n_bytes = klogctl_fn(_SYSLOG_ACTION_READ_ALL, buf, buf_size)
    if n_bytes < 0:
        return None
    data = buf.raw[:n_bytes]
    return _make_klogctl_anchor(data), _extract_last_klogctl_timestamp(data)


# 容器环境没有 /dev/kmsg（_IMPORT_SEQ 为 None）时，在 import 期顺带记录 klogctl 基线，
# 用于 start() 时补扫 init 窗口的新增内核日志。
_IMPORT_KLOGCTL_SNAPSHOT: Optional[Tuple[bytes, Optional[float]]] = (
    None if _IMPORT_SEQ is not None else _read_klogctl_snapshot()
)


def _monitor_enabled_by_env() -> bool:
    """是否允许开启巡检：未设置视为开启，只有明确的关闭取值才关闭。"""
    raw = os.environ.get(_ENABLE_ENV_NAME)
    if raw is None or raw == "":
        return True
    return raw.strip().lower() not in _DISABLED_ENV_VALUES


def _is_kunlun_platform() -> bool:
    """是否运行在昆仑 XPU 平台（复用 env_setup 的公开探测口径）。"""
    from utilize.env_setup import is_kunlun_platform  # pylint: disable=import-outside-toplevel

    return is_kunlun_platform()


class XpuNocIdleMonitor:
    """内核日志巡检器：命中 NOC idle 超时且故障卡属于本进程时退出进程。

    线程安全：start()/stop() 内部加锁且幂等；卡表与可见卡只在 start() 期写一次。
    """

    def __init__(self):
        """构造未启动的巡检器（不碰内核日志、不采集卡表）。"""
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._cards: List[XpuCard] = []
        self._cards_by_pci_key = {}
        self._visible_indexes: List[int] = []
        self._reader = None
        # 告警限流：驱动挂死时会连打几十条同类日志。按 pci_key 只完整记第一次，
        # 之后仅在 10/100/1000 条时补一句累计数。
        self._event_counts = {}

    def is_running(self) -> bool:
        """巡检线程是否在跑。"""
        return self._thread is not None and self._thread.is_alive()

    def get_cards(self) -> List[XpuCard]:
        """启动期采集到的全卡对照表（按 xpu-smi 卡号）。"""
        return list(self._cards)

    def get_visible_indexes(self) -> List[int]:
        """本进程可见卡的 xpu-smi 卡号；空表示未知（按全卡处理）。"""
        return list(self._visible_indexes)

    def start(self) -> bool:
        """采集卡表并启动巡检线程。已启动返回 True；被禁用/采集或打开日志失败返回 False。"""
        with self._lock:
            if self.is_running():
                return True
            if not _monitor_enabled_by_env():
                logger.warning("XPU 内核日志巡检被环境变量关闭: %s=0", _ENABLE_ENV_NAME)
                return False

            cards = read_xpu_smi_cards()
            if not cards:
                # 没有对照表就无法判断故障卡是不是自己的卡，贸然退出会误杀健康实例。
                logger.error("采集不到 XPU 卡对照表，内核日志巡检不启动（请检查 xpu-smi）")
                return False
            self._set_cards(cards)
            self._visible_indexes = read_visible_device_indexes()
            self._log_card_roster()

            self._reader = self._open_reader()
            if self._reader is None:
                logger.error("内核日志不可读，NOC 挂死巡检不启动")
                return False

            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll_loop, name="xpu-noc-idle-monitor", daemon=True)
            self._thread.start()
            logger.info(
                "XPU 内核日志巡检已启动: poll_interval=%.0fms, card_count=%d, reader=%s, "
                "已回放本进程启动之后的日志、后续只看新记录",
                _POLL_INTERVAL_SECONDS * 1000, len(self._cards), type(self._reader).__name__,
            )
            return True

    def stop(self) -> None:
        """停止并回收巡检线程与日志句柄；未启动时为空操作，可重复调用。"""
        with self._lock:
            thread = self._thread
            self._thread = None
            self._stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        with self._lock:
            if self._reader is not None:
                self._reader.close()
                self._reader = None

    def _set_cards(self, cards: List[XpuCard]) -> None:
        """装好卡表并同步它的 PCI 键索引：查询走字典，命中路径不必线性扫卡表。"""
        self._cards = list(cards)
        self._cards_by_pci_key = {card.pci_key: card for card in self._cards}

    def handle_kernel_line(self, kernel_line: str) -> bool:
        """处理一行内核日志；命中 NOC idle 超时返回 True（可能已退出进程）。

        单独抽出来是为了能在单测里直接验证匹配/映射/退出决策，不必启动线程。
        """
        pci_key = match_noc_idle_timeout(kernel_line)
        if pci_key is None:
            return False

        card = self._cards_by_pci_key.get(pci_key)
        if card is None:
            self._log_matched_unknown_pci(pci_key)
            return True

        visible = self._is_visible(card)
        self._log_event(pci_key, card, visible, kernel_line)
        if not visible:
            return True

        # 一次命中即退出：这条日志出现就代表该卡 NOC 已挂死，不做多次确认。
        logger.error("卡 %d 的 NOC 已挂死，退出进程等待外部重启 ksana, pid=%d, exit_code=%d",
                     card.index, os.getpid(), _EXIT_CODE)
        self._exit_process()
        return True

    def _next_event_count(self, pci_key: str) -> int:
        """累计该卡的 NOC 事件条数（限流按事件算，不按日志行数算）。"""
        count = self._event_counts.get(pci_key, 0) + 1
        self._event_counts[pci_key] = count
        return count

    def _log_event(self, pci_key: str, card: XpuCard, visible: bool, kernel_line: str) -> None:
        """打印一次命中事件：首次全量、里程碑报数，其余只计数。

        计数与打印解耦：里程碑只在 _log_milestone 里输出一次，不会因为一次事件
        要打印多行说明而重复。
        """
        event_count = self._next_event_count(pci_key)
        if event_count == 1:
            logger.error("检测到 KLRM NOC idle 超时: pci=%s, xpu_smi_card=%d, bus_id=%s, "
                         "visible_in_this_process=%s", pci_key, card.index, card.bus_id, visible)
            logger.error("对应内核日志: %s", kernel_line.strip())
            if not visible:
                logger.error("故障卡 %d 不属于本进程可见卡 %s（同机其它实例占用），本进程不退出",
                             card.index, self._visible_indexes)
            return
        self._log_milestone(pci_key, event_count)

    def _log_matched_unknown_pci(self, pci_key: str) -> None:
        """命中的 PCI 不属于本机任何 XPU 卡：只告警，绝不退出。"""
        event_count = self._next_event_count(pci_key)
        if event_count == 1:
            logger.error("检测到 NOC idle 超时，但 PCI %s 不在本机 XPU 卡表里", pci_key)
            return
        self._log_milestone(pci_key, event_count)

    def _log_milestone(self, pci_key: str, event_count: int) -> None:
        """同类告警的报数节点：只在 10/100/1000 条时输出一句，避免刷屏。"""
        if event_count in _RATE_LIMIT_MILESTONES:
            logger.error("卡 %s 的同类 NOC 告警已累计 %d 条（后续同类只计数，不再逐条打印）",
                         pci_key, event_count)

    def _is_visible(self, card: XpuCard) -> bool:
        """故障卡是否属于本进程；可见卡未知时按全卡处理（宁可多重启一次也不漏）。"""
        if not self._visible_indexes:
            return True
        return card.index in self._visible_indexes

    def _exit_process(self) -> None:
        """退出进程：先把退出原因落盘，再 os._exit 跳过清理由外部 supervisor 重启接管。

        本项目的日志挂在具名 logger（'utilize' / 'ksana_llm'）上、propagate=False，
        root logger 没有 handler，所以不能只 flush root。
        """
        for name in ("utilize", "ksana_llm", ""):
            for handler in logging.getLogger(name).handlers:
                try:
                    handler.flush()
                except (OSError, ValueError):
                    continue
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError, AttributeError):
                continue
        os._exit(_EXIT_CODE)  # pylint: disable=protected-access

    def _log_card_roster(self) -> None:
        """打印 PCI ↔ 卡号对照表，现场排障时对着它就能确认驱动日志里的 PCI 是哪张卡。"""
        logger.info(
            "本机 XPU 卡表: card_count=%d, 本进程可见卡=%s",
            len(self._cards), self._visible_indexes or "unknown(按全卡处理)",
        )
        for card in self._cards:
            logger.info(
                "XPU 卡映射: xpu_smi_card=%d, bus_id=%s, pci_key=%s, visible_in_this_process=%s",
                card.index, card.bus_id, card.pci_key, self._is_visible(card),
            )

    def _open_reader(self, backfill: bool = True):
        """/dev/kmsg 优先；不可用时退回 klogctl 增量轮询；仅在 /dev/kmsg 存在时再试 dmesg -W。

        容器内通常不挂载 /dev/kmsg（ENOENT）。util-linux 的 `dmesg -W` 依赖 /dev/kmsg，
        缺失时会退化成一次性 dump 全量日志后立即退出，导致反复重建与误读历史日志。
        因此无 /dev/kmsg 时直接走 klogctl(SYSLOG_ACTION_READ_ALL) + 尾部锚点增量读。
        """
        reader = self._open_kmsg_reader(backfill)
        if reader is not None:
            return reader

        reader = self._open_klogctl_reader(backfill)
        if reader is not None:
            return reader

        if not os.path.exists("/dev/kmsg"):
            return None

        reader = _DmesgFollowReader()
        if reader.alive():
            return reader
        # 起不来的退路 reader 也要显式回收，别把 Popen/管道丢掉不管。
        reader.close()
        return None

    def _open_kmsg_reader(self, backfill: bool):
        """/dev/kmsg 读取器；打开/定位失败返回 None（由调用方走退路）。"""
        fd = None
        try:
            fd = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
            reader = _KmsgReader(fd)
            since_seq = _IMPORT_SEQ if backfill else None  # 超过这个 seq 的才算启动之后
            if since_seq is None:
                # 拿不到启动边界（或重建 reader）时退化为"只看新日志"：
                # 历史日志里可能就躺着上次崩溃的 NOC 超时，从头处理会一启动就自杀。
                os.lseek(fd, 0, os.SEEK_END)
                if backfill:
                    logger.warning("取不到启动期的 kmsg 序列号，跳过 init 期间的内核日志回放")
                return reader
            self._replay_since(reader, since_seq)
            return reader
        except OSError as error:
            logger.warning("打开 /dev/kmsg 失败（%s），尝试 klogctl 退路", error)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return None

    def _open_klogctl_reader(self, backfill: bool):
        """klogctl(3) 环形缓冲增量读取器；不可用时返回 None。"""
        initial_snapshot = _IMPORT_KLOGCTL_SNAPSHOT if backfill else None
        try:
            reader = _KlogctlReader(initial_snapshot=initial_snapshot)
        except OSError as error:
            logger.warning("打开 klogctl 内核日志源失败（%s）", error)
            return None

        if backfill:
            if initial_snapshot is not None:
                init_lines = reader.read_lines()
                for line in init_lines:
                    self.handle_kernel_line(line)
                logger.info("init 窗口回放完成(klogctl): 处理 %d 条新记录", len(init_lines))
            else:
                logger.warning("取不到启动期的 klogctl 锚点，跳过 init 期间的内核日志回放")
        return reader

    def _replay_since(self, reader, since_seq: int) -> None:
        """回放"本进程启动之后"的内核记录，并把读位置推到缓冲末尾。

        必须读到 EAGAIN：否则读位置停在缓冲中间，后续增量读取会把"本进程启动之前"
        的积压当成新记录处理（可能被上次崩溃的旧告警误触发退出）。
        序列号解析不出（-1）的记录一律按历史处理：宁可少回放，也不要凭来路不明的
        记录退出。边界用 seq 而不是时间戳——本机 printk 时间戳与 /proc/uptime 差 20s 以上。
        """
        replayed = 0
        skipped = 0
        deadline = time.monotonic() + _REPLAY_BUDGET_SECONDS
        while replayed + skipped < _REPLAY_MAX_RECORDS and time.monotonic() < deadline:
            batch = reader.read_records()
            if not batch:
                break
            for payload, record_seq in batch:
                # 边界是"import 时缓冲里的最新 seq"，所以只有 seq 更大的才是本进程
                # 启动之后的新记录；seq 相等（import 那一刻已有的最后一条）属于历史。
                if record_seq <= since_seq:
                    skipped += 1
                    continue
                replayed += 1
                self.handle_kernel_line(payload)
        # 回放结束（或到预算）后强制对齐到缓冲末尾：否则读位置停在中间，后续增量读取
        # 会把"本进程启动之前"的积压当成新记录处理，可能被上次崩溃的旧告警误触发退出。
        reader.seek_to_end()
        logger.info("init 窗口回放完成: 处理 %d 条, 跳过历史记录 %d 条", replayed, skipped)

    def _poll_loop(self) -> None:
        """巡检线程主体：每 100ms 读一次新增内核日志；日志源失效时重建，stop 时退出。"""
        failures = 0
        next_rebuild_at = 0.0
        try:
            while not self._stop_event.is_set():
                if self._reader is None:
                    if time.monotonic() >= next_rebuild_at:
                        self._rebuild_reader()
                        next_rebuild_at = time.monotonic() + _REBUILD_RETRY_INTERVAL_SECONDS
                    self._stop_event.wait(_POLL_INTERVAL_SECONDS)
                    continue
                try:
                    lines = self._reader.read_lines()
                    failures = 0
                except Exception as error:  # pylint: disable=broad-except
                    # 巡检是兜底手段，自身异常不能把服务带崩，也不能让线程静默消失。
                    failures += 1
                    logger.warning("内核日志巡检读取失败(%d): %s", failures, error, exc_info=True)
                    lines = []
                for line in lines:
                    self.handle_kernel_line(line)
                if self._reader_needs_rebuild(failures):
                    self._rebuild_reader()
                    failures = 0
                    if self._reader is None:
                        next_rebuild_at = time.monotonic() + _REBUILD_RETRY_INTERVAL_SECONDS
                self._stop_event.wait(_POLL_INTERVAL_SECONDS)
        finally:
            if self._stop_event.is_set():
                logger.info("内核日志巡检线程已退出")
            else:
                logger.error("内核日志巡检线程意外退出，巡检能力已失效")

    def _reader_needs_rebuild(self, failures: int) -> bool:
        """日志源是否已失效：常驻 dmesg 进程退出，或连续读取失败达到阈值。"""
        if failures >= _READER_REBUILD_FAILURES:
            return True
        alive = getattr(self._reader, "alive", None)
        return callable(alive) and not alive()

    def _rebuild_reader(self) -> None:
        """关掉失效的日志源并重建（重建不做 init 窗口回放，避免重复处理旧记录）。"""
        old_reader = self._reader
        self._reader = None
        if old_reader is not None:
            logger.error("内核日志源已失效，重建 reader（旧源=%s）", type(old_reader).__name__)
            try:
                old_reader.close()
            except Exception:  # pylint: disable=broad-except
                logger.warning("关闭失效的内核日志源时出错", exc_info=True)
        self._reader = self._open_reader(backfill=False)
        if self._reader is None:
            logger.error("内核日志源重建失败，%.0fs 后重试", _REBUILD_RETRY_INTERVAL_SECONDS)


class _KmsgReader:
    """/dev/kmsg 增量读取器：每次读走当前已排队的记录。"""

    def __init__(self, fd: int):
        """接管 kmsg 句柄（调用方决定是否已定位到末尾）。"""
        self._fd = fd
        self._closed = False
        # 内核保证一次 read 返回整条记录，但普通文件/管道的短读仍可能把记录切开，
        # 这里缓冲不完整的尾巴，任何读源都能正确按行切分。
        self._buffer = ""

    def read_lines(self) -> List[str]:
        """读出当前可读的全部记录正文（非阻塞，无新记录时返回空列表）。"""
        return [payload for payload, _ in self.read_records()]

    def read_records(self) -> List[Tuple[str, int]]:
        """读出当前可读的全部记录，返回 (正文, 记录 seq)。

        seq 是内核记录头里的单调递增序号（第 2 段），用于回放时划定"本进程启动之后"
        的边界；解析不出给 -1（调用方按历史记录处理）。
        读取真失败直接抛 OSError，由巡检线程计入失败并重建 reader——
        在这里吞掉错误会让日志源失效后静默空转。
        """
        for _ in range(4096):
            try:
                chunk = os.read(self._fd, _KMSG_READ_SIZE)
            except BlockingIOError:
                break
            except InterruptedError:
                continue
            if not chunk:
                break
            self._buffer += chunk.decode("utf-8", errors="replace")

        # 一条记录一行（内核把多行消息拆成多条记录），末尾不完整的半行留到下次拼接。
        lines = self._buffer.split("\n")
        self._buffer = lines.pop()
        records = []
        for line in lines:
            if not line:
                continue
            seq = _kmsg_record_seq(line)
            records.extend((payload, seq) for payload in split_kmsg_payload(line))
        return records

    def seek_to_end(self) -> None:
        """把读位置对齐到缓冲末尾，之后只读新写入的记录。"""
        os.lseek(self._fd, 0, os.SEEK_END)
        self._buffer = ""

    def alive(self) -> bool:
        """句柄是否仍可用（读失败由巡检线程计数触发重建）。"""
        return not self._closed

    def close(self) -> None:
        """关闭句柄；重复关闭忽略错误。"""
        self._closed = True
        try:
            os.close(self._fd)
        except OSError:
            pass


class _KlogctlReader:
    """基于 syslog(2)/klogctl(3) 的增量内核日志读取器（容器内无 /dev/kmsg 时的退路）。

    用固定缓冲区调用 SYSLOG_ACTION_READ_ALL，只对比尾部锚点是否变化：
    无新日志时仅比对末尾锚点字节，不做整段解码与正则切分；有新日志时通过锚点
    定位增量区间（缓冲覆写导致锚点滑出时退回内核单调时间戳过滤）。
    """

    def __init__(
        self,
        initial_snapshot: Optional[Tuple[bytes, Optional[float]]] = None,
        klogctl_fn: Optional[Callable[[int, Optional[object], int], int]] = None,
    ):
        self._klogctl = klogctl_fn if klogctl_fn is not None else _load_klogctl()
        if self._klogctl is None:
            raise OSError("libc klogctl 不可用")
        ctypes.set_errno(0)
        buf_size = self._klogctl(_SYSLOG_ACTION_SIZE_BUFFER, None, 0)
        if buf_size <= 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err) if err else "SYSLOG_ACTION_SIZE_BUFFER 失败")
        self._buf_size = buf_size
        self._buf = ctypes.create_string_buffer(buf_size + 1024)
        self._closed = False
        self._anchor = b""
        self._last_timestamp: Optional[float] = None

        if initial_snapshot is not None:
            self._anchor, self._last_timestamp = initial_snapshot
            # 仍探测一次读权限，确保 EPERM 等错误在构造期暴露、不会延迟到后台线程。
            self._read_raw()
        else:
            data = self._read_raw()
            self._anchor = _make_klogctl_anchor(data)
            self._last_timestamp = _extract_last_klogctl_timestamp(data)

    def _read_raw(self) -> bytes:
        """读取一次当前环形缓冲；无变化时走 memoryview 零拷贝快路径。"""
        ctypes.set_errno(0)
        n_bytes = self._klogctl(_SYSLOG_ACTION_READ_ALL, self._buf, self._buf_size)
        if n_bytes < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err) if err else "SYSLOG_ACTION_READ_ALL 失败")
        return self._buf.raw[:n_bytes]

    def read_lines(self) -> List[str]:
        """返回自上次读取以来新增的完整内核日志行（跳过历史记录）。"""
        if self._closed:
            raise OSError("klogctl reader 已关闭")
        ctypes.set_errno(0)
        n_bytes = self._klogctl(_SYSLOG_ACTION_READ_ALL, self._buf, self._buf_size)
        if n_bytes < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err) if err else "SYSLOG_ACTION_READ_ALL 失败")
        if n_bytes == 0:
            self._anchor = b""
            return []

        anchor = self._anchor
        if anchor and n_bytes >= len(anchor):
            view = memoryview(self._buf)[:n_bytes]
            if bytes(view[n_bytes - len(anchor):n_bytes]) == anchor:
                return []

        data = self._buf.raw[:n_bytes]
        if not anchor:
            new_bytes = data
        else:
            pos = data.rfind(anchor)
            if pos >= 0:
                new_bytes = data[pos + len(anchor):]
            else:
                lines = _filter_klogctl_lines_after_timestamp(data, self._last_timestamp)
                self._anchor = _make_klogctl_anchor(data)
                new_ts = _extract_last_klogctl_timestamp(data)
                if new_ts is not None:
                    self._last_timestamp = new_ts
                return lines

        self._anchor = _make_klogctl_anchor(data)
        new_ts = _extract_last_klogctl_timestamp(data)
        if new_ts is not None:
            self._last_timestamp = new_ts
        if not new_bytes:
            return []
        return [line for line in new_bytes.decode("utf-8", errors="replace").splitlines() if line.strip()]

    def alive(self) -> bool:
        """读取器是否未关闭。"""
        return not self._closed

    def close(self) -> None:
        """标记关闭（不收缩缓冲，避免后台线程读期间踩到悬空尺寸）。"""
        self._closed = True


class _DmesgFollowReader:
    """`dmesg -W`（follow-new）流式读取器：无 /dev/kmsg 权限时的退路。

    与"每 100ms 起一次 `dmesg` 抓全量快照"相比，这里只维持一个常驻进程、只收
    启动之后的新记录：不再每个周期 fork 一次、也不用按时间戳过滤历史日志
    （-W 本身只输出新记录，省掉易错的时间戳解析）。
    """

    def __init__(self):
        """拉起 `dmesg -W --ctime` 并把管道设为非阻塞；失败时进程为 None。"""
        self._process = None
        self._buffer = ""
        try:
            self._process = subprocess.Popen(  # pylint: disable=consider-using-with
                list(_DMESG_FOLLOW_ARGS),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            os.set_blocking(self._process.stdout.fileno(), False)
        except (OSError, ValueError) as error:
            logger.warning("启动 dmesg -W 失败（%s），内核日志巡检不可用", error)
            self.close()
            return
        # 等 dmesg 就位后再开始收；这段时间读到的都丢弃（对 -W 而言属于"启动前"）。
        time.sleep(_DMESG_FOLLOW_STARTUP_GRACE_SECONDS)
        self.read_lines()

    def alive(self) -> bool:
        """常驻 dmesg 进程是否还活着（启动成功且未退出）。"""
        return self._process is not None and self._process.poll() is None

    def read_lines(self) -> List[str]:
        """非阻塞读走已到达的完整行；末尾不完整的半行留在缓冲里等下次拼接。"""
        if self._process is None:
            return []
        fd = self._process.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, _KMSG_READ_SIZE)
            except BlockingIOError:
                break
            except InterruptedError:
                continue
            except OSError as error:
                logger.warning("读 dmesg 管道失败: %s", error)
                break
            if not chunk:
                # 进程退出（EOF）。
                break
            self._buffer += chunk.decode("utf-8", errors="replace")

        lines = self._buffer.split("\n")
        self._buffer = lines.pop()
        return [line for line in lines if line.strip()]

    def close(self) -> None:
        """关掉 dmesg 进程与管道；重复调用安全。"""
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            process.terminate()
            process.wait(timeout=2)
        except (OSError, subprocess.SubprocessError):
            try:
                process.kill()
            except OSError:
                pass
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass


_MONITOR: Optional[XpuNocIdleMonitor] = None
_MONITOR_LOCK = threading.Lock()


def start_xpu_noc_idle_monitor() -> Optional[XpuNocIdleMonitor]:
    """服务启动完成后调用的入口：非昆仑平台直接跳过，昆仑平台拉起进程级巡检器。

    所有失败都只打日志不抛异常：巡检是兜底能力，不能因为它起不来而阻断服务。
    """
    global _MONITOR  # pylint: disable=global-statement
    try:
        if not _is_kunlun_platform():
            return None
    except (ImportError, AttributeError, ValueError) as error:
        logger.warning("平台探测失败，跳过 XPU 内核日志巡检: %s", error)
        return None

    with _MONITOR_LOCK:
        if _MONITOR is not None:
            return _MONITOR
        monitor = XpuNocIdleMonitor()
        try:
            started = monitor.start()
        except Exception as error:  # pylint: disable=broad-except
            # 巡检是兜底能力，起不来不能把已经加载完模型的服务启动打挂。
            logger.warning("XPU 内核日志巡检启动异常，跳过: %s", error, exc_info=True)
            monitor.stop()
            return None
        if not started:
            # 不占位：本次没起来（无卡表/日志源不可用）时允许后续重试。
            return None
        _MONITOR = monitor
        return _MONITOR


def stop_xpu_noc_idle_monitor() -> None:
    """停止进程级巡检器（服务退出路径调用），重复调用安全。"""
    global _MONITOR  # pylint: disable=global-statement
    with _MONITOR_LOCK:
        monitor = _MONITOR
        _MONITOR = None
    if monitor is not None:
        monitor.stop()
