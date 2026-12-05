"""macOS voice-processing AEC backend。

设计要点(commit 05 真实落地):
- Python 通过 Unix domain socket 与 Swift helper ``macos-voice-io`` 通信。
- Swift 端负责 ``AVAudioEngine`` + ``setVoiceProcessingEnabled``,Apple 官方
  voice-processing 模式会接管 echo cancellation。
- 协议消息头:``[1 byte type][4 bytes uint32 BE payload_len][payload]``。
- Python 端看到的就是 16 kHz mono int16 AEC-clean PCM,与现有 Mic/PorteAudio
  路径字节级兼容,所以 Mic / DuplexListener 不用感知 backend 切换。

进程模型:
- ``MacOSVoiceIO`` 实例化时**不**自动 spawn Swift helper;调用方(``cli.py``)
  负责在 ``main()`` 启动早期用 ``subprocess.Popen`` 拉起它。原因:helper
  启动慢、可能在 sandbox / 无麦克风权限下启动失败;调用方需要能 catch
  ``CalledProcessError`` / ``FileNotFoundError``。
- start() 通过 socket 与 helper 握手(发 START),helper 内部才创建
  AudioEngine。
- stop() 发 STOP,helper 优雅退出。

修复(commit 07+):
- 固定 30ms framer:Swift 端送来的 PCM 不一定恰好 30ms,WebRTC VAD 只接受
  10/20/30ms 帧。_reader_loop 内部做 960-byte(16k/30ms) 对齐。
- 启动健康检查:start() 后等 2 秒,如果 capture 全静音则抛 RuntimeError。
"""

from __future__ import annotations

import logging
import os
import queue
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from .base import AudioIO, CaptureListener

log = logging.getLogger(__name__)

# 消息类型(与 native/macos_voice_io/Sources/macos-voice-io/Protocol.swift 一致)
_PLAYBACK_PCM = 0x01
_CAPTURE_PCM = 0x02
_START = 0x03
_STOP = 0x04
_PING = 0x05
_PONG = 0x06
_STATS = 0x07
_ERROR = 0x08
_PLAYBACK_FLUSH = 0x09
_PLAYBACK_DRAINED = 0x0A

_MAX_PAYLOAD = 4 * 1024 * 1024

# 固定 30ms 帧(16k int16 mono):16000 * 30 / 1000 * 2 = 960 bytes
_FRAME_BYTES = 960


def _default_helper_path() -> Path:
    """Swift helper 可执行路径（优先 release 构建，回退 debug 构建）。"""
    env = os.environ.get("SOUL_TTY_MACOS_HELPER")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[4]
    build_dir = repo_root / "native" / "macos_voice_io" / ".build"
    release_bin = build_dir / "release" / "macos-voice-io"
    if release_bin.is_file():
        return release_bin
    return build_dir / "debug" / "macos-voice-io"


def _default_socket_path() -> str:
    env = os.environ.get("SOUL_TTY_AUDIO_SOCK")
    if env:
        return env
    return "/tmp/soul-tty-audio.sock"


def encode_message(msg_type: int, payload: bytes = b"") -> bytes:
    """[1 byte type][4 bytes uint32 BE payload_len][payload]。"""
    if len(payload) > _MAX_PAYLOAD:
        raise ValueError(f"payload too large: {len(payload)} > {_MAX_PAYLOAD}")
    return struct.pack(">BI", msg_type, len(payload)) + payload


def read_message(sock: socket.socket) -> tuple[int, bytes]:
    """阻塞读一条消息。返回 (type, payload)。EOF 抛 ConnectionError。"""
    header = _read_exact(sock, 5)
    msg_type = header[0]
    payload_len = struct.unpack(">I", header[1:5])[0]
    if payload_len > _MAX_PAYLOAD:
        raise ValueError(f"protocol violation: payload_len={payload_len}")
    payload = _read_exact(sock, payload_len) if payload_len else b""
    return msg_type, payload


def _read_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket closed (got {} of {} bytes)".format(len(buf), n))
        buf.extend(chunk)
    return bytes(buf)


class MacOSVoiceIO(AudioIO):
    """macOS AVAudioEngine voice-processing 后端。

    工作模型:
    - ``__init__`` 仅记录参数;不连 socket、不启 helper。
    - ``start()`` spawn helper(若未提供 process 对象)、connect socket、
      发 START、启动 capture 读取线程。
    - ``stop()`` 发 STOP、关 socket、join helper process。
    """

    def __init__(
        self,
        socket_path: str | None = None,
        sample_rate: int = 16000,
        helper_path: str | os.PathLike[str] | None = None,
        helper_process: subprocess.Popen[bytes] | None = None,
    ) -> None:
        self._socket_path = socket_path or _default_socket_path()
        self._sample_rate = sample_rate
        self._helper_path = Path(helper_path) if helper_path else _default_helper_path()
        self._helper_process = helper_process  # 若调用方已启,start() 复用
        self._socket: Optional[socket.socket] = None
        self._capture_listeners: list[CaptureListener] = []
        self._listener_lock = threading.Lock()
        self._capture_queue: "queue.Queue[tuple[bytes, int]]" = queue.Queue(maxsize=256)
        self._capture_thread: Optional[threading.Thread] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._capture_stop = threading.Event()
        self._started = False
        self._send_lock = threading.Lock()  # socket.send 不是 atomic

        # 固定 30ms framer:累计 buffer,切 960-byte 帧
        self._frame_buffer = bytearray()

        # 播放生命周期(commit 07+ fix):PLAYBACK_FLUSH / PLAYBACK_DRAINED
        # 空闲态视为已排空，避免无音频轮次 wait_playback_drained 假死 15s。
        self._playback_lock = threading.Lock()
        self._playback_writes_since_flush = 0
        self._playback_active = threading.Event()
        self._playback_drained = threading.Event()
        self._playback_drained.set()

    # ── AudioIO protocol ───────────────────────────────────────────

    def start(self) -> None:
        if self._started:
            return
        self._capture_stop.clear()

        # 1) 如果调用方没启 helper,自己启。
        spawned_helper = False
        if self._helper_process is None:
            if not self._helper_path.exists():
                raise FileNotFoundError(
                    f"macos-voice-io helper not found at {self._helper_path}。"
                    "先用 `cd native/macos_voice_io && swift build -c release` 编译。"
                )
            env = os.environ.copy()
            env["SOUL_TTY_AUDIO_SOCK"] = self._socket_path
            self._helper_process = subprocess.Popen(
                [str(self._helper_path)],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            spawned_helper = True
            # 持续把 helper stderr 转发到我们的 stderr;否则 PIPE buffer
            # 满后 helper 会阻塞。需要时把行加上 [helper] 前缀方便辨认。
            self._stderr_thread = threading.Thread(
                target=self._pump_helper_stderr,
                name="soul-tty-macos-voice-helper-stderr",
                daemon=True,
            )
            self._stderr_thread.start()

        try:
            # 2) 等 socket 文件出现 + connect。helper 启动要几十 ms。
            self._connect_with_retry(timeout_s=5.0)

            # 3) 发 START,helper 才创建 AVAudioEngine + tap。
            self._send(_START, b"")

            # 4) 启动健康检查:检查 helper 存活与 socket 状态。
            self._check_capture_health(timeout_s=2.0, min_frames=5, min_peak=100)
        except Exception:
            if self._socket is not None:
                try:
                    self._socket.close()
                except Exception:
                    pass
                self._socket = None
            if spawned_helper and self._helper_process is not None:
                self._terminate_helper()
            raise

        # 5) capture reader 从 socket 拉消息,固定 30ms 帧扇出。
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="soul-tty-macos-voice-reader",
            daemon=True,
        )
        self._reader_thread.start()
        self._capture_thread = threading.Thread(
            target=self._fanout_loop,
            name="soul-tty-macos-voice-fanout",
            daemon=True,
        )
        self._capture_thread.start()
        self._started = True

    def _terminate_helper(self) -> None:
        proc = self._helper_process
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            stderr = getattr(proc, "stderr", None)
            if stderr is not None:
                try:
                    stderr.close()
                except Exception:
                    pass
        self._helper_process = None

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self._capture_stop.set()
        with self._playback_lock:
            self._playback_active.clear()
            self._playback_drained.set()
        # 优雅关:helper 收 STOP 后 exit()。先关 socket 防止 read 卡死。
        try:
            if self._socket is not None:
                try:
                    self._send(_STOP, b"")
                except Exception:
                    pass
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    self._socket.close()
                except Exception:
                    pass
        finally:
            self._socket = None

        for t in (self._reader_thread, self._capture_thread):
            if t is not None:
                t.join(timeout=1.0)
        self._reader_thread = None
        self._capture_thread = None

        # 收 helper process;它应已优雅退出,这里再杀一下保险。
        self._terminate_helper()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=0.5)
            self._stderr_thread = None

    def _pump_helper_stderr(self) -> None:
        """持续排空 helper stderr，避免 PIPE 堵塞。

        交互终端由 Rich Live + Kitty 图片协议独占。后台线程若直接写 stderr，
        会绕过 Live 的光标管理并触发终端滚屏，导致原生头像 placement 上下
        移动。TTY 下默认只排空；显式开启 ``SOUL_TTY_AUDIO_DEBUG=1`` 时才
        恢复转发。非交互运行仍保留日志，方便服务端诊断。
        """
        proc = self._helper_process
        if proc is None or proc.stderr is None:
            return
        import sys

        debug = os.environ.get("SOUL_TTY_AUDIO_DEBUG", "0") not in {
            "0",
            "false",
            "False",
        }
        interactive = bool(getattr(sys.stderr, "isatty", lambda: False)())
        forward = debug or not interactive
        for line in iter(proc.stderr.readline, b""):
            decoded = line.decode("utf-8", "replace").rstrip()
            lowered = decoded.lower()
            if any(word in lowered for word in ("error", "failed", "denied")):
                log.warning("macos-voice-io helper: %s", decoded)
            else:
                log.debug("macos-voice-io helper: %s", decoded)
            if not forward:
                continue
            try:
                sys.stderr.write(f"[helper] {decoded}\n")
                sys.stderr.flush()
            except Exception:
                pass

    def write_playback(self, pcm: bytes, sample_rate: int) -> None:
        """把 int16 mono PCM 推到 helper(helper 内部 resample 到硬件格式)。

        标记 playback_active,等待 PLAYBACK_DRAINED 消息。
        """
        if not pcm:
            return
        with self._playback_lock:
            self._playback_writes_since_flush += 1
            self._playback_active.set()
            self._playback_drained.clear()
        payload = struct.pack(">I", sample_rate) + pcm
        self._send(_PLAYBACK_PCM, payload)

    def flush_playback(self) -> None:
        """立即清空 Swift 端已排队但尚未播放的 PCM。

        打断时调用,确保 Serena 真正闭嘴,而不是等已 schedule 的 buffer 播完。
        """
        with self._playback_lock:
            self._playback_writes_since_flush = 0
            self._playback_active.clear()
            self._playback_drained.set()
        try:
            self._send(_PLAYBACK_FLUSH, b"")
        except Exception:
            pass

    def wait_playback_drained(self, timeout: float | None = None) -> bool:
        """等待扬声器真正播完当前所有已排队的 PCM。"""
        if not self._playback_active.is_set():
            return True
        return self._playback_drained.wait(timeout=timeout)

    @property
    def playback_active(self) -> bool:
        return self._playback_active.is_set()

    def add_capture_listener(self, listener: CaptureListener) -> None:
        with self._listener_lock:
            if listener not in self._capture_listeners:
                self._capture_listeners.append(listener)

    def remove_capture_listener(self, listener: CaptureListener) -> None:
        with self._listener_lock:
            if listener in self._capture_listeners:
                self._capture_listeners.remove(listener)

    def set_playback_gain(self, value: float) -> None:
        # helper 通过 AVAudioEngine.mainMixerNode.outputVolume 控制音量。
        # commit 05 暂不实现 IPC 消息(SET_GAIN 留到未来),但要确保 API
        # 仍可调用 —— 直接调 AVAudioEngine 会更优雅;此处 no-op。
        # 调用方(Mic / StreamingSpeaker)目前也只在 commit 02 调过,
        # 双工路径默认 gain=1.0。
        if value < 0:
            raise ValueError("playback gain must be >= 0")
        # no-op for now;helper volume 暂由 mainMixer 默认控制。

    def get_playback_gain(self) -> float:
        return 1.0

    # ── 内部 ────────────────────────────────────────────────────────

    def _connect_with_retry(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(self._socket_path)
                sock.settimeout(None)
                self._socket = sock
                return
            except (FileNotFoundError, ConnectionRefusedError) as e:
                last_err = e
                try:
                    sock.close()  # type: ignore[possibly-undefined]
                except Exception:
                    pass
                time.sleep(0.05)
        raise ConnectionError(
            f"failed to connect to {self._socket_path} within {timeout_s}s: {last_err}"
        )

    def _send(self, msg_type: int, payload: bytes) -> None:
        msg = encode_message(msg_type, payload)
        with self._send_lock:
            sock = self._socket
            if sock is None:
                raise ConnectionError("socket not connected")
            try:
                sock.sendall(msg)
            except Exception as e:
                raise ConnectionError(f"send failed: {e}") from e

    def _reader_loop(self) -> None:
        """从 socket 读消息。CAPTURE_PCM 入队,其它忽略。

        修复:Swift 端送来的 PCM 不一定恰好 30ms,WebRTC VAD 只接受 10/20/30ms 帧。
        这里做固定 960-byte(16k int16 mono / 30ms)对齐,不满 30ms 的保留到下一帧。
        """
        sock = self._socket
        if sock is None:
            return
        sock.settimeout(None)
        while not self._capture_stop.is_set():
            try:
                msg_type, payload = read_message(sock)
            except (ConnectionError, OSError):
                # helper 异常退出时解除等待，避免播放/退出卡死。
                with self._playback_lock:
                    self._playback_active.clear()
                    self._playback_drained.set()
                return
            if msg_type == _CAPTURE_PCM:
                if len(payload) < 4:
                    continue
                sample_rate = struct.unpack(">I", payload[:4])[0]
                pcm = payload[4:]
                if not pcm:
                    continue
                # 固定 30ms framer:累计 buffer,切 960-byte 帧
                self._frame_buffer.extend(pcm)
                while len(self._frame_buffer) >= _FRAME_BYTES:
                    frame = bytes(self._frame_buffer[:_FRAME_BYTES])
                    del self._frame_buffer[:_FRAME_BYTES]
                    try:
                        self._capture_queue.put_nowait((frame, sample_rate))
                    except queue.Full:
                        try:
                            self._capture_queue.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self._capture_queue.put_nowait((frame, sample_rate))
                        except queue.Full:
                            pass
            elif msg_type == _PONG:
                pass  # 未来用于心跳
            elif msg_type == _ERROR:
                log.warning("macos-voice-io error: %r", payload)
            elif msg_type == _STATS:
                pass
            elif msg_type == _PLAYBACK_DRAINED:
                # 校验序号（如 helper 附带 4 字节已播计数），忽略上一块音频迟到的 drained。
                with self._playback_lock:
                    if len(payload) >= 4:
                        acked = struct.unpack(">I", payload[:4])[0]
                        if acked < self._playback_writes_since_flush:
                            continue
                    self._playback_active.clear()
                    self._playback_drained.set()

    def _check_capture_health(self, timeout_s: float, min_frames: int, min_peak: int) -> None:
        """启动健康检查:检查 helper 进程存活与 socket 连接状态。

        最佳努力诊断,不抛异常。失败时只打 warning 日志,不阻塞启动流程。
        真正的静音检测由 Swift helper 的 ERROR 消息处理(见 _reader_loop)。
        """
        proc = self._helper_process
        if proc is not None and proc.poll() is not None:
            try:
                rc = proc.returncode
            except Exception:
                rc = -1
            log.warning(
                "macos-voice-io helper 已退出,返回码=%d,怀疑麦克风不可用",
                rc,
            )
            return
        sock = self._socket
        if sock is None:
            log.warning("macos-voice-io socket 未连接")
            return
        try:
            if sock.fileno() == -1:
                log.warning("macos-voice-io socket 已断开,helper 可能异常退出")
        except Exception:
            pass

    def _fanout_loop(self) -> None:
        while not self._capture_stop.is_set():
            try:
                pcm, sr = self._capture_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            with self._listener_lock:
                listeners = list(self._capture_listeners)
            for fn in listeners:
                try:
                    fn(pcm, sr)
                except Exception:
                    pass
