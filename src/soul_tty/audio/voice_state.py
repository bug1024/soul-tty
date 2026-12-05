"""异步声音感知旁路：SenseVoiceSmall 离线分析用户语气/情绪/声学事件。

设计原则：
- 不替换 Streaming Paraformer，两路独立
- 不阻塞主对话，submit(pcm) < 1~5ms
- 结果作为弱证据供 Reflection 消费，不直接修改 Emotion/Bond/Memory
- VoiceObservation 不是用户真实心理状态，只是"这句话听起来像什么"
- 模型懒加载，默认关闭（ONNX 模型需单独下载）
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np

from .. import config

logger = logging.getLogger(__name__)

# 内部 emotion 标签 → 规范化名
# 同时兼容官方训练标签（FEARFUL/DISGUSTED/SURPRISED）和 sherpa-onnx 吐出标签
_EMOTION_MAP: dict[str, str] = {
    "<|HAPPY|>": "happy",
    "<|SAD|>": "sad",
    "<|ANGRY|>": "angry",
    "<|NEUTRAL|>": "neutral",
    "<|SURPRISE|>": "surprise",
    "<|FEAR|>": "fear",
    "<|DISGUST|>": "disgust",
    # 官方训练标签（更长形式）
    "<|SURPRISED|>": "surprise",
    "<|FEARFUL|>": "fear",
    "<|DISGUSTED|>": "disgust",
}

# 内部 event 标签 → 规范化名
_EVENT_MAP: dict[str, str] = {
    "<|Speech|>": "speech",
    "<|Laughter|>": "laughter",
    "<|Cry|>": "crying",
    "<|Cough|>": "cough",
    "<|Sneeze|>": "sneeze",
    "<|Applause|>": "applause",
    "<|BGM|>": "bgm",
    "<|Breath|>": "breath",
}

# 实际能测到的 event 标签集可能更少，但保留完整映射不做硬截断。


@dataclass(frozen=True)
class VoiceObservation:
    """一段声音的感知结果。

    此数据是"听起来像什么"，不是"用户实际是什么"。
    """

    emotion: str  # happy / sad / angry / neutral / unknown
    event: str  # speech / laughter / crying / cough / ...
    language: str  # zh / en / ja / ko / yue / ...
    duration_ms: int


def _normalize_emotion(raw: str) -> str:
    return _EMOTION_MAP.get(raw.strip(), "unknown")


def _normalize_event(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned in _EVENT_MAP:
        return _EVENT_MAP[cleaned]
    # 尝试去掉 < > 再查一次
    no_angle = cleaned.strip("<>")
    if no_angle in _EVENT_MAP:
        return _EVENT_MAP[no_angle]
    return no_angle.strip("|") or "unknown"


def _normalize_lang(raw: str) -> str:
    cleaned = raw.strip().strip("<>")
    return cleaned.strip("|") or "unknown"


def render_voice_context(
    observations: list[VoiceObservation],
    *,
    indexed: list[tuple[int, VoiceObservation]] | None = None,
) -> str:
    """将 VoiceObservation 列表渲染为供 LLM 消费的结构化文本。

    indexed 格式：[(turn_index, observation), ...]
    不带 index 时退化为普通列表顺序渲染。
    """
    if not observations and not indexed:
        return ""
    lines = []
    if indexed:
        for turn_idx, obs in indexed:
            parts = [
                f"turn={turn_idx}",
                f"emotion={obs.emotion}",
                f"event={obs.event}",
                f"language={obs.language}",
            ]
            lines.append(", ".join(parts))
    else:
        for obs in observations:
            parts = [
                f"emotion={obs.emotion}",
                f"event={obs.event}",
                f"language={obs.language}",
            ]
            lines.append(", ".join(parts))
    return "\n".join(f"[voice] {line}" for line in lines)


# ── SenseVoice 加载与解码 ──────────────────────────────────────────────


def _load_recognizer():
    try:
        import sherpa_onnx
    except ImportError as e:
        raise RuntimeError(
            "sherpa-onnx 运行时加载失败，请在 soul-tty 目录执行 uv sync"
        ) from e

    model_dir = Path(config.SENSEVOICE_MODEL_DIR).expanduser()
    # 兼容 ModelScope 版本（model_quant.onnx + tokens.json）
    # 和官方 sherpa-onnx 版本（model.int8.onnx + tokens.txt）
    model_path = model_dir / "model_quant.onnx"
    if not model_path.is_file():
        model_path = model_dir / "model.int8.onnx"
    tokens = model_dir / "tokens.json"
    if not tokens.is_file():
        tokens = model_dir / "tokens.txt"
    missing = [
        str(path) for path in (model_path, tokens) if not path.is_file()
    ]
    if missing:
        raise RuntimeError(
            f"SenseVoice 模型文件不存在: {', '.join(missing)}"
        )

    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model_path),
        tokens=str(tokens),
        num_threads=config.SENSEVOICE_NUM_THREADS,
        provider=config.SENSEVOICE_PROVIDER,
        language="auto",
        use_itn=False,
    )


def _decode(pcm: bytes, recognizer) -> VoiceObservation | None:
    """对一段完整 PCM 做一次 SenseVoice 推理，返回 VoiceObservation。

    返回 None 表示解码失败或输入太短。
    """
    import sherpa_onnx

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        return None
    duration_ms = int(len(samples) / 16)  # 16kHz → ms

    try:
        stream = recognizer.create_stream()
        stream.accept_waveform(config.SAMPLE_RATE, samples)
        recognizer.decode_stream(stream)
        result: sherpa_onnx.OfflineRecognizerResult = stream.result
    except Exception:
        logger.warning("SenseVoice decode 异常", exc_info=True)
        return None

    emotion = _normalize_emotion(result.emotion) if result.emotion else "unknown"
    event = _normalize_event(result.event) if result.event else "unknown"
    language = _normalize_lang(result.lang) if result.lang else "unknown"
    return VoiceObservation(emotion=emotion, event=event, language=language, duration_ms=duration_ms)


# ── VoiceStateService ──────────────────────────────────────────────────


VoiceRef = int


class VoiceStateService:
    """异步声音感知服务。

    用法：
        service = VoiceStateService()
        ref = service.submit(pcm)          # < 1~5ms，不阻塞
        obs = service.get(ref)              # 结果就绪则返回，否则 None
        service.close()

    on_observation 可选回调，在每次新观察结果就绪时触发，
    参数为 VoiceObservation。
    """

    def __init__(
        self,
        on_observation: Callable[[VoiceObservation], None] | None = None,
    ) -> None:
        self._queue: Queue[tuple[VoiceRef, bytes]] = Queue(
            maxsize=config.VOICE_STATE_QUEUE_SIZE
        )
        # cache: VoiceRef → (VoiceObservation, observed_at)
        self._cache: OrderedDict[VoiceRef, tuple[VoiceObservation, float]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._ref_counter = 0
        self._ref_lock = threading.Lock()
        self._recognizer = None
        self._recognizer_lock = threading.Lock()
        self._on_observation = on_observation
        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._run,
            name="soul-tty-voice-state",
            daemon=True,
        )
        self._worker.start()

    # ── 公开 API ────────────────────────────────────────────────────

    def submit(self, pcm: bytes) -> VoiceRef | None:
        """提交一段完整的 utterance PCM 做异步分析。

        返回 VoiceRef，可用于后续查询结果。队列满时丢弃最旧任务。
        语音太短（< VOICE_STATE_MIN_UTTERANCE_MS）时返回 None。
        """
        if not pcm or not config.VOICE_STATE_ENABLED:
            return None
        # 16kHz int16 mono = 32 bytes/ms
        bytes_per_ms = max(1, (config.SAMPLE_RATE * 2) // 1000)
        duration_ms = len(pcm) // bytes_per_ms
        if duration_ms < config.VOICE_STATE_MIN_UTTERANCE_MS:
            return None
        with self._ref_lock:
            self._ref_counter += 1
            ref = self._ref_counter
        try:
            self._queue.put_nowait((ref, pcm))
        except Full:
            # 队列满：丢最旧任务
            try:
                self._queue.get_nowait()
                self._queue.put_nowait((ref, pcm))
            except (Full, Empty):
                pass
        return ref

    def get(self, ref: VoiceRef) -> VoiceObservation | None:
        """查询指定 ref 的观察结果，超出 TTL 返回 None。"""
        with self._cache_lock:
            entry = self._cache.get(ref)
            if entry is None:
                return None
            obs, observed_at = entry
            if time.monotonic() - observed_at > config.VOICE_STATE_RESULT_TTL_S:
                return None
            return obs

    def get_many(self, refs: tuple[VoiceRef | None, ...]) -> list[VoiceObservation]:
        """批量查询多个 ref，超出 TTL 的条目被忽略。"""
        now = time.monotonic()
        ttl = config.VOICE_STATE_RESULT_TTL_S
        with self._cache_lock:
            results = []
            for ref in refs:
                if ref is None:
                    continue
                entry = self._cache.get(ref)
                if entry is None:
                    continue
                obs, observed_at = entry
                if now - observed_at <= ttl:
                    results.append(obs)
            return results

    def get_indexed(
        self, items: tuple[tuple[int, VoiceRef], ...]
    ) -> list[tuple[int, VoiceObservation]]:
        """批量查询，带 turn index，超出 TTL 的条目被忽略。"""
        now = time.monotonic()
        ttl = config.VOICE_STATE_RESULT_TTL_S
        with self._cache_lock:
            return [
                (turn_idx, obs)
                for turn_idx, ref in items
                if ref in self._cache
                and (obs := self._cache[ref][0])
                and (now - self._cache[ref][1]) <= ttl
            ]

    def latest(self) -> VoiceObservation | None:
        """返回最近一次完成的观察结果，超出 TTL 返回 None。"""
        now = time.monotonic()
        ttl = config.VOICE_STATE_RESULT_TTL_S
        with self._cache_lock:
            if not self._cache:
                return None
            for obs, observed_at in reversed(list(self._cache.values())):
                if now - observed_at <= ttl:
                    return obs
            return None

    def close(self) -> None:
        self._stop.set()
        # 队列满时先腾出一个空位，确保哨兵一定送达唤醒 worker。
        for _ in range(2):
            try:
                self._queue.put_nowait((0, b""))
                break
            except Full:
                try:
                    self._queue.get_nowait()
                except Empty:
                    break
        if self._worker.is_alive():
            self._worker.join(timeout=1.0)

    # ── 内部 ────────────────────────────────────────────────────────

    def _get_recognizer(self):
        """懒加载。第一次 submit 后才 load，不阻塞启动。"""
        if self._recognizer is None:
            with self._recognizer_lock:
                if self._recognizer is None:
                    self._recognizer = _load_recognizer()
        return self._recognizer

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ref, pcm = self._queue.get(timeout=1.0)
            except Exception:
                continue
            if self._stop.is_set():
                return
            try:
                recognizer = self._get_recognizer()
            except Exception as exc:
                logger.warning("SenseVoice 加载失败: %s", exc)
                continue
            obs = _decode(pcm, recognizer)
            if obs is None:
                continue
            with self._cache_lock:
                self._cache[ref] = (obs, time.monotonic())
                # TTL 清理
                self._evict_old()
            if self._on_observation is not None:
                try:
                    self._on_observation(obs)
                except Exception:
                    pass

    def _evict_old(self) -> None:
        """移除超出 TTL 的缓存条目，最多保留 2x 队列大小。"""
        now = time.monotonic()
        ttl = config.VOICE_STATE_RESULT_TTL_S
        max_cache = config.VOICE_STATE_QUEUE_SIZE * 2
        # 先按 TTL 过期清理，再按容量上限清理
        expired = [
            ref for ref, (_, ts) in self._cache.items()
            if now - ts > ttl
        ]
        for ref in expired:
            self._cache.pop(ref, None)
        while len(self._cache) > max_cache:
            self._cache.popitem(last=False)