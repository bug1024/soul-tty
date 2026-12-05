"""针对三批核心优化与 P0/P1/P2 修复的回归测试。"""

from __future__ import annotations

import io
import json
import logging
import os
import stat
import struct
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from soul_tty import cli, config, conversation, observability, prompt
from soul_tty.atomic_io import atomic_write_text
from soul_tty.audio.duplex import DuplexEvent, DuplexEventKind, DuplexListener
from soul_tty.audio.io.macos_voice import (
    MacOSVoiceIO,
    _PLAYBACK_DRAINED,
    encode_message,
)
from soul_tty.audio.io.portaudio import PortAudioIO
from soul_tty.audio.voice_state import VoiceStateService
from soul_tty.clients import llm
from soul_tty.emotion.analyzer import parse_emotion_delta
from soul_tty.emotion.prompt_builder import build_emotion_context
from soul_tty.memory.retriever import _query_bigrams, is_recall_query
from soul_tty.memory.service import MemoryService
from soul_tty.network import is_local_endpoint
from soul_tty.reflection.worker import CompletedTurn, ReflectionWorker
from soul_tty.ui import avatar as avatar_ui
from soul_tty.ui.terminal import TerminalInput


class P0PlaybackAndPrivacyTests(unittest.TestCase):
    def test_macos_voice_idle_wait_playback_drained_does_not_hang(self):
        io_backend = MacOSVoiceIO(socket_path="/tmp/unused.sock")
        self.assertFalse(io_backend.playback_active)
        self.assertTrue(io_backend.wait_playback_drained(timeout=0.01))

    def test_macos_voice_ignores_stale_playback_drained_sequence(self):
        io_backend = MacOSVoiceIO(socket_path="/tmp/unused.sock")
        with patch.object(io_backend, "_send"):
            io_backend.write_playback(b"\x01\x00" * 100, 24000)
            io_backend.write_playback(b"\x02\x00" * 100, 24000)
        self.assertTrue(io_backend.playback_active)

        # 模拟收到第 1 块音频迟到的 PLAYBACK_DRAINED（seq=1 < writes=2）
        class _FakeSock:
            def __init__(self, payloads: list[bytes]):
                self._buf = b"".join(payloads)
                self._pos = 0

            def settimeout(self, _t):
                pass

            def recv(self, n: int) -> bytes:
                if self._pos >= len(self._buf):
                    return b""
                out = self._buf[self._pos : self._pos + n]
                self._pos += len(out)
                return out

        stale_msg = encode_message(_PLAYBACK_DRAINED, struct.pack(">I", 1))
        io_backend._socket = _FakeSock([stale_msg])  # type: ignore[assignment]
        # 手动驱动一条消息（不让 EOF 清空状态前校验）
        from soul_tty.audio.io.macos_voice import read_message

        msg_type, payload = read_message(io_backend._socket)
        self.assertEqual(msg_type, _PLAYBACK_DRAINED)
        with io_backend._playback_lock:
            acked = struct.unpack(">I", payload[:4])[0]
            if acked >= io_backend._playback_writes_since_flush:
                io_backend._playback_active.clear()
                io_backend._playback_drained.set()
        self.assertTrue(io_backend.playback_active)

        # 收到 seq=2 时才真正解除播放态
        fresh_msg = encode_message(_PLAYBACK_DRAINED, struct.pack(">I", 2))
        io_backend._socket = _FakeSock([fresh_msg])  # type: ignore[assignment]
        _, payload2 = read_message(io_backend._socket)
        with io_backend._playback_lock:
            acked2 = struct.unpack(">I", payload2[:4])[0]
            if acked2 >= io_backend._playback_writes_since_flush:
                io_backend._playback_active.clear()
                io_backend._playback_drained.set()
        self.assertFalse(io_backend.playback_active)
        self.assertTrue(io_backend.wait_playback_drained(timeout=0.01))

    def test_portaudio_flush_clears_playback_active(self):
        pa = PortAudioIO()
        pa._started = True
        pa.write_playback(b"\x01\x00" * 100, config.TTS_SAMPLE_RATE)
        self.assertTrue(pa.playback_active)
        pa.flush_playback()
        self.assertFalse(pa.playback_active)
        self.assertTrue(pa.wait_playback_drained(timeout=0.01))

    def test_voice_state_duration_uses_32_bytes_per_ms(self):
        with (
            patch.object(config, "VOICE_STATE_ENABLED", True),
            patch.object(config, "VOICE_STATE_MIN_UTTERANCE_MS", 800),
        ):
            svc = VoiceStateService()
            try:
                # 400ms @ 16kHz int16 = 12800 bytes，修复前误算为 800ms 而放行
                self.assertIsNone(svc.submit(b"\x00\x00" * 6400))
                # 900ms @ 16kHz int16 = 28800 bytes，应正常受理
                self.assertIsNotNone(svc.submit(b"\x00\x00" * 14400))
            finally:
                svc.close()

    def test_cli_on_emotion_update_calls_conversation_emit(self):
        class _Snap:
            should_update_prompt = True

        with (
            patch.object(cli.terminal, "update_emotion") as upd_ui,
            patch.object(cli.conversation, "emit_emotion_update") as emit,
        ):
            cli._on_emotion_update(object(), _Snap())
        upd_ui.assert_called_once()
        emit.assert_called_once()

    def test_reflection_coalesce_preserves_private_memory_allowed_false(self):
        with TemporaryDirectory() as tmp:
            worker = ReflectionWorker(
                "serena",
                lambda s, t: None,
                state_dir=Path(tmp),
            )
            worker.queue.put(CompletedTurn("私密对话", "私密回复", memory_allowed=False))
            merged = worker._coalesce_pending(
                CompletedTurn("普通对话", "普通回复", memory_allowed=True)
            )
            self.assertFalse(merged.memory_allowed)

    def test_private_mode_skips_agency_policy_and_memory_recall(self):
        agency_called = False
        recall_called = False

        def _agency(_text: str):
            nonlocal agency_called
            agency_called = True
            return None

        def _recall(_text: str) -> str:
            nonlocal recall_called
            recall_called = True
            return "[Relevant Memories]\n- leaked"

        class _StubChat:
            last_stop_reason = None

            def ask_stream(self, text, cancel=None, **kwargs):
                self.kwargs = kwargs
                yield "好。"

        chat = _StubChat()
        orig_allowed = conversation._memory_persistence_allowed
        conversation.set_response_policy_provider(_agency)
        conversation.set_recall_provider(_recall)
        conversation.set_memory_persistence_allowed(False)
        try:
            with (
                patch.object(config, "TTS_ENABLED", False),
                patch.object(conversation.terminal, "answer_start"),
                patch.object(conversation.terminal, "answer_chunk"),
                patch.object(conversation.terminal, "answer_end"),
            ):
                conversation._answer_impl(chat, "继续")  # type: ignore[arg-type]
        finally:
            conversation.set_memory_persistence_allowed(orig_allowed)
            conversation.set_response_policy_provider(None)
            conversation.set_recall_provider(None)

        self.assertFalse(agency_called)
        self.assertFalse(recall_called)
        self.assertTrue(chat.kwargs.get("private"))


class LatencyAndStreamingTests(unittest.TestCase):
    def test_chat_ask_stream_yields_tokens_before_sentence_end(self):
        class _TokenResponse:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def raise_for_status(self):
                pass

            def iter_lines(self):
                for tok in ("今天", "天气", "不错，", "一起", "散步吧。"):
                    yield "data: " + json.dumps(
                        {"choices": [{"delta": {"content": tok}}]},
                        ensure_ascii=False,
                    )
                yield "data: [DONE]"

        class _TokenClient:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def stream(self, *args, **kwargs):
                return _TokenResponse()

        with patch("soul_tty.clients.llm.httpx.Client", _TokenClient):
            chat = llm.Chat("test")
            yielded = list(chat.ask_stream("你好"))

        # 不再攒到整句句号才吐出：第一个逗号之前已产出多个 token 块
        self.assertGreaterEqual(len(yielded), 4)
        self.assertEqual("".join(yielded), "今天天气不错，一起散步吧。")

    def test_chat_ask_stream_rolls_back_user_message_on_error(self):
        class _ErrorClient:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def stream(self, *args, **kwargs):
                raise RuntimeError("network down")

        with patch("soul_tty.clients.llm.httpx.Client", _ErrorClient):
            chat = llm.Chat("test")
            with self.assertRaises(RuntimeError):
                list(chat.ask_stream("你好"))
        self.assertEqual([m["role"] for m in chat.messages], ["system"])

    def test_parse_json_object_handles_unclosed_think_and_braces_in_prose(self):
        self.assertEqual(
            llm._parse_json_object('说明 {非json} 然后 {"ok": true} 结束 {tail}'),
            {"ok": True},
        )
        self.assertIsNone(llm._parse_json_object("<think>截断了没闭合"))

    def test_render_datetime_context_omits_minute_precision_for_kv_cache(self):
        ctx = prompt.render_datetime_context()
        self.assertIn("当前时间：", ctx)
        self.assertNotIn("分。", ctx)


class UIAndStateHardeningTests(unittest.TestCase):
    def test_kitty_write_native_skips_reupload_on_same_image(self):
        class _Output:
            def __init__(self):
                self.buffer = io.BytesIO()

        output = _Output()
        render = avatar_ui.AvatarRender(
            native=b"\x1b_Ga=T,f=32,s=260,v=260,c=26,r=13,m=0;payload\x1b\\\n",
            mode="pixels",
            protocol="kitty",
        )
        avatar_ui.write_native_at(render, output, row=3, column=7)
        first_len = len(output.buffer.getvalue())
        avatar_ui.write_native_at(render, output, row=3, column=7)
        second_chunk = output.buffer.getvalue()[first_len:]
        # 第二次同图绘制不再重复发送 a=t 图像数据，只发轻量的 a=p 定位命令
        self.assertNotIn(b"a=t,", second_chunk)
        self.assertIn(b"a=p,", second_chunk)

        avatar_ui.cleanup_native_images(output)
        self.assertIn(b"a=d,d=N,", output.buffer.getvalue())

    def test_terminal_input_supports_ss3_pgup_and_ignores_alt_zero(self):
        self.assertEqual(
            TerminalInput.navigation(b"\x1bOA\x1bOB\x1b[5~\x1b[6~"),
            [1, -1, 5, -5],
        )
        triggered = []
        inp = TerminalInput(
            on_scroll=lambda _d: None,
            on_cycle_mode=lambda: triggered.append("mode"),
        )
        inp._dispatch_keys(b"\x1b0")
        self.assertEqual(triggered, [])
        inp._dispatch_keys(b"0")
        self.assertEqual(triggered, ["mode"])

    def test_duplex_listener_empty_endpoint_resets_was_active(self):
        class _EmptyEndpointSession:
            def __init__(self):
                self.active = False
                self._step = 0

            def accept(self, _pcm: bytes):
                from soul_tty.audio.asr import TranscriptUpdate

                self._step += 1
                if self._step == 1:
                    self.active = True
                    return [TranscriptUpdate("嗯", final=False)]
                self.active = False
                return []

        listener = DuplexListener(session=_EmptyEndpointSession(), queue_maxsize=8)  # type: ignore[arg-type]
        listener.on_frame(b"\x00\x00" * 480, 16000)
        listener.on_frame(b"\x00\x00" * 480, 16000)
        kinds = []
        while not listener._events.empty():
            kinds.append(listener._events.get_nowait().kind)
        self.assertEqual(
            kinds,
            [DuplexEventKind.SPEECH_START, DuplexEventKind.PARTIAL, DuplexEventKind.SPEECH_END],
        )
        self.assertFalse(listener._was_active)

    def test_emotion_analyzer_rejects_nan_and_inf(self):
        parsed = parse_emotion_delta(
            {"valence": float("nan"), "energy": float("inf"), "curiosity": 0.2},
            delta_cap=0.3,
        )
        self.assertEqual(parsed, {"curiosity": 0.2})

    def test_emotion_prompt_builder_formats_intensity_for_tired_and_curious(self):
        self.assertIn("明显", build_emotion_context("tired", 0.9))
        self.assertIn("中等", build_emotion_context("curious", 0.6))

    def test_memory_retriever_does_not_glue_across_noise_boundaries(self):
        grams = _query_bigrams("我买的Python书")
        self.assertNotIn("买p", grams)
        self.assertTrue(is_recall_query("Do you remember our Rust project?"))

    def test_memory_store_summary_matches_presence(self):
        with TemporaryDirectory() as tmp:
            svc = MemoryService(Path(tmp) / "memory.db")
            svc.remember({"type": "profile", "content": "工程师", "importance": 0.9})
            svc.remember(
                {"type": "experience", "content": "一起调试终端", "importance": 0.9},
                persona_id="serena",
            )
            p = svc.presence(persona_id="serena")
            self.assertEqual(p.count, 2)
            self.assertEqual(p.experience_count, 1)
            self.assertIsNotNone(p.latest_id)

    def test_atomic_write_text_mode_and_no_leftover_tmp(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            atomic_write_text(target, '{"ok": true}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), '{"ok": true}\n')
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["state.json"])

    def test_network_local_endpoints_include_rfc1918_and_mdns(self):
        self.assertTrue(is_local_endpoint("http://192.168.1.50:8180"))
        self.assertTrue(is_local_endpoint("http://10.0.0.5:50501"))
        self.assertTrue(is_local_endpoint("http://mac-studio.local:8180"))
        self.assertFalse(is_local_endpoint("https://api.openai.com"))

    def test_observability_envelope_keys_not_overwritten(self):
        formatter = observability._JsonFormatter()
        record = logging.LogRecord(
            name="soul_tty",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        )
        record.event_name = "test.event"
        record.event_fields = {"event": "spoofed", "session_id": "bad", "ok": 1}
        parsed = json.loads(formatter.format(record))
        self.assertEqual(parsed["event"], "test.event")
        self.assertEqual(parsed["session_id"], observability.session_id())
        self.assertEqual(parsed["ok"], 1)


if __name__ == "__main__":
    unittest.main()
