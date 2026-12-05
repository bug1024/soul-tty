"""Soul TTY（终端之魂）命令行入口。"""

import argparse
import os
import signal
import sys
import threading
import time

from . import config, conversation, observability, presence, prompt, reflection
from .clients import llm
from .personas import apply_persona, available_personas, load_persona
from .personas.models import AvatarOutfit
from .ui import terminal


def _tts_description() -> str | None:
    if not config.TTS_ENABLED:
        return None
    if config.TTS_BACKEND == "macos":
        return f"macOS {config.MACOS_VOICE} (低延迟)"
    return f"{config.MLX_TTS_URL} (MLX Qwen3-TTS / {config.MLX_TTS_VOICE})"


def _on_emotion_update(emotion_service, snap) -> None:
    """EmotionService 可视化与 prompt 热更新共用一份快照。"""
    terminal.update_emotion(snap)
    if snap.should_update_prompt:
        conversation.emit_emotion_update(emotion_service, snap)


def _main() -> None:
    parser = argparse.ArgumentParser(prog="soul-tty", description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=["personas", "outfits", "memory", "relationship"],
        help="列出人格/头像套装，或管理 Memory 与亲密状态",
    )
    parser.add_argument(
        "--persona",
        default=os.environ.get("SOUL_TTY_PERSONA", "serena"),
        help="人格 id 或 YAML 文件路径（默认: serena）",
    )
    parser.add_argument(
        "--name",
        default=os.environ.get("AGENT_NAME"),
        help="临时覆盖 Agent 显示名称",
    )
    parser.add_argument(
        "--outfit",
        default=os.environ.get("SOUL_TTY_OUTFIT"),
        help="启动时选择头像套装，例如 default、late-night、work",
    )
    parser.add_argument("--file", help="用 WAV 文件测 ASR->LLM 链路")
    parser.add_argument("--text", help="跳过 ASR 直测 LLM（含 TTS 播放）")
    parser.add_argument(
        "--audio-backend",
        default=os.environ.get("AUDIO_IO_BACKEND", "portaudio"),
        choices=["portaudio", "macos_voice"],
        help=(
            "音频 I/O 后端（commit 03+ 生效；macos_voice 需 Swift helper 启动）"
        ),
    )
    parser.add_argument(
        "subargs",
        nargs="*",
        help="传给子命令的参数（仅 memory 使用）",
    )
    args = parser.parse_args()

    # 把 CLI 显式传入的值同时回写到环境变量与 config 模块属性。
    os.environ["AUDIO_IO_BACKEND"] = args.audio_backend
    config.AUDIO_IO_BACKEND = args.audio_backend

    if args.command == "personas":
        for persona in available_personas():
            print(f"{persona.id:<12} {persona.display_name}  {persona.tagline}")
        return

    if args.command == "memory":
        from .memory.cli import run_memory

        rc = run_memory(args.subargs)
        raise SystemExit(rc)

    if args.command == "relationship":
        from .reflection.cli import run_relationship

        try:
            relationship_persona = load_persona(args.persona)
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        rc = run_relationship(
            args.subargs,
            persona_id=relationship_persona.id,
        )
        raise SystemExit(rc)

    try:
        persona = load_persona(args.persona)
        if args.command == "outfits":
            avatar = persona.appearance.avatar
            if avatar is None:
                print(f"{persona.display_name} 没有头像套装")
                return
            selected = args.outfit or avatar.selected_outfit
            avatar.wearing(selected)
            for outfit in avatar.outfits:
                if outfit.hidden:
                    continue
                marker = " (当前)" if outfit.id == selected else ""
                print(f"{outfit.id:<12} {outfit.label}{marker}")
            return
        if args.outfit:
            persona = persona.wearing(args.outfit)
        if args.name:
            persona = persona.renamed(args.name)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    apply_persona(persona)
    if persona.appearance.avatar is not None:
        conversation.set_memory_persistence_allowed(
            persona.appearance.avatar.outfit.memory_enabled
        )
    terminal.configure(persona)

    # 日期与时段段落：启动时写入，仅在跨日期/跨时段时才刷新，避免破坏 KV Cache
    _last_datetime_ctx = prompt.render_datetime_context()
    prompt.builder().set_section("datetime", _last_datetime_ctx)
    prompt.refresh()

    def _refresh_datetime() -> None:
        nonlocal _last_datetime_ctx
        rendered = prompt.render_datetime_context()
        if rendered == _last_datetime_ctx:
            return
        _last_datetime_ctx = rendered
        prompt.builder().set_section("datetime", rendered)
        current = prompt.refresh()
        chat = getattr(conversation, "_active_chat", None)
        if chat is not None:
            chat.update_system_prompt(current)

    _datetime_timer = threading.Event()
    def _datetime_tick() -> None:
        while not _datetime_timer.wait(60):
            _refresh_datetime()
    threading.Thread(target=_datetime_tick, daemon=True).start()

    # Initialize EmotionService
    emotion_service = None
    if config.EMOTION_ENABLED:
        from .emotion import EmotionService
        from .emotion.state import load_runtime, save_runtime

        existing = load_runtime(config.SOUL_TTY_STATE_DIR)
        save_runtime(config.SOUL_TTY_STATE_DIR, existing + 1)

        baseline = persona.personality.mood_baseline
        emotion_service = EmotionService(
            persona_id=persona.id,
            baseline=baseline,
            state_dir=config.SOUL_TTY_STATE_DIR if config.EMOTION_PERSIST else None,
            jitter=0.1,
            ema_rate=config.EMOTION_EMA_RATE,
            delta_cap=config.EMOTION_DELTA_CAP,
            decay_rate=config.EMOTION_DECAY_RATE,
            intensity_update_threshold=config.EMOTION_PROMPT_UPDATE_INTENSITY,
            on_update=lambda snap: (
                _on_emotion_update(emotion_service, snap)
            ),
            decay_interval_s=config.EMOTION_DECAY_INTERVAL_S,
            idle_threshold_s=config.EMOTION_IDLE_THRESHOLD_S,
        )
        prompt.builder().set_section("emotion", emotion_service.render_context())
        prompt.refresh()
        emotion_service.start_decay_thread()
        terminal.configure_emotion(emotion_service)
        conversation.set_user_activity_provider(emotion_service.user_activity)
        # TTS 链路：每段回答开始时取一次 emotion snapshot 作为 instruct，
        # 整段播放期间锁定同一份指令，避免同一句话中途换语气。
        conversation.set_emotion_instruct_provider(
            emotion_service.current_tts_instruct
        )

    model_started_at = time.perf_counter()
    try:
        main_model = llm.pick_model(config.LLM_URL, config.LLM_MODEL)
    except Exception as exc:
        observability.exception(
            "startup.llm_unavailable",
            "主 LLM 服务不可用",
            endpoint=config.LLM_URL,
        )
        print(f"主 LLM 服务不可用: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    observability.event(
        "startup.main_model.ready",
        duration_ms=observability.elapsed_ms(model_started_at),
        model=main_model,
    )

    # 辅助 LLM 默认走主 LLM（同 URL/同 model）；只有用户显式配置了不同的
    # AUX_LLM_URL 才单独去 auto-discover 一个独立模型，避免无谓请求。
    aux_model = main_model
    aux_url = config._resolve_aux_url()
    aux_model_name = config._resolve_aux_model()
    if aux_url != config.LLM_URL or aux_model_name != config.LLM_MODEL:
        try:
            aux_model = llm.pick_model(aux_url, aux_model_name)
        except Exception:
            observability.exception(
                "startup.aux_llm_fallback",
                "辅助 LLM 不可用，回退主模型",
                endpoint=aux_url,
            )
            aux_model = main_model

    observability.event(
        "runtime.ready",
        persona=persona.id,
        model=main_model,
        llm_endpoint=config.LLM_URL,
        aux_shared=aux_url == config.LLM_URL,
        tts_backend=config.TTS_BACKEND,
        audio_backend=config.AUDIO_IO_BACKEND,
        duplex=config.DUPLEX_ENABLED,
        memory=config.MEMORY_ENABLED,
        reflection=config.REFLECTION_ENABLED,
        agency=config.AGENCY_ENABLED,
    )

    launch_context = (
        presence.LaunchContext()
        if args.text or args.file
        else presence.record_launch(persona.id)
    )
    terminal.configure_presence(launch_context)

    relationship_state = None
    relationship_service = None
    agency_service = None
    memory_service = None
    terminal.configure_agency()
    terminal.configure_memory()
    terminal.configure_reflection()

    # VoiceStateService：异步声音感知，独立于 REFLECTION_ENABLED。
    # UI 更新走回调，Reflection 消费走 voice_service.get_indexed()。
    voice_service = None
    if config.VOICE_STATE_ENABLED:
        from .audio.voice_state import VoiceStateService

        def _on_voice_observation(obs):
            terminal.update_voice_observation(
                obs.emotion, obs.event, obs.language
            )

        voice_service = VoiceStateService(on_observation=_on_voice_observation)
        conversation.set_voice_submit_provider(voice_service.submit)

    if config.REFLECTION_ENABLED:

        def evaluate(
            state: reflection.RelationshipState,
            turn: reflection.CompletedTurn,
        ) -> dict | None:
            # 当前 mood 由 EmotionService 持有；评估时把它的快照喂给 LLM
            # 当 prompt context，让打分参考 Soul 的真实情绪状态。
            current_mood = (
                emotion_service.snapshot().mood
                if emotion_service is not None
                else "calm"
            )

            # voice_context：读取已完成的声音观察，不等待、不阻塞
            voice_context = ""
            if voice_service is not None:
                indexed_items: list[tuple[int, int]] = []
                # coalesced turn：用预建的 voice_indexed
                if turn.voice_indexed:
                    indexed_items = list(turn.voice_indexed)
                # 单轮 turn：用 voice_ref
                elif turn.voice_ref is not None:
                    indexed_items = [(1, turn.voice_ref)]
                if indexed_items:
                    from .audio.voice_state import render_voice_context

                    indexed_obs = voice_service.get_indexed(tuple(indexed_items))
                    voice_context = render_voice_context(observations=[], indexed=indexed_obs)

            result = llm.evaluate_relationship(
                aux_model,
                persona.display_name,
                state.bond,
                state.level,
                current_mood,
                turn.user_text,
                turn.agent_text,
                voice_context=voice_context,
            )
            # 禁止持久化的会话既不进入 Memory，也不能留下 Agency inner thread。
            if result is not None and not turn.memory_allowed:
                result.pop("inner_thread", None)
            return result

        def on_relationship_update(state) -> None:
            if not config.BOND_ENABLED:
                return
            current_mood = (
                emotion_service.snapshot().mood
                if emotion_service is not None
                else "calm"
            )
            terminal.update_relationship(state, mood=current_mood)
            # 同步更新 Bond Context 到 system prompt 并推送给活跃 Chat
            prompt.builder().set_section(
                "bond", reflection.render_bond_context(state)
            )
            current_prompt = prompt.refresh()
            active_chat = getattr(conversation, "_active_chat", None)
            if active_chat is not None:
                active_chat.update_system_prompt(current_prompt)

        def on_evaluation_result(payload: dict) -> None:
            """把 Reflection 的状态分量分发给各自服务。"""
            inner_thread = payload.get("inner_thread") or {}
            if agency_service is not None and isinstance(inner_thread, dict):
                content = str(inner_thread.get("content", "")).strip()
                if content:
                    agency_service.add_thought(content)
                    terminal.update_agency(agency_service.state)
            if emotion_service is None:
                return
            emotion_delta = payload.get("emotion_delta") or {}
            expression_state = payload.get("expression_state") or {}
            style = expression_state.get("style", "")
            # 既无情绪变化、又无 expression 信号时跳过 apply_delta；
            # 空串是"LLM 没明确表态"的占位，由 ExpressionService 决定回退。
            if not emotion_delta and not style:
                return
            try:
                # EmotionService.apply_delta 内部会把 expression_hint 转给
                # ExpressionService.resolve 完成合法性收敛。
                emotion_service.apply_delta(emotion_delta, expression_hint=style)
            except Exception:
                pass

        relationship_service = reflection.ReflectionWorker(
            persona.id,
            evaluate,
            on_relationship_update,
            on_evaluation_result,
        )
        terminal.configure_reflection(relationship_service)
        relationship_state = relationship_service.state

        # 初始 Bond Context 注入 system prompt
        if config.BOND_ENABLED:
            prompt.builder().set_section(
                "bond", reflection.render_bond_context(relationship_state)
            )
            prompt.refresh()

        # 把 Memory 接入同一条反思旁路。共享 idle 窗口、独立推理：
        # 关系评估后串行调用一次 memory_extractor，buffer 与 queue 解耦。
        if config.MEMORY_ENABLED:
            from .memory.extractor import extract_from_turns
            from .memory.service import MemoryService

            memory_service = MemoryService(config.MEMORY_DB_PATH)
            terminal.configure_memory(
                memory_service.presence(persona_id=persona.id)
                if memory_service.available
                else None
            )

            def memory_extractor(turns):
                return extract_from_turns(
                    memory_service,
                    persona_id=persona.id,
                    display_name=persona.display_name,
                    model=aux_model,
                    turns=turns,
                )

            def on_memory_updated() -> None:
                """抽取真正落库后才重渲染 [User Context] 常驻段。"""
                if not memory_service.available:
                    return
                prompt.builder().set_section(
                    "profile", memory_service.render_resident_context()
                )
                current_prompt = prompt.refresh()
                conversation_active = getattr(
                    conversation, "_active_chat", None
                )
                if conversation_active is not None:
                    conversation_active.update_system_prompt(current_prompt)
                terminal.update_memory(
                    memory_service.presence(persona_id=persona.id)
                )

            relationship_service.memory_extractor = memory_extractor
            relationship_service.on_memory_updated = on_memory_updated

            # 启动时把已有 global 记忆写到 prompt builder 里
            if memory_service.available:
                prompt.builder().set_section(
                    "profile", memory_service.render_resident_context()
                )
                prompt.refresh()

            # 主对话每轮走 service.recall，按需注入临时 recall 段
            def recall_for_conversation(user_text: str, _pid=persona.id) -> str:
                recalled = memory_service.recall(user_text, persona_id=_pid)
                if recalled:
                    terminal.update_memory(
                        memory_service.presence(persona_id=_pid)
                    )
                return recalled

            conversation.set_recall_provider(recall_for_conversation)

        initial_mood = (
            emotion_service.snapshot().mood
            if emotion_service is not None
            else "calm"
        )
        terminal.configure_relationship(
            relationship_state.bond,
            relationship_state.level,
            initial_mood,
            relationship_state.inner_voice,
            relationship_state.interaction_count,
            relationship_state.recent_events,
        )
        reflection.install(relationship_service)
        relationship_service.start()
    else:
        terminal.configure_relationship()

    # Agency 位于 Conversation Brain 之前：每轮只做本地决策，不调用辅助
    # LLM，也不等待状态落盘。Emotion 只提供当前 mood 快照，二者不互相改写。
    if config.AGENCY_ENABLED:
        from .agency import AgencyService, ResponsePolicy
        agency_path = (
            config.AGENCY_STATE_PATH
            if "AGENCY_STATE_PATH" in os.environ
            else config.SOUL_TTY_STATE_DIR
            / "agency"
            / f"{reflection.safe_persona_id(persona.id)}.json"
        )
        try:
            agency_service = AgencyService(
                agency_path,
                policy=ResponsePolicy(
                    silence_rate=config.AGENCY_SILENCE_RATE,
                    change_topic_rate=config.AGENCY_CHANGE_TOPIC_RATE,
                    ask_rate=config.AGENCY_ASK_RATE,
                    answer_and_lead_rate=config.AGENCY_ANSWER_AND_LEAD_RATE,
                    self_express_rate=config.AGENCY_SELF_EXPRESS_RATE,
                    initiative_debt_threshold=(
                        config.AGENCY_INITIATIVE_DEBT_THRESHOLD
                    ),
                    max_passive_answers=config.AGENCY_MAX_PASSIVE_ANSWERS,
                    min_turns_before_silence=(
                        config.AGENCY_MIN_TURNS_BEFORE_SILENCE
                    ),
                ),
            )
        except Exception:
            observability.exception(
                "agency.startup.error",
                "Agency 初始化失败，已降级为正常回答",
            )
            agency_service = None

        if agency_service is not None:
            terminal.configure_agency(agency_service.state)

            def decide_response(user_text: str):
                current_mood = (
                    emotion_service.snapshot().mood
                    if emotion_service is not None
                    else "calm"
                )
                relationship_level = (
                    relationship_service.state.level
                    if relationship_service is not None
                    else ""
                )
                decision = agency_service.decide(
                    user_text,
                    mood=current_mood,
                    relationship_level=relationship_level,
                )
                terminal.update_agency(agency_service.state)
                return decision

            conversation.set_response_policy_provider(decide_response)

    outfit_greeting_generator = None
    if config.LLM_GREETING_ENABLED:

        def outfit_greeting_generator(outfit: AvatarOutfit) -> str | None:
            state = (
                relationship_service.state
                if relationship_service is not None
                else None
            )
            snap = emotion_service.snapshot() if emotion_service is not None else None
            return llm.generate_outfit_greeting(
                aux_model,
                persona.display_name,
                terminal.day_period(),
                outfit.label,
                outfit.description,
                relationship_tier=state.level if state is not None else "",
                mood=snap.mood if snap is not None else "calm",
                expression=snap.expression if snap is not None else "neutral",
            )

    terminal.configure_outfit_greetings(outfit_greeting_generator)

    # 注册 SIGTERM / SIGHUP 处理器，确保收到终止信号时也走 finally 恢复终端状态。
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sighup = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else None

    def _handle_terminate(signum, _frame) -> None:
        raise KeyboardInterrupt()

    try:
        signal.signal(signal.SIGTERM, _handle_terminate)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, _handle_terminate)
    except ValueError:
        pass  # 非主线程测试环境

    audio_io = None
    one_shot = bool(args.text or args.file)
    try:
        # 单次 --text / --file 不进入备用屏 Dashboard，避免退出清屏吞掉输出。
        dashboard_started = (
            False
            if one_shot
            else terminal.splash(
                model=main_model,
                tts=_tts_description(),
            )
        )
        if (
            dashboard_started
            and config.LLM_GREETING_ENABLED
        ):
            period = terminal.day_period()
            initial_outfit = (
                persona.appearance.avatar.selected_outfit
                if persona.appearance.avatar is not None
                else None
            )

            def refresh_greeting() -> None:
                started_at = time.perf_counter()
                try:
                    welcome = terminal.welcome_context()
                    greeting = llm.generate_greeting(
                        aux_model,
                        persona.display_name,
                        period,
                        relationship_tier=(
                            relationship_state.level if relationship_state else ""
                        ),
                        repeat_launch=launch_context.repeat_launch,
                        special=launch_context.special_greeting,
                        presence_scene=welcome.scene if welcome else "",
                        presence_state=welcome.state if welcome else "",
                        presence_description=welcome.description if welcome else "",
                    )
                except Exception as exc:
                    observability.exception(
                        "aux.greeting.error",
                        "动态欢迎语生成失败",
                        duration_ms=observability.elapsed_ms(started_at),
                    )
                    if type(exc).__name__ == "ConnectError":
                        terminal.warning(
                            f"无法连接 LLM 服务（{config._resolve_aux_url()}），请确认本地模型服务已启动"
                        )
                    return
                observability.event(
                    "aux.greeting.complete",
                    duration_ms=observability.elapsed_ms(started_at),
                    generated=bool(greeting),
                )
                if greeting:
                    terminal.update_greeting(greeting, outfit_id=initial_outfit)

            threading.Thread(target=refresh_greeting, daemon=True).start()
        if dashboard_started:
            idle_generator = None
            if config.LLM_IDLE_EMOTION_ENABLED:
                last_idle_llm_at = 0.0

                def idle_generator() -> str | None:
                    nonlocal last_idle_llm_at
                    now = time.monotonic()
                    if (
                        now - last_idle_llm_at
                        < config.LLM_IDLE_EMOTION_MIN_INTERVAL_S
                    ):
                        return None
                    last_idle_llm_at = now
                    snap = (
                        emotion_service.snapshot()
                        if emotion_service is not None
                        else None
                    )
                    return llm.generate_idle_emotion(
                        aux_model,
                        persona.display_name,
                        terminal.day_period(),
                        relationship_tier=(
                            relationship_service.state.level
                            if relationship_service is not None
                            else ""
                        ),
                        mood=snap.mood if snap is not None else "calm",
                        expression=snap.expression if snap is not None else "neutral",
                    )

            terminal.start_idle_emotions(idle_generator)

        # commit 07+:duplex + macos_voice 路径下提前创建 audio_io 并注入 tts,
        # 让 StreamingSpeaker._play_loop 把 TTS 也推到 AVAudioEngine,voice-processing
        # 才能拿到 playback reference(完整外放 AEC,不再依赖耳机)。
        if config.DUPLEX_ENABLED and config.AUDIO_IO_BACKEND == "macos_voice":
            from .audio.io import get_audio_io as _get_audio_io
            from .audio import tts as _tts

            audio_io = _get_audio_io("macos_voice")
            audio_started_at = time.perf_counter()
            try:
                audio_io.start()
            except Exception:
                observability.exception(
                    "startup.audio_io.error",
                    "macOS Voice I/O 启动失败",
                    duration_ms=observability.elapsed_ms(audio_started_at),
                )
                raise
            observability.event(
                "startup.audio_io.ready",
                duration_ms=observability.elapsed_ms(audio_started_at),
                backend="macos_voice",
            )
            _tts.set_audio_io(audio_io)

        chat = llm.Chat(main_model)
        if args.text:
            conversation.answer_text(chat, args.text)
        elif args.file:
            conversation.run_file(chat, args.file)
        else:
            conversation.run_microphone(chat)
    except KeyboardInterrupt:
        terminal.goodbye()
    finally:
        try:
            signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sighup is not None and hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, prev_sighup)
        except ValueError:
            pass
        _datetime_timer.set()
        conversation.set_user_activity_provider(None)
        reflection.close()
        if emotion_service is not None:
            emotion_service.stop()
        if voice_service is not None:
            voice_service.close()
        conversation.set_response_policy_provider(None)
        if agency_service is not None:
            agency_service.close()
        if audio_io is not None:
            try:
                audio_io.stop()
            except Exception:
                observability.exception(
                    "shutdown.audio_io.error",
                    "关闭 AudioIO 失败",
                )
        terminal.close()


def main() -> None:
    """安装文件日志后运行 CLI；日志初始化失败也不能阻止语音会话。"""
    started_at = time.perf_counter()
    log_path = None
    try:
        log_path = observability.configure()
    except Exception as exc:
        print(f"soul-tty 日志初始化失败: {exc}", file=sys.stderr)
    observability.event(
        "session.start",
        argv_count=max(0, len(sys.argv) - 1),
        log_file=str(log_path) if log_path else "disabled",
    )
    try:
        _main()
    except Exception:
        observability.exception("session.fatal", "Soul TTY 未处理异常")
        raise
    finally:
        observability.event(
            "session.stop",
            duration_ms=observability.elapsed_ms(started_at),
        )
