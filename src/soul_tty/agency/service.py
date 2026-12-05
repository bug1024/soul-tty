"""Agency 顶层服务：决策在内存完成，状态写盘走阻塞队列旁路。"""

from __future__ import annotations

import queue
import threading
from dataclasses import replace
from pathlib import Path

from .. import observability
from .policy import ResponseDecision, ResponsePolicy
from .state import (
    AgencyState,
    continuity_update,
    evolve_after_decision,
    load_state,
    save_state,
)


class AgencyService:
    def __init__(
        self,
        state_path: Path,
        *,
        policy: ResponsePolicy | None = None,
    ) -> None:
        self.state_path = state_path
        self.policy = policy or ResponsePolicy()
        self._lock = threading.RLock()
        self._state = continuity_update(load_state(state_path))
        self._session_turns = 0
        self._writes: queue.Queue[AgencyState | None] = queue.Queue(maxsize=1)
        self._writer = threading.Thread(
            target=self._write_loop,
            name="soul-tty-agency-state",
            daemon=True,
        )
        self._writer.start()
        self._schedule_save(self._state)

    @property
    def state(self) -> AgencyState:
        with self._lock:
            return self._state

    def decide(
        self,
        user_text: str,
        *,
        mood: str = "calm",
        relationship_level: str = "",
    ) -> ResponseDecision:
        with self._lock:
            # 同一进程内长时间安静也算 continuity，轻微恢复社交能量。
            self._state = continuity_update(self._state)
            decision = self.policy.decide(
                self._state,
                user_text,
                relationship_level=relationship_level,
                session_turn_count=self._session_turns,
            )
            self._state = evolve_after_decision(
                self._state,
                mode=decision.mode.value,
                mood=mood,
                user_text=user_text,
                protected=decision.protected,
            )
            snapshot = self._state
            self._session_turns += 1
        self._schedule_save(snapshot)
        observability.event(
            "agency.state.evolved",
            mode=decision.mode.value,
            initiative_debt=round(snapshot.initiative_debt, 3),
            passive_answer_streak=snapshot.passive_answer_streak,
            pending_thoughts=len(snapshot.unresolved_thoughts),
        )
        return decision

    def add_thought(self, thought: str) -> bool:
        """旁路加入一个未完念头；去重、有界，且不阻塞状态写盘。"""
        compact = " ".join(str(thought).split()).strip()[:120]
        if len(compact) < 4:
            return False
        with self._lock:
            existing = [
                item
                for item in self._state.unresolved_thoughts
                if item != compact
            ]
            thoughts = tuple([compact, *existing][:8])
            self._state = replace(self._state, unresolved_thoughts=thoughts)
            snapshot = self._state
        self._schedule_save(snapshot)
        observability.event(
            "agency.inner_thread.added",
            thought_chars=len(compact),
            pending_count=len(thoughts),
        )
        return True

    def _schedule_save(self, state: AgencyState) -> None:
        try:
            self._writes.put_nowait(state)
            return
        except queue.Full:
            pass
        try:
            self._writes.get_nowait()
        except queue.Empty:
            pass
        try:
            self._writes.put_nowait(state)
        except queue.Full:
            pass

    def _write_loop(self) -> None:
        while True:
            state = self._writes.get()
            if state is None:
                return
            try:
                save_state(self.state_path, state)
            except OSError:
                observability.exception(
                    "agency.state.save_error",
                    "Agency 状态写入失败，本轮继续使用内存状态",
                )

    def close(self) -> None:
        # 先可靠投递停止哨兵并等待 writer 退出，再同步写最终快照；
        # 避免并发 _schedule_save 塞满队列导致早退漏写最新状态。
        for _ in range(4):
            try:
                self._writes.get_nowait()
            except queue.Empty:
                pass
            try:
                self._writes.put_nowait(None)
                break
            except queue.Full:
                continue
        self._writer.join(timeout=1.0)
        try:
            save_state(self.state_path, self.state)
        except OSError:
            observability.exception(
                "agency.state.save_error",
                "Agency 最终状态写入失败",
            )
