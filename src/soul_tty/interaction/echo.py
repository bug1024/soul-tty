"""纯文本回声判定 —— 不依赖音频/ASR,可在任何模块使用。

被 ``conversation.py`` 与 ``interaction/floor.py`` 复用,避免 floor 模块
引入 ``soul_tty.conversation`` 时把 webrtcvad / sherpa / sounddevice
一起拉进来,导致测试在没装音频依赖的环境里 import 就炸。
"""

from __future__ import annotations

import difflib
import re

# 句子结束符 / 切句送 TTS 也在 conversation.py 里复用同一份 regex,
# 但这里只暴露与回声判定相关的常量。
_NON_SPEECH_TEXT = re.compile(r"[^0-9a-z一-鿿]+")


def normalize_speech_text(text: str) -> str:
    """移除标点与空白，得到适合回声比较的紧凑文本。"""
    return _NON_SPEECH_TEXT.sub("", text.lower())


def _best_window_similarity(heard: str, spoken: str, similarity: float = 0.0) -> float:
    """在整段播放文本中寻找与 ASR 结果最相似的局部窗口。

    先用字符集交集做 O(N) 粗筛（若两串共享字符数上限都达不到 similarity，
    直接跳过 SequenceMatcher），避免长回复下每次 PARTIAL 触发 O(N^3) 扫描。
    """
    if not heard or not spoken:
        return 0.0
    n_heard = len(heard)
    n_spoken = len(spoken)
    if n_spoken <= n_heard:
        return difflib.SequenceMatcher(None, heard, spoken).ratio()

    # 快速锚点定位：用 SequenceMatcher 一次求出所有匹配块，定位最可能的窗口中心，
    # 再在命中锚点邻域与末尾窗口上做精确 ratio 评估（覆盖错字/增删字场景）。
    heard_chars = set(heard)
    tolerance = max(2, n_heard // 4)
    min_size = max(3, n_heard - tolerance)
    max_size = min(n_spoken, n_heard + tolerance)
    if min_size > max_size:
        return difflib.SequenceMatcher(None, heard, spoken).ratio()

    # 若全局共享字符比例连门槛一半都不到，直接判定不相似
    if similarity > 0.0:
        shared_total = sum(1 for ch in heard if ch in spoken)
        if (2 * shared_total) / (n_heard + min_size) < similarity:
            return 0.0

    # 用滑窗字符计数 O(N) 筛出高重叠候选起点，再对候选局部窗口跑 SequenceMatcher
    win = min(n_spoken, n_heard)
    from collections import Counter

    heard_counts = Counter(heard)
    window_counts = Counter(spoken[:win])
    overlap = sum(min(window_counts[c], heard_counts[c]) for c in heard_counts)
    scored_starts: list[tuple[int, int]] = [(overlap, 0)]
    for start in range(1, n_spoken - win + 1):
        out_ch = spoken[start - 1]
        in_ch = spoken[start + win - 1]
        if out_ch in heard_counts:
            if window_counts[out_ch] <= heard_counts[out_ch]:
                overlap -= 1
            window_counts[out_ch] -= 1
        if in_ch in heard_counts:
            if window_counts[in_ch] < heard_counts[in_ch]:
                overlap += 1
            window_counts[in_ch] += 1
        scored_starts.append((overlap, start))

    scored_starts.sort(key=lambda item: item[0], reverse=True)
    # 仅在 top 候选起点的邻域验证精确序列相似度
    candidate_starts: list[int] = []
    seen_starts: set[int] = set()
    min_needed = int(similarity * n_heard * 0.5) if similarity > 0.0 else 0
    for ov, st in scored_starts[:12]:
        if ov < min_needed and candidate_starts:
            break
        for delta in (-2, 0, 2):
            pos = max(0, min(n_spoken - min_size, st + delta))
            if pos not in seen_starts:
                seen_starts.add(pos)
                candidate_starts.append(pos)

    best = 0.0
    sizes = (
        sorted({min_size, min(max_size, n_heard), max_size})
        if max_size - min_size > 4
        else list(range(min_size, max_size + 1))
    )
    matcher = difflib.SequenceMatcher(None, heard, "")
    for start in candidate_starts:
        for size in sizes:
            if start + size > n_spoken:
                continue
            matcher.set_seq2(spoken[start : start + size])
            if matcher.real_quick_ratio() <= best:
                continue
            if matcher.quick_ratio() <= best:
                continue
            ratio = matcher.ratio()
            if ratio > best:
                best = ratio
                if similarity > 0.0 and best >= similarity:
                    return best
    return best


def is_probable_echo(
    heard: str, spoken: str, similarity: float = 0.72
) -> bool:
    """判断 ``heard`` 是否更像扬声器回声而非用户插话。

    Args:
        heard: ASR 这次听到的文本。
        spoken: agent 已播放的累计文本。
        similarity: 序列相似度阈值（0~1）。

    Returns:
        True → 当作回声过滤掉；False → 可能是真插话。
    """
    heard_n = normalize_speech_text(heard)
    spoken_n = normalize_speech_text(spoken)
    if not heard_n or not spoken_n:
        return False
    # 两个汉字的精确片段也可以安全识别为回声；单字信息量太低。
    if len(heard_n) >= 2 and heard_n in spoken_n:
        return True
    if len(heard_n) < 3:
        return False
    return _best_window_similarity(heard_n, spoken_n, similarity=similarity) >= similarity


__all__ = ["is_probable_echo", "normalize_speech_text", "_NON_SPEECH_TEXT"]
