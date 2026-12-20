"""歌词头尾版权与演职员信息智能分类与清理模块."""

from __future__ import annotations

import copy
import re
from enum import Enum
from typing import TYPE_CHECKING

from LDDC.common.models import Lyrics, LyricsData, LyricsLine, LyricsWord
from LDDC.core.algorithm import find_closest_match

if TYPE_CHECKING:
    from collections.abc import Sequence


class LineCategory(Enum):
    """歌词行分类标注（与需求文档 0/1/2 对应）."""

    LYRIC = 0  # 正文歌词
    CORE_CREDIT = 1  # 核心信息：歌名 - 作者、作词、作曲、编曲
    EXTRA_CREDIT = 2  # 次要演职员信息与版权声明


class CreditCleanMode(Enum):
    """头尾信息整理模式."""

    NONE = "none"  # 不修改（保留 0 + 1 + 2）
    KEEP_CORE = "keep_core"  # 仅保留核心信息与正文（保留 0 + 1）
    LYRICS_ONLY = "lyrics_only"  # 仅保留正文歌词（保留 0）

    @classmethod
    def from_str(cls, value: str | CreditCleanMode) -> CreditCleanMode:
        if isinstance(value, cls):
            return value
        for item in cls:
            if item.value == value:
                return item
        return cls.KEEP_CORE


# Level 1 核心制作信息键名（归一化后比对）
_CORE_KEY_PATTERNS = re.compile(
    r"^(?:"
    r"作?词|填词|词作|中文作?词|原词|词|"
    r"作?曲|谱曲|曲作|原曲|曲|"
    r"编曲|编配|"
    r"词[/／、&＆]?曲|作词[/／、&＆]?作曲|"
    r"lyric(?:s|ist)?|words?(?:\s+by)?|written\s+by|"
    r"compos(?:er|ed\s+by)|music(?:\s+by)?|"
    r"arrang(?:er|ement|ed\s+by)"
    r")$",
    re.IGNORECASE,
)

# 标题 - 作者 行特征（如 "主角 (《主角》电视剧主题曲) - 王菲"）
_TITLE_ARTIST_PATTERN = re.compile(r"^.{1,80}\s+[-—–]\s+.{1,60}$")

# 通用键值行：左侧为简短角色/字段名，冒号分隔，右侧为内容
_KV_LINE_PATTERN = re.compile(
    r"^\s*(?P<key>[^:：，。！？,.!?\[\]()（）【】]{1,22}?)\s*[：:]\s*(?P<val>.+?)\s*$",
)

# 宽泛的版权/著作权/平台免责声明规则（不写死特定句式）
_COPYRIGHT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:未经.{0,16}(?:许可|授权|同意)|不得.{0,12}(?:翻唱|翻录|转载|使用|商用|传播|复制|修改)|禁止.{0,10}(?:翻唱|翻录|转载|商用))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:著作权|版权所有|版权归|享有.{0,10}(?:著作权|版权)|词曲版权|独家版权|版权声明|版权方|侵权必究|保留所有权利|正版歌词)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:QQ音乐|网易云音乐|酷狗音乐|酷我音乐|腾讯音乐|汽水音乐|咪咕音乐|虾米音乐|苹果音乐|Apple\s*Music|Spotify|TME)"
        r".{0,20}(?:享有|提供|版权|著作权|歌词|出品|发行|制作|独家|授权)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:all\s+rights\s+reserved|copyright\s*[©(]|©\s*\d{4}|℗\s*\d{4}|歌词由.{1,20}提供|文曲大模型|文曲)",
        re.IGNORECASE,
    ),
    re.compile(r"^[\s【\[\(（]+.*(?:版权|著作权|翻唱|翻录|未经许可|授权|免责|声明|未经著作权人).*[\]】\)）\s]+$"),
)

# 常见演职员/制作信息关键词（用于非头部/尾部识别，头部连续区块则由更宽泛的 KV 规则兜底）
_STAFF_KEY_PATTERN = re.compile(
    r"(?:"
    r"和声|合声|伴唱|配唱|人声|主唱|演唱|歌手|原唱|翻唱|念白|旁白|戏曲|花脸|"
    r"录音|混音|母带|修音|编辑|制作|监制|统筹|出品|发行|企划|宣传|营销|推广|策划|顾问|项目|总监|执行|协力|助理|经纪|厂牌|"
    r"弦乐|管弦|乐团|乐队|乐器|吉他|贝斯|贝司|鼓|钢琴|键盘|合成器|提琴|二胡|板胡|古筝|琵琶|笛|箫|唢呐|打击乐|管乐|铜管|木管|编程|采样|"
    r"封面|视觉|设计|文案|海报|摄影|鸣谢|支持|录制|工作室|棚|"
    r"翻译|译词|校对|时间轴|歌词贡献|滚动歌词|"
    r"OP|SP|ISRC|Vocal|Backing|Chorus|Guitar|Bass|Drum|Piano|Keyboard|Synth|String|Violin|Cello|"
    r"Mix|Master|Record|Engineer|Studio|Produc|Execut|Direct|Publish|Label|Program|Credit"
    r")",
    re.IGNORECASE,
)

# 纯符号/占位行
_EMPTY_OR_DECOR_PATTERN = re.compile(r"^[\s/\\\-_=~·•*.:：]+$")

# 匹配 LRC 行前导时间戳与行内增强时间戳
_LRC_TS_PREFIX_PATTERN = re.compile(r"^((?:\[\d{1,3}:\d{2}(?:\.\d{1,3})?\])+)(.*)$")
_ENHANCED_TS_PATTERN = re.compile(r"<\d{1,3}:\d{2}(?:\.\d{1,3})?>")
_ID_TAG_PATTERN = re.compile(r"^\[[a-zA-Z]{2,10}:[^\]]*\]$")


def strip_lrc_timestamps(raw_line: str) -> str:
    """提取单行歌词的纯文本内容（去除行首 [] 与行内 <> 时间戳）."""
    text = raw_line.strip()
    if m := _LRC_TS_PREFIX_PATTERN.match(text):
        text = m.group(2)
    text = _ENHANCED_TS_PATTERN.sub("", text)
    return text.strip()


def _matches_copyright(text: str, custom_patterns: Sequence[re.Pattern[str]] = ()) -> bool:
    for pat in _COPYRIGHT_PATTERNS:
        if pat.search(text):
            return True
    return any(pat.search(text) for pat in custom_patterns)


def _normalize_key(key: str) -> str:
    return re.sub(r"\s+", "", key).strip()


def _is_core_credit_kv(key: str) -> bool:
    norm = _normalize_key(key)
    if _CORE_KEY_PATTERNS.fullmatch(norm):
        return True
    # 英文允许中间有空格
    return bool(_CORE_KEY_PATTERNS.fullmatch(key.strip()))


def _is_staff_credit_kv(key: str, *, in_header_or_tail: bool) -> bool:
    if _STAFF_KEY_PATTERN.search(key):
        return True
    if not in_header_or_tail:
        return False
    # 头部/尾部连续制作人员区域：更宽泛匹配简短键值格式（如 "板胡：侯伟"、"马头琴：xxx"）
    norm = _normalize_key(key)
    if not norm or len(norm) > 16:
        return False
    # 排除明显的歌词对白句（例如 "她说：我愿意" 或以人称/疑问词开头且带谓语的长句）
    if re.match(r"^(?:我|你|他|她|它|我们|你们|他们|有人|谁|别|不要|曾经|突然|然后|其实|所以|因为|如果|可是|但是)", norm):
        return False
    return True


def _compile_custom_patterns(patterns: Sequence[str] | None) -> list[re.Pattern[str]]:
    compiled: list[re.Pattern[str]] = []
    if not patterns:
        return compiled
    for raw in patterns:
        raw = raw.strip()
        if not raw:
            continue
        try:
            compiled.append(re.compile(raw, re.IGNORECASE))
        except re.error:
            continue
    return compiled


def classify_lyric_texts(
    texts: Sequence[str],
    custom_patterns: Sequence[str] | None = None,
) -> list[LineCategory]:
    """对按顺序排列的歌词行纯文本进行 0/1/2 三级分类.

    Returns:
        与 texts 等长的 LineCategory 列表：
        - LineCategory.LYRIC (0): 正文歌词
        - LineCategory.CORE_CREDIT (1): 歌名-作者、作词、作曲、编曲
        - LineCategory.EXTRA_CREDIT (2): 其余演职员信息与版权/平台声明
    """
    n = len(texts)
    if n == 0:
        return []

    custom_re = _compile_custom_patterns(custom_patterns)
    categories: list[LineCategory] = [LineCategory.LYRIC] * n

    # 1. 从头部正向扫描连续演职员/版权区块
    in_header = True
    header_non_empty_seen = 0
    for i, raw in enumerate(texts):
        text = raw.strip()
        if not text or _EMPTY_OR_DECOR_PATTERN.fullmatch(text):
            continue

        if _matches_copyright(text, custom_re):
            categories[i] = LineCategory.EXTRA_CREDIT
            header_non_empty_seen += 1
            continue

        if in_header:
            header_non_empty_seen += 1
            kv = _KV_LINE_PATTERN.match(text)
            if kv:
                key = kv.group("key").strip()
                if _is_core_credit_kv(key):
                    categories[i] = LineCategory.CORE_CREDIT
                    continue
                if _is_staff_credit_kv(key, in_header_or_tail=True):
                    categories[i] = LineCategory.EXTRA_CREDIT
                    continue

            # 开头前 3 条非空行中的 "歌名 - 作者" 归为核心信息 (Level 1)
            if header_non_empty_seen <= 3 and _TITLE_ARTIST_PATTERN.match(text):
                categories[i] = LineCategory.CORE_CREDIT
                continue

            # 遇到第一句正文歌词，退出头部连续演职员扫描
            in_header = False

    # 2. 从尾部反向扫描连续版权/演职员区块（部分平台把制作人/版权声明放在歌尾）
    tail_checked = 0
    for i in range(n - 1, -1, -1):
        if categories[i] != LineCategory.LYRIC:
            continue
        text = texts[i].strip()
        if not text or _EMPTY_OR_DECOR_PATTERN.fullmatch(text):
            continue
        tail_checked += 1
        if tail_checked > 15:
            break

        if _matches_copyright(text, custom_re):
            categories[i] = LineCategory.EXTRA_CREDIT
            continue

        kv = _KV_LINE_PATTERN.match(text)
        if kv:
            key = kv.group("key").strip()
            if _is_core_credit_kv(key):
                categories[i] = LineCategory.CORE_CREDIT
                continue
            if _is_staff_credit_kv(key, in_header_or_tail=True):
                categories[i] = LineCategory.EXTRA_CREDIT
                continue

        # 遇到倒数第一句正文歌词即停止尾部扫描
        break

    # 3. 兜底扫描正文区域中散落的版权横幅声明（如孤立的 【未经著作权人许可...】）
    for i, raw in enumerate(texts):
        if categories[i] == LineCategory.LYRIC and _matches_copyright(raw.strip(), custom_re):
            categories[i] = LineCategory.EXTRA_CREDIT

    return categories


def should_keep_category(category: LineCategory, mode: CreditCleanMode) -> bool:
    if mode == CreditCleanMode.NONE:
        return True
    if mode == CreditCleanMode.KEEP_CORE:
        return category in (LineCategory.LYRIC, LineCategory.CORE_CREDIT)
    return category == LineCategory.LYRIC


def clean_lrc_text(
    lrc_text: str,
    mode: CreditCleanMode | str = CreditCleanMode.KEEP_CORE,
    custom_patterns: Sequence[str] | None = None,
) -> str:
    """对原始 LRC 文本按模式执行头尾版权/演职员清理."""
    clean_mode = CreditCleanMode.from_str(mode)
    if clean_mode == CreditCleanMode.NONE or not lrc_text.strip():
        return lrc_text

    raw_lines = lrc_text.splitlines()
    lyric_line_indices: list[int] = []
    lyric_plain_texts: list[str] = []

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if not stripped or _ID_TAG_PATTERN.match(stripped):
            continue
        lyric_line_indices.append(idx)
        lyric_plain_texts.append(strip_lrc_timestamps(stripped))

    categories = classify_lyric_texts(lyric_plain_texts, custom_patterns=custom_patterns)
    drop_indices = {
        line_idx
        for line_idx, cat in zip(lyric_line_indices, categories, strict=True)
        if not should_keep_category(cat, clean_mode)
    }

    kept_lines = [line for idx, line in enumerate(raw_lines) if idx not in drop_indices]
    return "\n".join(kept_lines)


def clean_lyrics_object(
    lyrics: Lyrics,
    mode: CreditCleanMode | str = CreditCleanMode.KEEP_CORE,
    custom_patterns: Sequence[str] | None = None,
) -> Lyrics:
    """对 Lyrics 对象执行头尾版权与演职员清理（orig/ts/roma 同步清理，不修改原对象）."""
    clean_mode = CreditCleanMode.from_str(mode)
    result = copy.deepcopy(lyrics)
    primary_key = "orig" if result.get("orig") else ("roma" if result.get("roma") else None)
    if clean_mode == CreditCleanMode.NONE or primary_key is None:
        return result

    primary_lines = result[primary_key]
    primary_texts = ["".join(w.text for w in line.words).strip() for line in primary_lines]
    categories = classify_lyric_texts(primary_texts, custom_patterns=custom_patterns)

    kept_indices = [i for i, cat in enumerate(categories) if should_keep_category(cat, clean_mode)]
    dropped_indices = {i for i, cat in enumerate(categories) if not should_keep_category(cat, clean_mode)}

    if not dropped_indices:
        return result

    # 同步找出其他语言轨道（ts / roma / orig_lrc）中被移除主轨行对应的索引
    for lang in list(result.keys()):
        if lang == primary_key:
            continue
        other_lines = result[lang]
        if not other_lines:
            continue
        mapping = find_closest_match(
            data1=primary_lines,
            data2=other_lines,
            data3=result.get("orig_lrc") if primary_key == "orig" and lang != "orig_lrc" else None,
            source=result.source,
        )
        dropped_other = {mapping[pri_i] for pri_i in dropped_indices if pri_i in mapping}

        # 同时直接清理其他轨道自身残留的版权行
        other_texts = ["".join(w.text for w in line.words).strip() for line in other_lines]
        other_cats = classify_lyric_texts(other_texts, custom_patterns=custom_patterns)
        for j, cat in enumerate(other_cats):
            if not should_keep_category(cat, clean_mode):
                dropped_other.add(j)

        result[lang] = LyricsData([line for j, line in enumerate(other_lines) if j not in dropped_other])

    result[primary_key] = LyricsData([primary_lines[i] for i in kept_indices])
    return result


def get_body_lyric_lines(
    lines: Sequence[LyricsLine],
    custom_patterns: Sequence[str] | None = None,
) -> list[LyricsLine]:
    """仅提取正文歌词行（Level 0），用于语言检测与歌词版本校验."""
    texts = ["".join(w.text for w in line.words).strip() for line in lines]
    categories = classify_lyric_texts(texts, custom_patterns=custom_patterns)
    body = [line for line, cat in zip(lines, categories, strict=True) if cat == LineCategory.LYRIC and "".join(w.text for w in line.words).strip()]
    return body if body else list(lines)


def make_plain_line(start: int | None, end: int | None, text: str) -> LyricsLine:
    return LyricsLine(start, end, [LyricsWord(start, end, text)])
