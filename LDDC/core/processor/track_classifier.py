"""轨道分类与注音识别模块.

核心职责：
1. 准确区分「注音/罗马音（藏/蒙/日/韩/汉语拼音等）」与「英文原文」，避免把罗马音误判为英文。
2. 针对任意组合的 LRC 轨道（仅原文 / 原文+翻译 / 原文+翻译+注音 / 仅注音 / 注音+翻译），
   结合脚本特征与上下文准确标注每条轨道的角色（orig / ts / roma）。
"""

from __future__ import annotations

import re
from enum import Enum
from typing import TYPE_CHECKING

from LDDC.common.models import LyricsData, LyricsLine, MultiLyricsData

if TYPE_CHECKING:
    from collections.abc import Sequence


class TrackScript(Enum):
    CHINESE = "chinese"  # 纯汉字（不含假名）
    ENGLISH = "english"  # 英文原文
    ROMANIZATION = "romanization"  # 罗马音/拉丁注音
    NON_LATIN_OTHER = "non_latin_other"  # 藏/蒙/日(含假名)/韩/西里尔/阿拉伯等非拉丁非中文原文
    EMPTY = "empty"


_HAN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
_TIBETAN_RE = re.compile(r"[\u0f00-\u0fff]")
_MONGOLIAN_TRAD_RE = re.compile(r"[\u1800-\u18af]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_OTHER_NON_LATIN_RE = re.compile(r"[\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f\u0370-\u03ff\u0590-\u05ff]")
_LATIN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž']+")

# 排除与罗马音高度重合的极短词（如 no/to/so/me/do/go/in/on/a/i），仅保留高置信度英语高频词
_STRONG_ENGLISH_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "you", "that", "for", "with", "this", "have", "from", "they", "will", "would",
        "there", "their", "what", "about", "which", "when", "make", "like", "time", "just", "know",
        "take", "into", "year", "your", "good", "some", "could", "them", "other", "than", "then",
        "now", "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two",
        "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these",
        "give", "day", "most", "are", "was", "were", "been", "being", "has", "had", "does", "did",
        "not", "but", "all", "can", "her", "his", "she", "out", "who", "get", "see", "him", "more",
        "down", "should", "through", "where", "never", "ever", "love", "heart", "night", "light",
        "world", "dream", "dreams", "feel", "feeling", "away", "still", "here", "always", "forever",
        "tonight", "today", "tomorrow", "again", "before", "without", "within", "around", "under",
        "between", "every", "everything", "nothing", "something", "someone", "anyone", "nobody",
        "baby", "yeah", "oh", "my", "we", "us", "it's", "i'm", "you're", "don't", "can't", "won't",
        "didn't", "doesn't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "i'll",
        "you'll", "we'll", "i've", "you've", "we've", "that's", "there's", "let's", "ain't",
        "gonna", "wanna", "gotta", "cause", "eyes", "hand", "hands", "mind", "soul", "life", "live",
        "die", "cry", "smile", "tears", "rain", "wind", "fire", "sky", "stars", "sun", "moon",
        "home", "road", "stay", "leave", "hold", "fall", "fly", "run", "walk", "wait", "call",
        "hear", "say", "said", "tell", "told", "keep", "left", "right", "wrong", "true", "lost",
        "found", "alone", "together", "broken", "shine", "dark", "cold", "warm", "sweet", "deep",
        "high", "low", "fast", "slow", "hard", "soft", "long", "far", "near", "close", "open",
        "free", "real", "pain", "hope", "fear", "wish", "need", "miss", "kiss", "touch", "dance",
        "sing", "song", "music", "voice", "sound", "word", "words", "story", "memory", "memories",
        "wonderful", "beautiful", "hello", "goodbye", "please", "sorry", "thank", "thanks", "maybe",
        "really", "very", "much", "many", "more", "less", "little", "big", "old", "young", "last",
        "next", "same", "better", "best", "worse", "worst", "enough", "almost", "already", "yet",
    },
)

# 罗马音/转写强信号正则
_PINYIN_TONE_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
_TIBETAN_MONGOL_DIACRITIC_RE = re.compile(r"[öüäñṅśṣṭḍāīū]|(?:\b(?:khy|nga|ng|gyu|rgy|bsg|bzh|rdz|lh|ts'|kh'|ch'|ph'|th')[a-zöüä']*)", re.IGNORECASE)
_CJK_ROMA_TOKEN_RE = re.compile(
    r"^(?:"
    # 日语罗马音高频音节/虚词
    r"wa|ga|wo|no|ni|de|he|mo|yo|ne|ka|na|da|ta|te|to|ra|ri|ru|re|ro|sa|shi|su|se|so|"
    r"chi|tsu|ko|ki|ku|ke|ma|mi|mu|me|ya|yu|ha|hi|fu|ho|ba|bi|bu|be|bo|pa|pi|pu|pe|po|"
    r"za|ji|zu|ze|zo|ja|ju|jo|sha|shu|sho|cha|chu|cho|kya|kyu|kyo|nya|nyu|nyo|rya|ryu|ryo|"
    r"kimi|boku|watashi|anata|kokoro|yume|sora|hikari|namida|ai|koi|ima|itsumo|zutto|dake|kara|made|demo|kedo|desu|masu|"
    # 韩语 Revised Romanization 高频音节/词
    r"eo|eu|ae|oe|ui|yeo|gyeo|hyeo|jyeo|neo|neol|na|nal|geu|geudae|uri|sarang|saranghae|mian|gomawo|bogo|jigeum|eodi|wae|mwo|hago|isseo|eopseo|gajima|hajima|"
    # 藏语/蒙语高频拉丁转写音节
    r"khyö|khyo|rang|nga'i|ngai|nang|mi|la|gyur|wa|cho|tashi|delek|sain|bain|bainuu|minii|chinii|mongol|tenger|gazar|khair|setgel|amidral|duu|"
    # 汉语拼音常见单音节（非典型英文词）
    r"wo|ni|ta|men|de|le|zai|shi|bu|you|zhe|na|ge|yi|ren|xin|tian|di|feng|yu|hua|yue|shan|shui|meng|xiang|ai|qing|sheng|ming|guo|lai|qu|kan|ting|shuo|zou|dao|xiang|neng|hui|yao|gei|wei|cong|zhi|cai|suan|man|di|qi|zhui|chuan|chong|qing|xing|jing|ling|ming|ning|ping|ting|ying|zhong|dong|tong|nong|long|gong|kong|hong|xiong|qiong|jiong|zhuang|chuang|shuang"
    r")$",
    re.IGNORECASE,
)
_NON_ENGLISH_CLUSTER_RE = re.compile(
    r"(?:^ng[aeiouöü']|^khy|^gyu|^ts[aeiouöü]|^dz[aeiouöü]|^zh[aeiou]|^qi|^xi|^xu|"
    r"eo|eu|aa|uu|ii|öö|üü|kh[aeiouöü]|gh[aeiouöü]|ng'|a'i|o'i|u'i|e'i)",
    re.IGNORECASE,
)
# 蒙古语拉丁注音高频构词特征（长元音格尾/动词词尾与典型音节结构）
_MONGOL_LATIN_CUE_RE = re.compile(
    r"(?:[aeiouöü]nd$|(?:aa|ee|oo|uu|öö|üü)[dnlgrmst]?$|(?:aad|eed|ood|uud|aand|eend|oond|uund|uul|üül|tai|tei|toi|gui|güi|san|sen|son|sun|shig|eih|aih|oih|uih)$|"
    r"^(?:zereg|gegee|anir|sumei|sümei|tenger|nutag|setgel|salhi|salkhi|boroo|tsetseg|naran|saran|khair|hair|zurh|zürkh|eej|aav|saikhan|saihan|baina|minii|chinii|manai|tanai|mongol|gazar|shono|shönö|odor|ödör|ogloo|öglöö|oroi|amidral|moroodol|möröödöl))",
    re.IGNORECASE,
)
_ENGLISH_MORPH_RE = re.compile(r"(?:ing|tion|sion|ment|ness|ful|less|able|ible|ght|ould|n't|'re|'ve|'ll|'d)$", re.IGNORECASE)


def is_romanization_text(text: str) -> tuple[bool, float, str]:
    """判断一段拉丁字母文本更可能是「注音/罗马音」还是「英文原文」.

    Returns:
        (is_roma, roma_score, reason)
        roma_score 范围为 0.0 ~ 1.0，>= 0.50 判定为注音/罗马音。
    """
    words = _WORD_RE.findall(text)
    if not words:
        return False, 0.0, "无拉丁词"

    n = len(words)
    low_words = [w.lower() for w in words]

    # 1. 英文强词汇命中率
    en_hits = sum(1 for w in low_words if w in _STRONG_ENGLISH_WORDS)
    en_morph_hits = sum(1 for w in low_words if len(w) >= 4 and _ENGLISH_MORPH_RE.search(w))
    en_ratio = en_hits / n
    en_morph_ratio = en_morph_hits / n

    # 2. 罗马音特征命中率
    pinyin_tone_chars = len(_PINYIN_TONE_RE.findall(text))
    tm_diacritic_hits = len(_TIBETAN_MONGOL_DIACRITIC_RE.findall(text))
    roma_token_hits = sum(1 for w in low_words if _CJK_ROMA_TOKEN_RE.fullmatch(w))
    non_en_cluster_hits = sum(1 for w in low_words if _NON_ENGLISH_CLUSTER_RE.search(w))
    mongol_cue_hits = sum(1 for w in low_words if _MONGOL_LATIN_CUE_RE.search(w))
    hyphen_syllables = len(re.findall(r"[A-Za-z]{1,4}-[A-Za-z]{1,4}", text))

    roma_token_ratio = roma_token_hits / n
    cluster_ratio = non_en_cluster_hits / n
    mongol_ratio = mongol_cue_hits / n
    avg_word_len = sum(len(w) for w in low_words) / n

    # 明确强信号：带声调拼音或密集藏/蒙附加符号
    if pinyin_tone_chars >= max(2, int(n * 0.15)):
        return True, 0.96, "检测到声调拼音记号"
    if tm_diacritic_hits >= max(2, int(n * 0.12)) and en_ratio < 0.25:
        return True, 0.92, "检测到藏/蒙转写特征符号"
    # 蒙语拉丁转写特征密集且无英文高频词
    if mongol_cue_hits >= 2 and mongol_ratio >= 0.35 and en_ratio < 0.15 and en_morph_ratio < 0.15:
        return True, round(min(0.95, 0.65 + mongol_ratio * 0.35), 4), "检测到蒙语拉丁注音特征"

    # 综合打分（正向偏向罗马音，负向偏向英文）
    score = 0.40
    score += roma_token_ratio * 0.65
    score += cluster_ratio * 0.55
    if en_ratio < 0.15 and mongol_cue_hits > 0:
        score += mongol_ratio * 0.50
    if tm_diacritic_hits > 0:
        score += min(0.28, tm_diacritic_hits * 0.12)
    if hyphen_syllables >= max(2, int(n * 0.15)):
        score += 0.20
    # 罗马音常以短音节切分（平均词长偏短 <= 3.6）且几乎不含英文词缀
    if avg_word_len <= 3.5 and en_ratio < 0.15:
        score += 0.15

    # 强英文证据扣分
    score -= en_ratio * 1.15
    score -= en_morph_ratio * 0.45

    score = max(0.0, min(1.0, score))

    # 高英文词覆盖率直接否决罗马音
    if en_ratio >= 0.30 and tm_diacritic_hits == 0 and pinyin_tone_chars == 0:
        return False, min(score, 0.25), "高英文核心词覆盖率"

    if score >= 0.50:
        return True, round(score, 4), "符合罗马音/注音音节特征"
    return False, round(score, 4), "符合英文歌词特征"


def classify_track_script(lines: Sequence[LyricsLine]) -> TrackScript:
    """判断单条歌词轨道的文字脚本与角色倾向."""
    text = "\n".join("".join(w.text for w in line.words) for line in lines).strip()
    if not text:
        return TrackScript.EMPTY

    han = len(_HAN_RE.findall(text))
    kana = len(_KANA_RE.findall(text))
    hangul = len(_HANGUL_RE.findall(text))
    tibetan = len(_TIBETAN_RE.findall(text))
    mongol_trad = len(_MONGOLIAN_TRAD_RE.findall(text))
    cyrillic = len(_CYRILLIC_RE.findall(text))
    other_nl = len(_OTHER_NON_LATIN_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))

    non_latin_foreign = kana + hangul + tibetan + mongol_trad + cyrillic + other_nl
    total = han + non_latin_foreign + latin
    if total == 0:
        return TrackScript.EMPTY

    # 日文（含假名）、韩文、藏文、回鹘式蒙文、西里尔蒙文/俄文、阿/泰/梵等 -> 非拉丁外语原文
    if kana >= 2 or (kana > 0 and kana / total >= 0.03):
        return TrackScript.NON_LATIN_OTHER
    if non_latin_foreign >= 3 or (non_latin_foreign > 0 and non_latin_foreign / total >= 0.08):
        return TrackScript.NON_LATIN_OTHER

    # 纯汉字占主导 -> 中文
    if han >= 2 and han / total >= 0.30:
        return TrackScript.CHINESE

    # 拉丁字母占主导 -> 区分注音（罗马音） vs 英文原文
    if latin > 0:
        is_roma, _, _ = is_romanization_text(text)
        return TrackScript.ROMANIZATION if is_roma else TrackScript.ENGLISH

    return TrackScript.EMPTY


def classify_lrc_tracks(lrc_lists: Sequence[LyricsData]) -> MultiLyricsData:
    """将从 LRC 解析出的 1~N 条同时间戳轨道智能归类为 orig / ts / roma.

    支持所有 5 种轨道组合：
    - 仅原文 ({orig})
    - 原文 + 翻译 ({orig, ts})
    - 原文 + 翻译 + 注音 ({orig, ts, roma})（无论顺序是 orig/ts/roma 还是 roma/orig/ts）
    - 仅注音 ({roma})
    - 注音 + 翻译 ({roma, ts})
    """
    non_empty = [lst for lst in lrc_lists if lst]
    if not non_empty:
        return MultiLyricsData({})

    scripts = [classify_track_script(lst) for lst in non_empty]

    # ---------- 单轨情况 ----------
    if len(non_empty) == 1:
        sc = scripts[0]
        if sc == TrackScript.ROMANIZATION:
            return MultiLyricsData({"roma": non_empty[0]})
        return MultiLyricsData({"orig": non_empty[0]})

    # ---------- 双轨情况 ----------
    if len(non_empty) == 2:
        s0, s1 = scripts[0], scripts[1]
        t0, t1 = non_empty[0], non_empty[1]

        # 1. 一条非拉丁外语原文 + 一条中文 -> orig + ts
        if s0 == TrackScript.NON_LATIN_OTHER and s1 == TrackScript.CHINESE:
            return MultiLyricsData({"orig": t0, "ts": t1})
        if s1 == TrackScript.NON_LATIN_OTHER and s0 == TrackScript.CHINESE:
            return MultiLyricsData({"orig": t1, "ts": t0})

        # 2. 一条非拉丁外语原文 + 一条罗马音 -> orig + roma
        if s0 == TrackScript.NON_LATIN_OTHER and s1 == TrackScript.ROMANIZATION:
            return MultiLyricsData({"orig": t0, "roma": t1})
        if s1 == TrackScript.NON_LATIN_OTHER and s0 == TrackScript.ROMANIZATION:
            return MultiLyricsData({"orig": t1, "roma": t0})

        # 3. 一条非拉丁外语原文 + 一条英文 -> orig + ts (英文翻译)
        if s0 == TrackScript.NON_LATIN_OTHER and s1 == TrackScript.ENGLISH:
            return MultiLyricsData({"orig": t0, "ts": t1})
        if s1 == TrackScript.NON_LATIN_OTHER and s0 == TrackScript.ENGLISH:
            return MultiLyricsData({"orig": t1, "ts": t0})

        # 4. 一条罗马音 + 一条中文 -> roma + ts (注音 + 中文翻译，无原文!)
        if s0 == TrackScript.ROMANIZATION and s1 == TrackScript.CHINESE:
            return MultiLyricsData({"roma": t0, "ts": t1})
        if s1 == TrackScript.ROMANIZATION and s0 == TrackScript.CHINESE:
            return MultiLyricsData({"roma": t1, "ts": t0})

        # 5. 一条英文原文 + 一条中文 -> orig + ts
        if s0 == TrackScript.ENGLISH and s1 == TrackScript.CHINESE:
            return MultiLyricsData({"orig": t0, "ts": t1})
        if s1 == TrackScript.ENGLISH and s0 == TrackScript.CHINESE:
            return MultiLyricsData({"orig": t1, "ts": t0})

        # 6. 同为中文或同为拉丁：默认首条为 orig，次条为 ts
        return MultiLyricsData({"orig": t0, "ts": t1})

    # ---------- 三轨及以上情况 ----------
    assigned: dict[str, LyricsData] = {}
    used: set[int] = set()

    # 优先锁定非拉丁外语原文
    for idx, sc in enumerate(scripts):
        if sc == TrackScript.NON_LATIN_OTHER and "orig" not in assigned:
            assigned["orig"] = non_empty[idx]
            used.add(idx)
            break

    # 锁定罗马音轨道
    for idx, sc in enumerate(scripts):
        if idx in used:
            continue
        if sc == TrackScript.ROMANIZATION and "roma" not in assigned:
            assigned["roma"] = non_empty[idx]
            used.add(idx)
            break

    # 锁定中文翻译轨道（若已有非中文 orig，则中文为 ts；若无 orig，中文视上下文决定）
    for idx, sc in enumerate(scripts):
        if idx in used:
            continue
        if sc == TrackScript.CHINESE:
            if "orig" in assigned and "ts" not in assigned:
                assigned["ts"] = non_empty[idx]
                used.add(idx)
                break
            if "orig" not in assigned:
                # 若其余轨道有非中文/罗马音，中文大概率为翻译或原文
                other_scripts = [scripts[j] for j in range(len(scripts)) if j != idx and j not in used]
                if TrackScript.ENGLISH in other_scripts:
                    assigned["ts"] = non_empty[idx]
                else:
                    assigned["orig"] = non_empty[idx]
                used.add(idx)
                break

    # 若尚未分配 orig，优先取英文轨道
    if "orig" not in assigned:
        for idx, sc in enumerate(scripts):
            if idx not in used and sc == TrackScript.ENGLISH:
                assigned["orig"] = non_empty[idx]
                used.add(idx)
                break

    # 兜底分配剩余轨道
    for idx, lst in enumerate(non_empty):
        if idx in used:
            continue
        if "orig" not in assigned:
            assigned["orig"] = lst
        elif "ts" not in assigned:
            assigned["ts"] = lst
        elif "roma" not in assigned:
            assigned["roma"] = lst

    return MultiLyricsData(assigned)
