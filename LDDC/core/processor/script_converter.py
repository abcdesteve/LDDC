"""离线文字脚本与注音转换模块（蒙古语西里尔 ↔ 回鹘式传统蒙文、藏文转威利/拉丁注音）.

说明：
- 藏文 -> 威利转写（EWTS）属于严格可逆的离线规则；藏文 -> 拉丁注音基于拉萨音拼读规则生成。
- 蒙古语西里尔 <-> 回鹘式传统蒙文（Hudum, Unicode U+1800–U+18AF）采用「正字法元音和谐规则 + 常用歌词词表」
  的纯离线转换方案，适合常规歌词与批量离线处理；因历史古拼写存在一音多写，极端生僻词可能存在拼写差异。
"""

from __future__ import annotations

import re
from enum import Enum


class ScriptConvertMode(Enum):
    NONE = "none"
    MONGOL_CYR_TO_TRAD = "mongol_cyr_to_trad"  # 西里尔蒙文 -> 回鹘式传统蒙文
    MONGOL_TRAD_TO_CYR = "mongol_trad_to_cyr"  # 回鹘式传统蒙文 -> 西里尔蒙文
    MONGOL_TO_LATIN = "mongol_to_latin"  # 蒙文（西里尔/回鹘式） -> 拉丁注音
    MONGOL_LATIN_TO_CYR = "mongol_latin_to_cyr"  # 蒙语拉丁注音 -> 西里尔蒙文（近似规则）
    MONGOL_LATIN_TO_TRAD = "mongol_latin_to_trad"  # 蒙语拉丁注音 -> 回鹘式传统蒙文（近似规则）
    TIBETAN_TO_PHONETIC = "tibetan_to_phonetic"  # 藏文 -> 近似拉丁注音
    TIBETAN_TO_WYLIE = "tibetan_to_wylie"  # 藏文 -> 威利转写

    @classmethod
    def from_str(cls, value: str | ScriptConvertMode) -> ScriptConvertMode:
        if isinstance(value, cls):
            return value
        for item in cls:
            if item.value == value:
                return item
        return cls.NONE


# ============================================================================
# 1. 蒙古语：西里尔蒙文 <-> 回鹘式传统蒙文（Hudum Unicode） & 拉丁注音
# ============================================================================

# 高频歌词词表（西里尔 -> 回鹘式传统蒙文标准正字法）
_MONGOL_CYR_TO_TRAD_DICT: dict[str, str] = {
    "би": "ᠪᠢ",
    "чи": "ᠴᠢ",
    "та": "ᠲᠠ",
    "тэр": "ᠲᠡᠷᠡ",
    "энэ": "ᠡᠨᠡ",
    "бид": "ᠪᠢᠳᠡ",
    "миний": "ᠮᠢᠨᠦ",
    "чиний": "ᠴᠢᠨᠦ",
    "манай": "ᠮᠠᠨ ᠤ",
    "танай": "ᠲᠠᠨ ᠤ",
    "монгол": "ᠮᠣᠩᠭᠣᠯ",
    "хүн": "ᠬᠦᠮᠦᠨ",
    "хайр": "ᠬᠠᠶᠢᠷ᠎ᠠ",
    "хайртай": "ᠬᠠᠶᠢᠷᠠᠲᠠᠢ",
    "зүрх": "ᠵᠢᠷᠦᠬᠡ",
    "сэтгэл": "ᠰᠡᠳᠬᠢᠯ",
    "тэнгэр": "ᠲᠩᠷᠢ",
    "газар": "ᠭᠠᠵᠠᠷ",
    "нар": "ᠨᠠᠷᠠ",
    "сар": "ᠰᠠᠷ᠎ᠠ",
    "од": "ᠣᠳᠣ",
    "салхи": "ᠰᠠᠯᠬᠢ",
    "уул": "ᠠᠭᠤᠯᠠ",
    "ус": "ᠤᠰᠤ",
    "гол": "ᠭᠣᠣᠯ",
    "тал": "ᠲᠠᠯ᠎ᠠ",
    "морь": "ᠮᠣᠷᠢ",
    "гэр": "ᠭᠡᠷ",
    "ээж": "ᠡᠵᠢ",
    "аав": "ᠠᠪᠤ",
    "дуу": "ᠳᠠᠭᠤ",
    "дуулах": "ᠳᠠᠭᠤᠯᠠᠬᠤ",
    "амьдрал": "ᠠᠮᠢᠳᠤᠷᠠᠯ",
    "мөрөөдөл": "ᠮᠥᠷᠥᠭᠡᠳᠦᠯ",
    "сайн": "ᠰᠠᠶᠢᠨ",
    "байна": "ᠪᠠᠶᠢᠨ᠎ᠠ",
    "сайхан": "ᠰᠠᠶᠢᠬᠠᠨ",
    "үгүй": "ᠦᠭᠡᠢ",
    "тийм": "ᠲᠡᠶᠢᠮᠦ",
    "шөнө": "ᠰᠥᠨᠢ",
    "өдөр": "ᠡᠳᠦᠷ",
    "өглөө": "ᠥᠭᠯᠥᠭᠡ",
    "орой": "ᠣᠷᠣᠢ",
    "цаг": "ᠴᠠᠭ",
    "жил": "ᠵᠢᠯ",
    "зам": "ᠵᠠᠮ",
    "нутаг": "ᠨᠤᠲᠤᠭ",
    "эх": "ᠡᠬᠡ",
    "орон": "ᠣᠷᠣᠨ",
    "найз": "ᠨᠠᠶᠢᠵᠠ",
    "нүд": "ᠨᠢᠳᠦ",
    "гар": "ᠭᠠᠷ",
    "бороо": "ᠪᠣᠷᠣᠭ᠎ᠠ",
    "цас": "ᠴᠠᠰᠤ",
    "цэцэг": "ᠴᠡᠴᠡᠭ",
    "намар": "ᠨᠠᠮᠤᠷ",
    "хавар": "ᠬᠠᠪᠤᠷ",
    "зун": "ᠵᠤᠨ",
    "өвөл": "ᠡᠪᠦᠯ",
}

_MONGOL_TRAD_TO_CYR_DICT: dict[str, str] = {v: k for k, v in _MONGOL_CYR_TO_TRAD_DICT.items()}

_MASCULINE_VOWELS = set("аоуяёю")
_FEMININE_VOWELS = set("эөүе")

_CYR_WORD_RE = re.compile(r"[А-Яа-яЁёӨөҮү]+")
_TRAD_WORD_RE = re.compile(r"[\u1820-\u1877\u180B-\u180E\u202F]+")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÖöÜü']+")

# 蒙语拉丁注音 -> 西里尔常用歌词词表（补充 ASCII 无重音拼写，如 kh/h, u/ü, o/ö）
_MONGOL_LATIN_TO_CYR_DICT: dict[str, str] = {
    "bi": "би", "chi": "чи", "ta": "та", "ter": "тэр", "ene": "энэ", "bid": "бид",
    "minii": "миний", "chinii": "чиний", "manai": "манай", "tanai": "танай",
    "mongol": "монгол", "khun": "хүн", "khün": "хүн", "hun": "хүн", "hün": "хүн",
    "khair": "хайр", "hair": "хайр", "khairtai": "хайртай", "hairtai": "хайртай",
    "zurkh": "зүрх", "zürkh": "зүрх", "zurh": "зүрх", "setgel": "сэтгэл",
    "tenger": "тэнгэр", "gazar": "газар", "nar": "нар", "naran": "наран", "sar": "сар", "saran": "саран",
    "od": "од", "salkhi": "салхи", "salhi": "салхи", "uul": "уул", "us": "ус", "gol": "гол", "tal": "тал",
    "mori": "морь", "ger": "гэр", "eej": "ээж", "aav": "аав", "duu": "дуу", "duulakh": "дуулах",
    "amidral": "амьдрал", "moroodol": "мөрөөдөл", "möröödöl": "мөрөөдөл",
    "sain": "сайн", "baina": "байна", "saikhan": "сайхан", "saihan": "сайхан",
    "ugui": "үгүй", "ügüi": "үгүй", "tiim": "тийм", "shono": "шөнө", "shönö": "шөнө",
    "odor": "өдөр", "ödör": "өдөр", "ogloo": "өглөө", "öglöö": "өглөө", "oroi": "орой",
    "tsag": "цаг", "jil": "жил", "zam": "зам", "nutag": "нутаг", "ekh": "эх", "oron": "орон",
    "naiz": "найз", "nud": "нүд", "nüd": "нүд", "gar": "гар", "boroo": "бороо",
    "tsas": "цас", "tsetseg": "цэцэг", "namar": "намар", "khavar": "хавар", "havar": "хавар",
    "zun": "зун", "ovol": "өвөл", "övöl": "өвөл",
    "gegee": "гэгээ", "gegeen": "гэгээн", "zeregleend": "зэрэглээнд", "zereglee": "зэрэглээ",
    "anirlaad": "анирлаад", "anir": "анир", "sumeih": "сүмэйх", "sümeih": "сүмэйх",
}

_LATIN_TO_CYR_MULTI: tuple[tuple[str, str], ...] = (
    ("shch", "щ"),
    ("kh", "х"),
    ("gh", "г"),
    ("ch", "ч"),
    ("sh", "ш"),
    ("ts", "ц"),
    ("dz", "з"),
    ("ya", "я"),
    ("ye", "е"),
    ("yo", "ё"),
    ("yu", "ю"),
    ("ai", "ай"),
    ("ei", "эй"),
    ("oi", "ой"),
    ("ui", "уй"),
)

_LATIN_TO_CYR_SINGLE: dict[str, str] = {
    "a": "а", "b": "б", "c": "ц", "d": "д", "e": "э", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "ö": "ө", "p": "п", "q": "ч", "r": "р", "s": "с", "t": "т",
    "u": "у", "ü": "ү", "v": "в", "w": "в", "x": "ш", "y": "й", "z": "з",
    "'": "ь",
}

# 回鹘式单字到西里尔基础映射
_TRAD_CHAR_TO_CYR: dict[str, str] = {
    "\u1820": "а",  # ᠠ
    "\u1821": "э",  # ᠡ
    "\u1822": "и",  # ᠢ
    "\u1823": "о",  # ᠣ
    "\u1824": "у",  # ᠤ
    "\u1825": "ө",  # ᠥ
    "\u1826": "ү",  # ᠦ
    "\u1827": "э",  # ᠧ
    "\u1828": "н",  # ᠨ
    "\u1829": "нг",  # ᠩ
    "\u182A": "б",  # ᠪ
    "\u182B": "п",  # ᠫ
    "\u182C": "х",  # ᠬ
    "\u182D": "г",  # ᠭ
    "\u182E": "м",  # ᠮ
    "\u182F": "л",  # ᠯ
    "\u1830": "с",  # ᠰ
    "\u1831": "ш",  # ᠱ
    "\u1832": "т",  # ᠲ
    "\u1833": "д",  # ᠳ
    "\u1834": "ч",  # ᠴ
    "\u1835": "ж",  # ᠵ
    "\u1836": "й",  # ᠶ
    "\u1837": "р",  # ᠷ
    "\u1838": "в",  # ᠸ
    "\u1839": "ф",  # ᠹ
    "\u183A": "к",  # ᠺ
    "\u183B": "к",  # ᠻ
    "\u183C": "ц",  # ᠼ
    "\u183D": "з",  # ᠽ
    "\u183E": "х",  # ᠾ
    "\u183F": "ж",  # ᠿ
    "\u1840": "лх",  # ᡀ
    "\u1841": "ж",  # ᡁ
    "\u1842": "ч",  # ᡂ
}

_CYR_TO_LATIN_MAP: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "ye", "ё": "yo",
    "ж": "j", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "ө": "ö", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ү": "ü", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ъ": "", "ы": "y", "ь": "'", "э": "e", "ю": "yu", "я": "ya",
}


def _convert_cyrillic_word_to_traditional(word: str) -> str:
    low = word.lower()
    if low in _MONGOL_CYR_TO_TRAD_DICT:
        return _MONGOL_CYR_TO_TRAD_DICT[low]

    is_feminine = any(ch in _FEMININE_VOWELS for ch in low) and not any(ch in _MASCULINE_VOWELS for ch in low)
    # 词中长元音按传统正字法还原为 V + ᠭ(g) + V
    out: list[str] = []
    i = 0
    n = len(low)
    while i < n:
        ch = low[i]
        nxt = low[i + 1] if i + 1 < n else ""

        # 长元音双写规则（如 аа -> ᠠᠭᠠ, ээ -> ᠡᠭᠡ, уу -> ᠠᠭᠤ/ᠤᠭᠤ）
        if ch in "аэоуөү" and nxt == ch:
            v_trad = {
                "а": "\u1820", "э": "\u1821", "о": "\u1823",
                "у": "\u1824", "ө": "\u1825", "ү": "\u1826",
            }[ch]
            out.append(v_trad + "\u182D" + v_trad)
            i += 2
            continue

        # 复合元音
        if ch == "я":
            out.append("\u1836\u1820")
        elif ch == "е":
            out.append("\u1836\u1821")
        elif ch == "ё":
            out.append("\u1836\u1823")
        elif ch == "ю":
            out.append("\u1836\u1826" if is_feminine else "\u1836\u1824")
        elif ch == "н" and nxt == "г":
            out.append("\u1829")
            i += 2
            continue
        elif ch == "а":
            out.append("\u1820")
        elif ch == "э":
            out.append("\u1821")
        elif ch in ("и", "й", "ы"):
            out.append("\u1822")
        elif ch == "о":
            out.append("\u1823")
        elif ch == "у":
            out.append("\u1824")
        elif ch == "ө":
            out.append("\u1825")
        elif ch == "ү":
            out.append("\u1826")
        elif ch == "н":
            out.append("\u1828")
        elif ch == "б":
            out.append("\u182A")
        elif ch == "п":
            out.append("\u182B")
        elif ch == "х":
            out.append("\u182C")
        elif ch == "г":
            out.append("\u182D")
        elif ch == "м":
            out.append("\u182E")
        elif ch == "л":
            out.append("\u182F")
        elif ch == "с":
            out.append("\u1830")
        elif ch == "ш":
            out.append("\u1831")
        elif ch == "т":
            out.append("\u1832")
        elif ch == "д":
            out.append("\u1833")
        elif ch in ("ч", "ц"):
            out.append("\u1834" if ch == "ч" else "\u183C")
        elif ch in ("ж", "з"):
            out.append("\u1835" if ch == "ж" else "\u183D")
        elif ch == "р":
            out.append("\u1837")
        elif ch == "в":
            out.append("\u1838")
        elif ch == "ф":
            out.append("\u1839")
        elif ch == "к":
            out.append("\u183A")
        elif ch in ("ь", "ъ"):
            # 软音符号在传统蒙文常体现为词尾 i
            if ch == "ь":
                out.append("\u1822")
        else:
            out.append(ch)
        i += 1

    return "".join(out)


def _convert_traditional_word_to_cyrillic(word: str) -> str:
    clean = word.replace("\u180B", "").replace("\u180C", "").replace("\u180D", "")
    if word in _MONGOL_TRAD_TO_CYR_DICT:
        return _MONGOL_TRAD_TO_CYR_DICT[word]
    if clean in _MONGOL_TRAD_TO_CYR_DICT:
        return _MONGOL_TRAD_TO_CYR_DICT[clean]

    # 剥离格式控制符（MVS / NNBSP）
    stripped = clean.replace("\u180E", "").replace("\u202F", "")
    raw = "".join(_TRAD_CHAR_TO_CYR.get(ch, "") for ch in stripped)

    # 经典历史长元音收缩规则：V + г + V -> 长元音 VV
    raw = re.sub(r"агу", "уу", raw)
    raw = re.sub(r"эгү", "үү", raw)
    raw = re.sub(r"ага", "аа", raw)
    raw = re.sub(r"эгэ", "ээ", raw)
    raw = re.sub(r"ого", "оо", raw)
    raw = re.sub(r"өгө", "өө", raw)
    raw = re.sub(r"угу", "уу", raw)
    raw = re.sub(r"үгү", "үү", raw)
    raw = re.sub(r"айи", "ай", raw)
    raw = re.sub(r"эйи", "эй", raw)
    return raw


def cyrillic_to_traditional_mongolian(text: str) -> str:
    """将西里尔蒙文转换为传统回鹘式蒙文（保留 LRC 时间戳与其他文字）."""
    return _CYR_WORD_RE.sub(lambda m: _convert_cyrillic_word_to_traditional(m.group(0)), text)


def traditional_to_cyrillic_mongolian(text: str) -> str:
    """将传统回鹘式蒙文转换为西里尔蒙文（保留 LRC 时间戳与其他文字）."""
    return _TRAD_WORD_RE.sub(lambda m: _convert_traditional_word_to_cyrillic(m.group(0)), text)


def mongolian_to_latin(text: str) -> str:
    """将西里尔蒙文或回鹘式蒙文离线转为拉丁注音."""
    # 若含回鹘式蒙文，先转西里尔再转拉丁
    if re.search(r"[\u1820-\u1877]", text):
        text = traditional_to_cyrillic_mongolian(text)

    def _conv_word(m: re.Match[str]) -> str:
        w = m.group(0)
        is_cap = w[0].isupper()
        res = "".join(_CYR_TO_LATIN_MAP.get(ch, ch) for ch in w.lower())
        if is_cap and res:
            res = res[0].upper() + res[1:]
        return res

    return _CYR_WORD_RE.sub(_conv_word, text)


# ============================================================================
# 2. 藏文：离线威利转写（EWTS / Wylie） & 拉萨音近似拉丁注音
# ============================================================================

_TIB_CONSONANTS_WYLIE: dict[str, str] = {
    "ཀ": "k", "ཁ": "kh", "ག": "g", "ང": "ng",
    "ཅ": "c", "ཆ": "ch", "ཇ": "j", "ཉ": "ny",
    "ཏ": "t", "ཐ": "th", "ད": "d", "ན": "n",
    "པ": "p", "ཕ": "ph", "བ": "b", "མ": "m",
    "ཙ": "ts", "ཚ": "tsh", "ཛ": "dz", "ཝ": "w",
    "ཞ": "zh", "ཟ": "z", "འ": "'", "ཡ": "y",
    "ར": "r", "ལ": "l", "ཤ": "sh", "ས": "s",
    "ཧ": "h", "ཨ": "",
}

_TIB_SUBJOINED_WYLIE: dict[str, str] = {
    "\u0F90": "k", "\u0F91": "kh", "\u0F92": "g", "\u0F94": "ng",
    "\u0F95": "c", "\u0F96": "ch", "\u0F97": "j", "\u0F99": "ny",
    "\u0F9F": "t", "\u0FA0": "th", "\u0FA1": "d", "\u0FA3": "n",
    "\u0FA4": "p", "\u0FA5": "ph", "\u0FA6": "b", "\u0FA8": "m",
    "\u0FA9": "ts", "\u0FAA": "tsh", "\u0FAB": "dz", "\u0FAD": "w",
    "\u0FAE": "zh", "\u0FAF": "z", "\u0FB0": "'", "\u0FB1": "y",
    "\u0FB2": "r", "\u0FB3": "l", "\u0FB4": "sh", "\u0FB5": "s",
    "\u0FB6": "h", "\u0FB7": "h", "\u0FB8": "",
}

_TIB_VOWELS: dict[str, str] = {
    "\u0F72": "i",
    "\u0F74": "u",
    "\u0F7A": "e",
    "\u0F7C": "o",
    "\u0F71": "a",
}

_TIB_PREFIXES = {"ག", "ད", "བ", "མ", "འ"}
_TIB_SYLLABLE_RE = re.compile(r"[\u0F40-\u0FBC]+")
_TIB_PUNCT_MAP = {"་": " ", "།": "", "༎": "", "༏": "", "༐": "", "༑": "", "༒": ""}

# 藏文常见拉萨音拼读转换（简明离线规则）
_TIB_PHONETIC_ONSET_MAP: dict[str, str] = {
    "k": "k", "kh": "kh", "g": "k", "ng": "ng",
    "c": "ch", "ch": "ch", "j": "ch", "ny": "ny",
    "t": "t", "th": "th", "d": "t", "n": "n",
    "p": "p", "ph": "ph", "b": "p", "m": "m",
    "ts": "ts", "tsh": "ts", "dz": "dz", "w": "w",
    "zh": "sh", "z": "s", "'": "", "y": "y",
    "r": "r", "l": "l", "sh": "sh", "s": "s", "h": "h", "": "",
}


def _parse_tibetan_syllable(syl: str) -> tuple[str, str]:
    """解析单个藏语音节，返回 (wylie, phonetic_roma)."""
    # 拆成 (基字/辅音, 下加字列表, 元音列表) 序列
    stacks: list[tuple[str, list[str], list[str]]] = []
    for ch in syl:
        if ch in _TIB_CONSONANTS_WYLIE:
            stacks.append((ch, [], []))
        elif ch in _TIB_SUBJOINED_WYLIE:
            if stacks:
                stacks[-1][1].append(_TIB_SUBJOINED_WYLIE[ch])
        elif ch in _TIB_VOWELS:
            if stacks:
                stacks[-1][2].append(_TIB_VOWELS[ch])

    if not stacks:
        return syl, syl

    # 识别根字（Root stack）：带下加字或带元音的堆叠一定是根字；否则按传统前加字/后加字规则定位
    root_idx = 0
    marked = [i for i, (_, subs, vows) in enumerate(stacks) if subs or vows]
    if marked:
        root_idx = marked[0]
    elif len(stacks) == 2:
        root_idx = 1 if stacks[0][0] in _TIB_PREFIXES and stacks[1][0] not in ("ས", "ད", "ང", "ན", "མ", "འ", "ར", "ལ", "ག", "བ") else 0
    elif len(stacks) >= 3:
        root_idx = 1 if stacks[0][0] in _TIB_PREFIXES else 0

    # --- 1. 生成威利转写（EWTS） ---
    wylie_parts: list[str] = []
    for idx, (cons, subs, vows) in enumerate(stacks):
        base = _TIB_CONSONANTS_WYLIE.get(cons, "")
        part = base + "".join(subs)
        if vows:
            part += "".join(vows)
        elif idx == root_idx:
            part += "a"
        wylie_parts.append(part)
    wylie = "".join(wylie_parts)

    # --- 2. 生成近似拉萨音拉丁注音 ---
    root_cons, root_subs, root_vows = stacks[root_idx]
    has_prefix = root_idx > 0
    root_base = _TIB_CONSONANTS_WYLIE.get(root_cons, "")

    # 处理常见上加字 + 下加字（r/l/s 上加时基字往往在 subs[0]）
    if root_cons in ("ར", "ལ", "ས") and root_subs:
        onset = root_subs[0]
        extra_subs = root_subs[1:]
        voiced_prefix = True
    else:
        onset = root_base
        extra_subs = root_subs
        voiced_prefix = has_prefix

    # 特殊词例：藏语属格 ངའི་ -> nga'i, ཁྱོད་ -> khyö, བ་ -> wa
    if syl == "ངའི":
        return wylie, "nga'i"
    if syl == "བ" and not root_subs and not root_vows:
        return wylie, "wa"

    # 下加 y / r 腭化与卷舌规则
    if "y" in extra_subs:
        if onset in ("k", "kh", "g"):
            onset = ("khy" if onset == "kh" else ("gy" if voiced_prefix and onset == "g" else "ky"))
        elif onset in ("p", "ph", "b"):
            onset = "ch"
        elif onset == "m":
            onset = "ny"
    elif "r" in extra_subs:
        if onset in ("k", "kh", "g", "t", "th", "d", "p", "ph", "b"):
            onset = "tr" if onset in ("k", "t", "p") else ("thr" if onset in ("kh", "th", "ph") else "dr")
    elif not voiced_prefix:
        onset = _TIB_PHONETIC_ONSET_MAP.get(onset, onset)

    vowel = root_vows[0] if root_vows else "a"
    suffixes = [_TIB_CONSONANTS_WYLIE.get(c, "") for c, _, _ in stacks[root_idx + 1 :]]
    coda = ""

    if suffixes:
        s1 = suffixes[0]
        if s1 in ("d", "s"):
            # 后加 d/s 使 a/o/u 元音前化（变音），辅音尾脱落
            vowel = {"a": "e", "o": "ö", "u": "ü"}.get(vowel, vowel)
        elif s1 == "n":
            vowel = {"a": "e", "o": "ö", "u": "ü"}.get(vowel, vowel)
            coda = "n"
        elif s1 == "l":
            vowel = {"a": "e", "o": "ö", "u": "ü"}.get(vowel, vowel)
        elif s1 in ("g", "b"):
            coda = "k" if s1 == "g" else "p"
        elif s1 in ("ng", "m", "r"):
            coda = s1
        elif s1 == "'":
            coda = "'i" if any(v == "i" for _, _, vs in stacks[root_idx + 1 :] for v in vs) else ""

    phonetic = f"{onset}{vowel}{coda}"
    return wylie, phonetic


def tibetan_to_wylie(text: str) -> str:
    """将藏文文本离线转为威利转写（EWTS）."""
    out = _TIB_SYLLABLE_RE.sub(lambda m: _parse_tibetan_syllable(m.group(0))[0], text)
    for k, v in _TIB_PUNCT_MAP.items():
        out = out.replace(k, v)
    return re.sub(r" {2,}", " ", out).strip()


def tibetan_to_phonetic(text: str) -> str:
    """将藏文文本离线转为拉萨音近似拉丁注音."""
    out = _TIB_SYLLABLE_RE.sub(lambda m: _parse_tibetan_syllable(m.group(0))[1], text)
    for k, v in _TIB_PUNCT_MAP.items():
        out = out.replace(k, v)
    return re.sub(r" {2,}", " ", out).strip()


def _convert_latin_word_to_cyrillic(word: str) -> str:
    low = word.lower()
    if low in _MONGOL_LATIN_TO_CYR_DICT:
        return _MONGOL_LATIN_TO_CYR_DICT[low]

    out: list[str] = []
    i = 0
    n = len(low)
    while i < n:
        matched = False
        for src, dst in _LATIN_TO_CYR_MULTI:
            if low.startswith(src, i):
                out.append(dst)
                i += len(src)
                matched = True
                break
        if matched:
            continue
        out.append(_LATIN_TO_CYR_SINGLE.get(low[i], low[i]))
        i += 1
    return "".join(out)


def latin_to_cyrillic_mongolian(text: str) -> str:
    """将蒙语拉丁注音按离线近似规则转为西里尔蒙文."""
    return _LATIN_WORD_RE.sub(lambda m: _convert_latin_word_to_cyrillic(m.group(0)), text)


def latin_to_traditional_mongolian(text: str) -> str:
    """将蒙语拉丁注音经西里尔过渡离线近似转为回鹘式传统蒙文（Hudum）."""
    return cyrillic_to_traditional_mongolian(latin_to_cyrillic_mongolian(text))


def convert_script_text(text: str, mode: ScriptConvertMode | str) -> str:
    """统一脚本转换入口（安全保留行首 [mm:ss.xx] 与行内 <mm:ss.xx> 时间戳）."""
    conv = ScriptConvertMode.from_str(mode)
    if conv == ScriptConvertMode.NONE or not text:
        return text

    fn_map = {
        ScriptConvertMode.MONGOL_CYR_TO_TRAD: cyrillic_to_traditional_mongolian,
        ScriptConvertMode.MONGOL_TRAD_TO_CYR: traditional_to_cyrillic_mongolian,
        ScriptConvertMode.MONGOL_TO_LATIN: mongolian_to_latin,
        ScriptConvertMode.MONGOL_LATIN_TO_CYR: latin_to_cyrillic_mongolian,
        ScriptConvertMode.MONGOL_LATIN_TO_TRAD: latin_to_traditional_mongolian,
        ScriptConvertMode.TIBETAN_TO_PHONETIC: tibetan_to_phonetic,
        ScriptConvertMode.TIBETAN_TO_WYLIE: tibetan_to_wylie,
    }
    fn = fn_map[conv]

    ts_prefix_re = re.compile(r"^((?:\[\d{1,3}:\d{2}(?:\.\d{1,3})?\])+)(.*)$")
    inline_tag_re = re.compile(r"(<\d{1,3}:\d{2}(?:\.\d{1,3})?>)")

    def _convert_preserving_inline_tags(body: str) -> str:
        if "<" not in body:
            return fn(body)
        parts = inline_tag_re.split(body)
        return "".join(part if inline_tag_re.fullmatch(part) else fn(part) for part in parts)

    out_lines: list[str] = []
    for line in text.splitlines():
        if m := ts_prefix_re.match(line):
            out_lines.append(m.group(1) + _convert_preserving_inline_tags(m.group(2)))
        else:
            out_lines.append(_convert_preserving_inline_tags(line))
    return "\n".join(out_lines)
