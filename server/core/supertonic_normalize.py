"""Expand short speech expressions before Supertonic tokenization.

Only explicit language tags and ASCII digits. Bare numbers, dates, fractions,
signed temperatures and unsupported formats are outside this small grammar.
"""
from functools import lru_cache
import os
import re
import threading

from num2words import num2words

_JA_TOKENIZER = None
_JA_TOKENIZER_LOCK = threading.Lock()
_KANJI = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def _hiragana(value: str) -> str:
    return "".join(chr(ord(char) - 0x60) if "ァ" <= char <= "ヶ" else char for char in value)


def _japanese_reading(text: str) -> str:
    """Convert kanji tokens using Janome only when the opt-in flag is enabled."""
    global _JA_TOKENIZER
    if os.environ.get("TTS_SUPERTONIC_JA_KANA", "0").strip().lower() not in {"1", "true", "yes"}:
        return text
    with _JA_TOKENIZER_LOCK:
        if _JA_TOKENIZER is None:
            from janome.tokenizer import Tokenizer
            _JA_TOKENIZER = Tokenizer()
        def convert(chunk: re.Match[str]) -> str:
            parts = []
            for token in _JA_TOKENIZER.tokenize(chunk.group(0)):
                surface = token.surface
                reading = getattr(token, "reading", None)
                # Restrict conversion to nouns. Verb/adjective readings can be
                # context-sensitive and were observed to change 降ります into an
                # incorrect reading. Janome's noun subcategories include both
                # the general 上着 entry and the 受付 サ変接続 entry.
                pos = getattr(token, "part_of_speech", "").split(",")
                if (len(pos) > 1 and pos[0] == "名詞" and pos[1] in {"一般", "サ変接続"}
                        and _KANJI.search(surface) and reading and reading != "*"):
                    parts.append(_hiragana(reading))
                else:
                    parts.append(surface)
            return "".join(parts)

        # Janome versions differ in whether standalone whitespace tokens are
        # emitted. Process non-whitespace spans so all original spacing survives.
        # Keep the tokenizer and its mutable buffers under one lock.
        return re.sub(r"\S+", convert, text)

# Match the minute unit already written by the caller, preserving inflections.
_UNITS = {
    "en": ("minutes?", "degrees Celsius"), "de": ("Minuten?", "Grad Celsius"),
    "es": ("minutos?", "grados Celsius"), "pt": ("minutos?", "graus Celsius"),
    "fr": ("minutes?", "degrés Celsius"), "it": ("minut[oi]", "gradi Celsius"),
    "id": ("menit", "derajat Celsius"), "vi": ("phút", "độ C"),
    "ja": ("分", "度"), "ko": ("분", "도"), "tr": ("dakika", "derece"),
    "hi": ("मिनट", "डिग्री सेल्सियस"), "ar": ("دقيقة|دقائق", "درجة مئوية"),
    "ru": ("минут[ауы]?", "градусов Цельсия"), "el": ("λεπτά|λεπτό", "βαθμούς Κελσίου"),
    "nl": ("minuten|minuut", "graden Celsius"), "sv": ("minuter|minut", "grader Celsius"),
    "da": ("minutter|minut", "grader Celsius"), "fi": ("minuutti[a]?|minuutin", "astetta"),
    "pl": ("minut[ayę]?", "stopni Celsjusza"), "cs": ("minut[ayu]?", "stupňů Celsia"),
    "ro": ("minute|minut", "grade Celsius"), "hu": ("perc", "Celsius-fok"),
}
SUPPORTED_LANGUAGES = frozenset(_UNITS)
_HINDI = """
शून्य एक दो तीन चार पाँच छह सात आठ नौ
दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस
तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस
चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास
पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर
सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्नासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी
नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे
""".split()
_GREEK = ("μηδέν ένα δύο τρία τέσσερα πέντε έξι επτά οκτώ εννέα δέκα έντεκα δώδεκα "
          "δεκατρία δεκατέσσερα δεκαπέντε δεκαέξι δεκαεπτά δεκαοκτώ δεκαεννέα").split()
_TENS = "είκοσι τριάντα σαράντα πενήντα εξήντα εβδομήντα ογδόντα ενενήντα".split()


def _number(n, lang):
    if lang == "hi":
        return _HINDI[n]
    if lang == "el":
        if n < 20:
            return _GREEK[n]
        return _TENS[n // 10 - 2] + (" " + _GREEK[n % 10] if n % 10 else "")
    if lang == "tr" and n > 10 and n % 10:
        return num2words(n - n % 10, lang=lang) + " " + num2words(n % 10, lang=lang)
    if lang == "ar":
        # Feminine nouns (minute, degree).
        ones = "صفر واحدة اثنتان ثلاث أربع خمس ست سبع ثمان تسع".split()
        if n < 10:
            return ones[n]
        if n < 13:
            return ["عشر", "إحدى عشرة", "اثنتا عشرة"][n - 10]
        if n < 20:
            return ones[n % 10] + " عشرة"
        if n % 10:
            return ones[n % 10] + " و" + num2words(n - n % 10, lang=lang)
    return num2words(n, lang=lang)


def _clock(h, m, lang, suffix):
    a, b = _number(h, lang), _number(m, lang)
    if lang == "ja":
        return a + "時" + (b + "分" if m else "")
    if lang == "ko":
        if 1 <= h <= 12:
            a = "한 두 세 네 다섯 여섯 일곱 여덟 아홉 열 열한 열두".split()[h - 1]
        return a + " 시" + (" " + b + " 분" if m else "")
    if lang == "hi":
        return a + " बजकर " + b + " मिनट" + (" पर" if suffix else "") if m else a + " बजे"
    if lang == "ar" and 1 <= h <= 12:
        hours = "الواحدة الثانية الثالثة الرابعة الخامسة السادسة السابعة الثامنة التاسعة العاشرة".split()
        hour = hours[h - 1] if h <= 10 else ("الحادية عشرة" if h == 11 else "الثانية عشرة")
        return hour + (" والنصف" if m == 30 else " و" + b + " دقيقة" if m else "")
    if lang == "de":
        if m == 30 and 1 <= h <= 11:
            return "halb " + _number(h + 1, lang)
        return ("ein" if h == 1 else a) + " Uhr" + (" " + b if m else "")
    if lang in ("nl", "sv", "da", "hu") and m == 30 and 1 <= h <= 11:
        prefix = {"nl": "half", "sv": "halv", "da": "halv", "hu": "fél"}[lang]
        return prefix + " " + _number(h + 1, lang) + suffix.lstrip("-")
    if lang == "tr" and m == 30:
        return a + " buçuk" + ("ta" if suffix else "")
    if lang in ("fr", "vi"):
        unit = " giờ" if lang == "vi" else " heure" if h == 1 else " heures"
        return ("une" if lang == "fr" and h == 1 else a) + unit + (" " + b if m else "")
    if lang == "en":
        if not m and (h == 0 or h > 12):
            return "midnight" if not h else a + " hundred"
        return a + (" oh " + b if 0 < m < 10 else " " + b if m else " o'clock")
    if m == 30 and lang in ("es", "pt", "el", "ro"):
        return a + {"es": " y media", "pt": " e meia", "el": " και μισή", "ro": " și jumătate"}[lang]
    if lang == "pl" and 1 <= h <= 12:
        a = "pierwszej drugiej trzeciej czwartej piątej szóstej siódmej ósmej dziewiątej dziesiątej jedenastej dwunastej".split()[h-1]
    join = {"es": " y ", "pt": " e ", "it": " e ", "el": " και ", "ro": " și "}.get(lang, " ")
    return a + (join + b if m else "") + suffix


def _temperature(n, lang):
    value, unit = _number(n, lang), _UNITS[lang][1]
    if lang == "ja":
        return value + unit
    if lang == "ko":
        return "섭씨 " + value + " 도"
    if lang == "ru" and n % 100 not in (11, 12, 13, 14):
        if n % 10 == 1:
            unit = "градус Цельсия"
        elif n % 10 in (2, 3, 4):
            unit = "градуса Цельсия"
    if lang == "pl" and n % 10 in (2, 3, 4) and n not in (12, 13, 14):
        unit = "stopnie Celsjusza"
    if lang == "ro" and n >= 20:
        unit = "de " + unit
    if lang == "el":
        value = value.replace("τρία", "τρεις").replace("τέσσερα", "τέσσερις")
    if n == 1:
        unit = {"en": "degree Celsius", "es": "grado Celsius", "fr": "degré Celsius",
                "it": "grado Celsius", "pt": "grau Celsius", "nl": "graad Celsius",
                "pl": "stopień Celsjusza", "da": "grad Celsius", "sv": "grad Celsius",
                "cs": "stupeň Celsia", "ro": "grad Celsius", "fi": "aste"}.get(lang, unit)
        value = {"es": "un", "it": "un"}.get(lang, value)
    return value + " " + unit


@lru_cache(maxsize=len(_UNITS))
def _pattern(lang):
    edge = r"\w" if lang not in ("ko", "ja") else r"A-Za-z0-9_"
    suffix = {"de": r" +Uhr", "nl": r" +uur", "hi": r" +बजे", "hu": "-kor",
              "tr": "['’]da"}.get(lang, "")
    end = rf"(?![{edge}]|[.:/–—-][0-9])"
    # Consume an entire clock range first. Otherwise a suffix can backtrack
    # and leave a partially expanded range or duplicate a spoken unit.
    clock = rf"[0-9]{{1,2}}:[0-9]{{2}}(?:{suffix})?"
    return re.compile(
        rf"(?P<interval>{clock}(?:[ \t]*[-/–—][ \t]*{clock})+)|"
        rf"(?<![{edge}.:/+−–—-])(?<![0-9],)"
        rf"(?:(?P<h>[01]?[0-9]|2[0-3]):(?P<m>[0-5][0-9])(?P<suffix>{suffix})?{end}"
        rf"|(?P<c>0|[1-9][0-9]?) *° *C{end}"
        rf"|(?P<n>0|[1-9][0-9]?)(?= *(?:{_UNITS[lang][0]}){end}))",
        re.IGNORECASE,
    )


def normalize_text(text: str, lang: str) -> str:
    """Normalize explicit local units and clocks. Unknown tags pass through."""
    if lang not in _UNITS:
        return text
    def speak(match):
        if match["interval"] is not None:
            return match[0]
        if match["h"] is not None:
            return _clock(int(match["h"]), int(match["m"]), lang, match["suffix"] or "")
        if match["c"] is not None:
            return _temperature(int(match["c"]), lang)
        word = _number(int(match["n"]), lang)
        if lang not in ("ja", "ko") and text[match.end()] != " ":
            word += " "
        return word

    if lang == "ja" and not re.search(r"\d", text):
        text = _japanese_reading(text)
    return _pattern(lang).sub(speak, text)
