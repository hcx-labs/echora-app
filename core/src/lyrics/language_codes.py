"""One spelling per language: ISO 639-1 where it exists, else the ISO 639-2/3 code.

Lyrics languages arrive from several places that disagree: fastText labels (``en``, ``ceb``),
IndicLID (``hin``), Navidrome's embedded lyrics ``lang`` tag (``eng``, ``jpn``, ``xxx``), and
people typing a code (``jp``, ``kr``). Without one spelling the same language splits into several
browse filters and curations miss songs. ``normalize_language`` folds them together.
"""

from __future__ import annotations

import re

# ISO 639-2 (bibliographic and terminology forms) and ISO 639-3 codes of every ISO 639-1 language.
_THREE_TO_TWO_TABLE = """
aar aa abk ab afr af aka ak alb sq sqi sq amh am ara ar arg an arm hy hye hy asm as ava av ave ae
aym ay aze az bak ba bam bm baq eu eus eu bel be ben bn bis bi bos bs bre br bul bg bur my mya my
cat ca cha ch che ce chi zh zho zh chu cu chv cv cor kw cos co cre cr cze cs ces cs dan da div dv
dut nl nld nl dzo dz eng en epo eo est et ewe ee fao fo fij fj fin fi fre fr fra fr fry fy ful ff
geo ka kat ka ger de deu de gla gd gle ga glg gl glv gv gre el ell el grn gn guj gu hat ht hau ha
heb he her hz hin hi hmo ho hrv hr hun hu ibo ig ice is isl is ido io iii ii iku iu ile ie ina ia
ind id ipk ik ita it jav jv jpn ja kal kl kan kn kas ks kau kr kaz kk khm km kik ki kin rw kir ky
kom kv kon kg kor ko kua kj kur ku lao lo lat la lav lv lim li lin ln lit lt ltz lb lub lu lug lg
mac mk mkd mk mah mh mal ml mao mi mri mi mar mr may ms msa ms mlg mg mlt mt mon mn nau na nav nv
nbl nr nde nd ndo ng nep ne nno nn nob nb nor no nya ny oci oc oji oj ori or orm om oss os pan pa
per fa fas fa pli pi pol pl por pt pus ps que qu roh rm rum ro ron ro run rn rus ru sag sg san sa
sin si slo sk slk sk slv sl sme se smo sm sna sn snd sd som so sot st spa es srd sc srp sr ssw ss
sun su swa sw swe sv tah ty tam ta tat tt tel te tgk tg tgl tl tha th tib bo bod bo tir ti ton to
tsn tn tso ts tuk tk tur tr twi tw uig ug ukr uk urd ur uzb uz ven ve vie vi vol vo wel cy cym cy
wln wa wol wo xho xh yid yi yor yo zha za zul zu
"""
THREE_TO_TWO: dict[str, str] = dict(
    zip(*[iter(_THREE_TO_TWO_TABLE.split())] * 2, strict=True)  # pairs: code, ISO 639-1
)

# Country codes and retired codes people use for a language. ``kr`` is Kanuri in ISO 639-1, but in
# a music library it is Korea far more often than Kanuri lyrics, so it folds into Korean.
ALIASES: dict[str, str] = {
    "jp": "ja",
    "kr": "ko",
    "cn": "zh",
    "gr": "el",
    "dk": "da",
    "cz": "cs",
    "ua": "uk",
    "vn": "vi",
    "iw": "he",
    "in": "id",
    "ji": "yi",
    "mo": "ro",
    "jw": "jv",
    "cmn": "zh",  # Mandarin; fastText's and Whisper's Chinese
    "zsm": "ms",  # Standard Malay
    "pes": "fa",  # Iranian Persian
    "arb": "ar",  # Standard Arabic
}

# English names some taggers write instead of a code.
NAMES: dict[str, str] = {
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "yue",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "portuguese": "pt",
    "italian": "it",
    "russian": "ru",
    "hindi": "hi",
    "urdu": "ur",
    "punjabi": "pa",
    "arabic": "ar",
    "turkish": "tr",
    "thai": "th",
    "vietnamese": "vi",
    "indonesian": "id",
    "tagalog": "tl",
    "filipino": "fil",
}

# "No linguistic content", "undetermined", "multiple" and Navidrome's unknown marker.
UNKNOWN = frozenset({"und", "zxx", "xxx", "mul", "mis", "unknown", "none", "null", "n/a"})

_SUBTAG = re.compile(r"^[a-z0-9]{1,8}$")


def normalize_language(code: object, *, keep_region: bool = False) -> str | None:
    """The canonical lower-case code of ``code``, or ``None`` for no language.

    ``eng`` and ``EN`` become ``en``, ``jp`` becomes ``ja``, ``__label__ceb`` stays ``ceb``.
    Region and script subtags are dropped unless ``keep_region`` (``pt_BR`` → ``pt-br``); a song's
    language is its language, while a translation target may be regional.
    """
    if not isinstance(code, str):
        return None
    value = code.strip().lower().removeprefix("__label__").replace("_", "-")
    if not value:
        return None
    if value in NAMES:
        return NAMES[value]
    base, *rest = value.split("-")
    if base in UNKNOWN or not base.isalpha() or not 2 <= len(base) <= 3:
        return None
    base = ALIASES.get(base) or THREE_TO_TWO.get(base) or base
    subtags = [part for part in rest if _SUBTAG.match(part)] if keep_region else []
    return "-".join([base, *subtags])
