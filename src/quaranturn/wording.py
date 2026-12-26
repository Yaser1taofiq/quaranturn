"""Finds the same words around another number.

People and models repeat a fact in almost the same words: "the deposit was 650 euros", and ten
replies later "your deposit of 560 euros". No grammar is needed to see that, so this works in every
language that puts spaces between its words.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from math import isfinite

from quaranturn.cache import remember
from quaranturn.lexicon import NUMBER_WORDS
from quaranturn.text import MAX_TEXT, clean, lower, sentences
from quaranturn.types import Origin

ENOUGH = 4.0  # points, see `_score`
ENOUGH_FOR_A_MIX_UP = 6.0  # the number was given, but for something else
_CLOSE, _NEAR = 3, 5  # words on each side of the number
_LONGEST = 500  # characters; a longer sentence is about too many things
_CROWDED = 12  # numbers in one sentence; with more it is a list, or data
_MANY = 500  # numbers in one text; what has more is data
_PLACES = 2000  # where a word occurs, the newest ones
_CANDIDATES = 500  # numbers to compare one with

_DIGITS = r"(?:(?<![\w.])\.)?\d+(?:[.,:/]\d+)*(?:[ \u00a0\u202f]\d{3}(?!\d))*"
_SPELLED = "|".join(w for w, n in NUMBER_WORDS.items() if n > 1 and w not in ("hundred", "dozen"))
# Vowels in Hindi, for example. To `re` they are no letters.
_MARKS = "".join(c for c in map(chr, range(0x300, 0x1000)) if unicodedata.category(c)[0] == "M")
_LETTERS = rf"[^\W\d_]+(?:[{_MARKS}]+[^\W\d_]*)*"
_TOKEN = re.compile(
    rf"(?P<number>{_DIGITS}|\b(?:{_SPELLED})(?=[ -][^\W\d_]))"
    rf"|(?P<word>{_LETTERS}(?:['-]{_LETTERS})*)|(?P<sign>[$€£₺¥₹%°])|(?P<other>[^\s\w])",
    re.IGNORECASE,
)
_THOUSANDS = re.compile(r"\d{1,3}(?:[., \u00a0\u202f]\d{3})+")
_YEAR = r"1[89]\d\d|20\d\d"
_ORDINAL = re.compile(r"(?:st|nd|rd|th|s|er|re|ère|e|ème|º|ª|os|as)$", re.IGNORECASE)
_TO = r"(?:-|–|(?:to|and|or|bis|und|oder|à|et|ou|a|y|o|e|до|и|или|ile|ve|veya)\b)"
_RANGE_BEFORE = re.compile(rf"\d\s?[$€£₺%]?\s?(?:{_TO}|of)\s?[$€£₺]?$", re.IGNORECASE)
_RANGE_AFTER = re.compile(rf"\s?[$€£₺%]?\s?(?:{_TO}|of)\s?[$€£₺]?\d", re.IGNORECASE)
_BOUND = re.compile(
    r"(?:[<>≤≥]|\b(?:(?:less|greater|more|fewer|higher|lower|larger|smaller|longer|shorter|older"
    r"|younger) than|at least|at most|up to|under|above|below|exceed\w*|near(?:s|ed)?"
    r"|(?:mehr|weniger|größer|kleiner|höher|niedriger) als|plus de|moins de|m[áa]i?s de|menos de"
    r"|более|менее|больше|меньше|свыше))\s*[$€£₺]?$",
    re.IGNORECASE,
)
_ONE_MORE = re.compile(r"\b(?:an?|another|ein|eine[nmr]?|une?|uma?|una)\s$", re.IGNORECASE)
_CONCLUDES = re.compile(
    r"^\W*(?:therefore|then|thus|hence|consequently|accordingly|rounded|daher|dann|deshalb|somit"
    r"|folglich|donc|alors|ainsi|par conséquent|entonces|por (?:lo )?tanto|então|portanto|logo"
    r"|allora|следовательно|поэтому|таким образом|тогда|итак|dolayısıyla|bu nedenle|o zaman"
    r"|sonuç olarak|böylece)\b"
    r"|\b(?:approximately equal|calculated|we (?:get|have|find|obtain)|predicted|estimated)\b",
    re.IGNORECASE,
)
_IMPERSONAL = re.compile(  # "it costs 90 to", "many people run theirs on port 9090"
    r"\W*(?:it\b[^\d]*\d\S*(?:\s\w+)?\sto\s\w|(?:many|most|some|other) people\b)", re.IGNORECASE
)
_THAN = re.compile(  # "5 meters more than", "3 years ago", "250 euros per person"
    r"\s?-?[^\W\d]*\s+(more|less|fewer|greater|longer|shorter|higher|lower|older|younger|later"
    r"|earlier|before|after|ago|per|pro|par)\b",
    re.IGNORECASE,
)
_ASKS = re.compile(r"[?؟]\W*$|[α-ω]\s*;\s*$")  # Greek asks with a semicolon
_YES_OR_NO = re.compile(  # people leave the question mark out
    r"\W*(?:(?:and|so|but|or|ok|okay|hey|hi)\W+)?(?:(?:is|are|was|were|do|does|did|has|should|must)\b"
    r"|(?:can|could|would|will|may)\b(?!\s+(?:you|u)\b)|est-ce\b|czy\b|правда\b)"
    r"|.*\s(?:mi|m[ıuü](?:s[ıiuü]n\w*|y[ıiuüd]\w+)?)(?:\s\w+)?\W*$",  # "80 il mi var"
    re.IGNORECASE,
)
_WHAT = re.compile(  # "How do I update Ubuntu 22?" takes the 22 for granted
    r"\b(?:how|what|when|where|which|who\w*|why|wie|was|wann|wo\w*|warum|wieso|welche\w*|wer|wem"
    r"|comment|combien|quel\w*|quand|où|pourquoi|quoi|qui|c[óo]mo|cu[áa]\w+|d[óo]nde|qué|qui[ée]n"
    r"|quant\w*|qua[il]\w*|onde|quem|come|quando|dove|perché|chi|cosa|hoe\w*|wat|wanneer|waar\w*"
    r"|welke?|jak\w*|ile|kiedy|gdzie|dlaczego|kt[óo]r\w*|co|как\w*|сколько|когда|где|почему|зачем"
    r"|что|кто|чем|nasıl|kaç\w*|hangi\w*|ne|neden|niçin|nere\w*|kim\w*"
    r"|(?:can|could|would|will) (?:you|u)|kannst|könn\w+|peux|pouvez|pourr\w+|puedes?|podr\w+"
    r"|pode\w*|puoi|potrest\w*|kun|możesz|можешь|можете)\b",
    re.IGNORECASE,
)
_CODE = re.compile(r"[{};<>\\=]|\|\||->|\w\([^()\s]*\w\(")

# The word lists are for English, German, French, Spanish, Portuguese, Russian and Turkish.
_ROUGHLY = re.compile(
    r"(?:~|\b(?:about|around|approximately|approx\.?|roughly|nearly|almost|over|some|etwa|rund|circa"
    r"|ungefähr|environ|presque|unos|unas|aproximadamente|casi|cerca de|quase|около|примерно|почти"
    r"|yaklaşık|neredeyse))\s*[$€£₺]?$",
    re.IGNORECASE,
)
_NEW_STATE = re.compile(
    r"\b(?:now|left|remain\w*|additional\w*|another|extra|instead|at least|at most|up to|example"
    r"|e\.g|(?:increas|decreas|rais|reduc|lower|chang|drop|gr[eo]w)\w*(?=\s(?:\S+\s){0,3}(?:to|by|from)\s)"
    r"|jetzt|statt\w*|erhöh\w*|mindestens|höchstens|beispiel|maintenant|plutôt|augment\w*|moins"
    r"|exemple|ahora|aument\w*|menos|ejemplo|agora|exemplo|теперь|вместо|увелич\w*|например"
    r"|artık|şimdi|yerine|artır\w*|çıkar\w*|en az|en fazla|örne\w+)\b",
    re.IGNORECASE,
)
_SUGGESTS = re.compile(
    r"\b(?:would|could|might|maybe|perhaps|suggest\w*|recommend\w*|let's|würde\w*|könnte\w*"
    r"|vielleicht|empfehl\w*|pourrai\w*|peut-être|recommand\w*|podría\w*|quizás?|recom\w*"
    r"|poderia\w*|talvez|мог\w*|может|рекоменд\w*|belki|öner\w*)\b",
    re.IGNORECASE,
)
# "Ändern Sie den Port auf 9090", "Portu 9090 yapın". For English see `proposals`.
_CHANGES = re.compile(
    r"\b(?:(?:ver)?änder[ens]\w*|umstellen|(?:setzen|stellen|lassen) sie|verschieb\w*|senken"
    r"|starten sie|chang(?:ez|er|erais)|pass(?:e|ez|er) l[ea] \w+ (?:à|en|sur)"
    r"|(?<!vous )mett(?:ez|re)|déplacez|réduisez|lancez|lancer|faites tourner"
    r"|cambi(?:[ae]|ar|aría|amos)|mueva|mover (?:el|la|su|tu)|ponga|poner|reduzca|reducir|ejecute"
    r"|inici(?:e|ar)"
    r"|mud(?:e|ar|aria)|alter(?:e|ar|aria)|coloque|colocar|reduz(?:a|ir)|execute seu"
    r"|измени(?:те|ть)|поменя(?:йте|ть|л|ем)|перенес(?:ите|ти)|поставь?(?:те|ить)|запусти(?:те|ть)"
    r"|(?:değiştir|çevir|çalıştır|taşı|düşür)(?:[iıuü]n(?:[iıuü]z)?|y[ıi]n(?:[ıi]z)?|elim|alım|yalım"
    r"|y?[ea]bilir\w*|me[ny]i\w*|ma[ny]ı\w*)?|\d\S*\s(?:olarak\s)?yap\w+)\b",
    re.IGNORECASE,
)
_ASIDE = re.compile(  # a condition, the past or an example
    r"\b(?:if|unless|suppos(?:e|ing)|imagine|assuming|provided that|as long as|in case"
    r"|once (?:you|the|your)|wenn|falls|sofern|cuando|если|eğer)\b|(?:^|[,;]\s)s[ie]\b"
    r"|\b(?:used to|previously|formerly|back then|last (?:week|month|year)|früher|damals|autrefois"
    r"|solía\w*|antigamente|раньше|eskiden|önceden)\b"
    r"|\b(?:for (?:example|instance)|example:|beispiel|exemple|ejemplo|exemplo|например|örne\w+)",
    re.IGNORECASE,
)
_CITES = re.compile(  # what somebody or something else says
    r"\b(?:says?|said|states?|reads?|wrote|writes|claim(?:s|ed)?|sagt|steht|dit|dice|diz|говорит"
    r"|diyor)\b[^\"“„«]{0,30}[\"“„«]",
    re.IGNORECASE,
)
_DENIED_BEFORE = re.compile(  # but not "isn't it 8080" or "why not 8080"
    r"(?:n't(?!\s(?:i|you|it|that|this|we|they|there)\s)"
    r"|\b(?:(?<!why )not|no longer|never|nicht|kein\w*|pas|não|nunca|jamais|non"
    r"|no (?:es|son|era)|не))"
    r"(?:\s+(?!(?:but|sondern|mais|sino|mas|а|но)\s)[^\s\d.,;:!?]+){0,2}\s*$",
    re.I,
)
_DENIED_AFTER = re.compile(
    r"\s?(?:[^\W\d]|'){0,12}\s?[^\W\d]{0,12}\s(?:değil(?! mi\b)|nicht(?!\s+\d))\b", re.I
)
_NAME_DENIED_AFTER = re.compile(r"\s(?:değil|nicht)\s*(?:$|[.,;!\n])", re.I)  # "Rex değil"
_IN_QUESTION = re.compile(r"[^.!?؟\n]*[?؟]")
_COUNTS_UP = re.compile(  # "Step 8" is no mistake for "step 3"
    r"\b(?:steps?|slides?|chapters?|sections?|parts?|pages?|weeks?|days?|questions?|figures?|fig\.|tables?"
    r"|examples?|levels?|acts?|scenes?|episodes?|lessons?|units?|items?|points?|positions?|options?"
    r"|phases?|rounds?|stages?|tasks?|exercises?|verses?|lines?|articles?|schritt|folie|kapitel"
    r"|abschnitt|teil|seite|woche|tag|frage|abbildung|tabelle|beispiel|aufgabe|étape|chapitre"
    r"|partie|semaine|jour|tableau|exemple|exercice|paso|cap[ií]tulo|parte|p[áa]gina|semana|d[ií]a"
    r"|pregunta|figura|tabla|ejemplo|ejercicio|passo|pergunta|tabela|exemplo|шаг|глава|часть"
    r"|страница|неделя|день|вопрос|рисунок|таблица|пример|adım|bölüm|kısım|sayfa|hafta|gün|soru"
    r"|şekil|tablo|örnek|madde)\s?[#:(]?\s?$",
    re.IGNORECASE,
)
_YOUR = re.compile(
    r"\b(?:your|ihre?[mnrs]?|deine?[mnrs]?|eure?[mnrs]?|votre|vos|ton|ta|tes|sus?|tus?|teu|tuas?"
    r"|seus?|suas?|ваш\w*|тво\w*)\s+((?:[\w-]+\s+){0,2}[\w-]+)"
    r"|([^\W\d_]{2,}[ıiuü]?n[ıiuü]z)(?=\W|[dtlny])",  # "bütçeniz"
    re.IGNORECASE,
)


_OWNER = re.compile(
    r"(?:my|your|our|their|mein|dein|ihre?|unser|euer|eure|notre|votre|nuestr|vuestr|noss|voss"
    r"|nostr|vostr|mijn|jouw|onze|m[oó]j|tw[oó]j|nasz|wasz|наш|ваш|мо[йяеё]|тво|मेर|आपक|तुम्हार|हमार)\S*",
    re.IGNORECASE,
)
_ANY = re.compile(r"(?:an?|eine?|une?|una|uma?|een|bir)\s", re.IGNORECASE)  # any cat, not mine


@dataclass(frozen=True, slots=True)
class Number:
    """A number with the words around it."""

    text: str
    key: str  # the same for "1,500", "1.500" and "1 500"
    digits: str
    left: str  # the words right next to it, or a sign
    right: str
    around: tuple[str, ...]  # `_NEAR` places on each side, "" where no word is
    words: frozenset[str]  # of the whole sentence
    names: frozenset[str]
    first: str  # a word at the start of the sentence that may be a name
    yours: frozenset[str]  # what "your" belongs to
    sentence: str
    start: int  # of the sentence in the message
    end: int
    at: int  # of the number in the sentence
    shape: str  # ":" for 8:30, "/" for 47/17
    than: str  # "5 meters MORE than the base"
    year: bool  # looks like one
    peers: tuple[tuple[str, str, str], ...]  # the other numbers of the sentence
    loose: bool  # says little: one end of a range, an ordinal, one of many, "not 8080"
    rough: bool  # "about 15"

    @property
    def near(self) -> frozenset[str]:
        return frozenset(filter(None, self.around))

    @property
    def close(self) -> frozenset[str]:
        return frozenset(filter(None, self.around[_NEAR - _CLOSE : _NEAR + _CLOSE + 1]))


@dataclass(frozen=True, slots=True)
class Given:
    """A number somebody has mentioned. The words are here as well, because it is quicker."""

    number: Number
    message: int
    origin: Origin
    close: frozenset[str]
    near: frozenset[str]


def _given(number: Number, message: int, origin: Origin) -> Given:
    return Given(number, message, origin, number.close, number.near)


@remember
def numbers(text: str) -> tuple[Number, ...]:
    found: list[Number] = []
    for s in sentences(text[:MAX_TEXT]):
        if len(s.text) <= _LONGEST:
            found += _in_sentence(s.text, s.start, s.end)
        if len(found) >= _MANY:
            break
    return tuple(found)


def _in_sentence(text: str, start: int, end: int) -> Iterator[Number]:
    tokens = [(str(m.lastgroup), m[0], m.start(), m.end()) for m in _TOKEN.finditer(text)]
    stems = [_stem(t) if kind == "word" and _tells(t) else "" for kind, t, _, _ in tokens]
    padded = [""] * _NEAR + stems + [""] * _NEAR
    words = frozenset(filter(None, stems))
    inner = [t for kind, t, _, _ in tokens[1:] if kind == "word" and len(t) > 3]
    capital = [t for t in inner if t[0].isupper()]
    # In German every noun has a capital letter, in a headline every word.
    names = frozenset(map(_stem, capital)) if 3 * len(capital) <= len(inner) + 3 else frozenset()
    yours = frozenset(
        _stem(w)
        for m in _YOUR.finditer(text)
        for w in re.findall(r"[^\W\d_]+", m[1] or m[2])
        if _tells(w)
    )
    first = stems[0] if text[:1].isupper() and not _OWNER.match(text) else ""
    places = [i for i, token in enumerate(tokens) if token[0] == "number"]
    beside = {i: (_beside(tokens, i - 1), _beside(tokens, i + 1)) for i in places}
    keys = {i: _key(tokens[i][1]) for i in places}
    crowded = len(places) > _CROWDED
    others = {i: (*beside[i], keys[i]) for i in places}
    for i in places:
        _, t, a, b = tokens[i]
        after = tokens[i + 1] if i + 1 < len(tokens) else None
        yield Number(
            t, keys[i], _digits(keys[i] if t[0].isalpha() else t), *beside[i],
            tuple(padded[i : i + 2 * _NEAR + 1]), words, names, first, yours, text, start, end, a,
            re.sub(r"[\d\s]", "", keys[i])[:1] if _amount_of(keys[i]) is None else "",
            than[1].lower() if (than := _THAN.match(text, b)) else "",
            bool(re.fullmatch(r"1\d{3}|20\d\d", t)),
            tuple(others[j] for j in places if j != i and not crowded),
            loose=crowded or _is_loose(text, a, b, tokens[i - 1] if i else None, after),
            rough=bool(_ROUGHLY.search(text, max(0, a - 20), a)),
        )  # fmt: skip


def _digits(number: str) -> str:
    return re.sub(r"\D", "", number).lstrip("0") or "0"


def _is_loose(
    text: str, a: int, b: int,
    before: tuple[str, str, int, int] | None, after: tuple[str, str, int, int] | None,
) -> bool:  # fmt: skip
    if before and before[0] == "word" and before[3] == a:
        return True  # B460, H2O, M4: names
    if _RANGE_BEFORE.search(text, max(0, a - 8), a) or _RANGE_AFTER.match(text, b):
        return True
    if _is_denied(text, a, b):
        return True
    if _COUNTS_UP.search(text, max(0, a - 16), a) or _BOUND.search(text, max(0, a - 16), a):
        return True
    if after is None:
        return False
    glued = after[2] == b
    if glued and after[0] == "word":
        return bool(_ORDINAL.match(after[1]))  # "the 7th house", "the 80s"
    if text[a:b] == "100" and after[1] == "%":
        return True  # often means "completely"
    return a == 0 and after[1][0].isupper()  # "6 Which one is better?"


def _is_denied(text: str, a: int, b: int, after: re.Pattern[str] = _DENIED_AFTER) -> bool:
    if _DENIED_BEFORE.search(text, max(0, a - 30), a) or after.match(text, b):
        return not _IN_QUESTION.match(text, b)  # "is it not 8080?"
    return False


@remember
def without_denied(text: str) -> str:
    """A text without the numbers it rejects: "nicht 9090, sondern 8080"."""
    kept, at = "", 0
    for m in re.finditer(_DIGITS, text):
        if _is_denied(text, *m.span()):
            kept += text[at : m.start()]
            at = m.end()
    return kept + text[at:] if at else text


def is_named(name: str, text: str) -> bool:
    """Does the name occur, other than in "not Rex"?"""
    return any(
        not _is_denied(text, *m.span(), _NAME_DENIED_AFTER)
        for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE)
    )


def _beside(tokens: Sequence[tuple[str, str, int, int]], i: int) -> str:
    if 0 < i < len(tokens) - 1 and tokens[i][1] == "-" and tokens[i - 1][3] == tokens[i][2]:
        i += 1  # "a three-month notice", "a 60-litre tank"
    kind, text = tokens[i][:2] if 0 <= i < len(tokens) else ("", "")
    return _stem(text) if kind == "word" else text if kind == "sign" else ""


def _tells(word: str) -> bool:
    """Is this more than a little word like "the" or "und"?"""
    return len(word) >= 4 or (len(word) >= 2 and word.isupper())


@lru_cache(maxsize=16384)
def _stem(word: str) -> str:
    """The same for "sunucum" and "sunucunuz", or for "month" and "months"."""
    word = max(re.split(r"['-]", lower(word)), key=len)
    if len(word) > 5:
        return word[:5]
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _key(number: str) -> str:
    if number[0].isalpha():
        return str(NUMBER_WORDS[lower(number)])
    number = re.sub(r"\s", "", number)
    if number[0] == ".":
        number = f"0{number}"
    if _THOUSANDS.fullmatch(number):
        return re.sub(r"[.,]", "", number)
    number = number.replace(",", ".")
    return number.rstrip("0").rstrip(".") if number.count(".") == 1 else number


@remember
def mentioned(text: str) -> frozenset[str]:
    """The digits of every number in a text, also in code and in endless lines."""
    found = {n.digits for n in numbers(text)}
    for number in set(re.findall(_DIGITS, text if text.isascii() else clean(text))):
        parts = re.findall(r"\d+", number)
        found.add(_digits(number))
        if re.fullmatch(_YEAR, number):
            found.add(number[2:])
        if "/" in number:
            found.update(map(_digits, parts))  # "s/8080/9090/"
        if 2 < len(parts) < 9 and not _THOUSANDS.fullmatch(number):  # a version, a date, a list
            found.update(map(_digits, parts))
            found.update(_digits("".join(parts[:i])) for i in range(2, len(parts)))
    return frozenset(found)


class Numbers:
    """Everything the user, the system prompt and the tools have put a number on."""

    def __init__(self) -> None:
        self._given: list[Given] = []
        self._by_word: dict[str, list[int]] = {}
        self._digits: set[str] = set()
        self._from_tools: set[str] = set()

    def add(self, text: str, message: int, origin: Origin) -> None:
        self._digits |= mentioned(text)
        if origin in (Origin.EVIDENCE, Origin.OUTSIDE):
            self._from_tools |= mentioned(text)
        if origin is Origin.OUTSIDE:
            return
        for n in numbers(text):
            if n.loose or (origin is Origin.USER and is_asked(n)):
                continue
            for word in n.words:
                self._by_word.setdefault(word, []).append(len(self._given))
            self._given.append(_given(n, message, origin))

    def has(self, n: Number) -> bool:
        return n.digits in self._digits

    def add_proposals(self, reply: str) -> None:
        """ "Shall we raise it to 700?" makes 700 a number the user may have agreed to."""
        self._digits.update(n.digits for n in numbers(reply) if _is_proposal(n))

    def differing(self, text: str) -> Iterator[tuple[Number, Given]]:
        """Numbers in a reply that stand where somebody else had another one."""
        if not self._given:
            return
        reply = numbers(text)
        said = {n.key for n in reply}
        found: list[tuple[Number, Given]] = []
        proposed: set[str] = set()
        for n in reply:
            if n.loose:
                continue
            if _is_change(n):
                proposed.add(n.digits)
            if n.digits in proposed or _is_proposal(n) or _is_new(n) or _CODE.search(n.sentence):
                continue
            this = _given(n, -1, Origin.MODEL)
            best = self._best(this, said)
            if best and self._fits_better(this, best) and not _in_series(n, reply):
                found.append((n, best))
        # One wrong number is a slip, two of them in one sentence are a new version of it.
        times = Counter(n.start for n, _ in found)
        yield from (pair for pair in found if times[pair[0].start] == 1)

    def _best(self, this: Given, said: set[str]) -> Given | None:
        n = this.number
        shared = Counter(i for word in n.words for i in self._by_word.get(word, ())[-_PLACES:])
        places = [i for i, _ in shared.most_common(_CANDIDATES)]
        ranked = [(_score(this, self._given[i]), i) for i in places]
        if not ranked:
            return None
        points, i = max(ranked)
        best = self._given[i]
        if points < ENOUGH or best.number.key in said:
            return None
        for p, j in ranked:
            other = self._given[j].number
            if p >= points - 0.5 and other.digits != best.number.digits and other.key not in said:
                return None  # it could as well be this one
        if is_rounded(n, best.number) or self._computed(n, best):
            return None
        return best

    def _fits_better(self, this: Given, best: Given) -> bool:
        """Nobody has given this number, or only for something else entirely."""
        n = this.number
        year = n.digits[2:] if re.fullmatch(_YEAR, n.text) else ""
        if n.digits not in self._digits and year not in self._digits:
            return True
        points = _score(this, best)
        if points < ENOUGH_FOR_A_MIX_UP or n.digits in self._from_tools:
            return False  # "LISTEN 0.0.0.0:9090" says it without any words
        given = [g for g in self._given if g.number.digits == n.digits]
        return bool(given) and max(_score(this, g) for g in given) <= points - 4

    def _computed(self, n: Number, best: Given) -> bool:
        """500 euros for two people are 250 for each."""
        x, y = _amount(n), _amount(best.number)
        if not x or not y:
            return False
        ratio = max(x / y, y / x)
        if 2 <= round(ratio) <= 12 and abs(ratio - round(ratio)) < 0.002 * ratio:
            return True
        beside = {_amount(g.number) for g in self._given if g.message == best.message} - {y, None}
        if len(beside) > 6:
            return False  # with many numbers, some sum always fits
        for z in beside:
            assert z is not None
            results = [y + z, y - z, z - y, y * z, y / z if z else 0, z / y]
            results += [y * z / 100, y + y * z / 100, y - y * z / 100]
            if any(abs(x - r) <= 0.005 * x for r in results):
                return True
        return False


def is_asked(n: Number) -> bool:
    """ "Is a marathon 40 km long?" says nothing, "I paid 650 euros, is that normal?" does."""
    s = n.sentence
    if _YES_OR_NO.match(s) and not _WHAT.search(s, 0, n.at):
        return True
    ends = re.search(r"[,;:–—]\s", s[n.at :])
    return bool(_ASKS.search(s)) and not ends and not _WHAT.search(s)


def asks_whether(sentence: str) -> bool:
    """ "Is the match on Saturday at 18:00?" """
    return bool(_ASKS.search(sentence) and _YES_OR_NO.match(sentence))


def is_quoted(sentence: str, at: int) -> bool:
    """ "The old manual says \"port 9090\"." """
    return bool(_CITES.search(sentence, 0, at))


def _is_change(n: Number) -> bool:
    """ "Portu 9090 yapın", but not "mettez nginx devant, votre serveur utilise le port 9090"."""
    start = max((m.end() for m in _PART_END.finditer(n.sentence, 0, n.at)), default=0)
    end = _PART_END.search(n.sentence, n.at)
    return bool(_CHANGES.search(n.sentence[start : end.start() if end else len(n.sentence)]))


_PART_END = re.compile(r"[,;:]\s")


def _is_proposal(n: Number) -> bool:
    """Is it the number of something new, and not said of what there is?"""
    s = n.sentence
    if _ASIDE.search(s, 0, n.at) or is_quoted(s, n.at):
        return True  # "if you move it to port 9090", "it used to run on port 9090"
    if _is_change(n) or _SUGGESTS.search(s, 0, n.at):
        return True
    return bool(_ASKS.search(s) or _NEW_STATE.search(s))


def _is_new(n: Number) -> bool:
    """ "A 72-year-old man" is somebody else, "therefore 498 °C" was calculated."""
    if n.yours:
        return False
    before = n.sentence[max(0, n.at - 10) : n.at]
    s = n.sentence
    return bool(_ONE_MORE.search(before) or _CONCLUDES.search(s) or _IMPERSONAL.match(s))


def _score(this: Given, other: Given) -> float:
    """How sure is it that two numbers belong to the same thing?"""
    n, given = this.number, other.number
    if n.shape != given.shape or (n.right and given.right and n.right != given.right):
        return 0  # "3 days", "3 weeks"
    if n.than != given.than:
        return 0
    if n.year != given.year and not (n.right and given.right):
        return 0
    for left, right, key in n.peers:
        for other_left, other_right, other_key in given.peers:
            if key != other_key and (left, right) == (other_left, other_right) != ("", ""):
                return 0  # "7 May: 775 euros", "28 May: 1,200 euros"
    if n.names - given.words and given.names - n.words:
        return 0  # the same sentence about somebody else
    if n.first and given.first and n.words ^ given.words == {n.first, given.first}:
        return 0  # "Anna earns 3000 euros", "Peter earns 4000 euros"
    points = 0.0
    if n.year and given.year and not n.right and not given.right:
        points -= 2  # texts about history are full of them
    if n.left and n.left == given.left:
        points += 2 if n.left in n.words else 1
    if n.right and n.right == given.right:
        points += 2
    close, near, words = this.close & other.close, this.near & other.near, n.words & given.words
    points += (len(close - {n.right}) + len(near - {n.right}) + len(words - {n.right})) / 2
    if n.yours & given.words:
        points += 1
    if len(n.digits) > 2 and sorted(n.digits) == sorted(given.digits):
        points += 2  # 650 and 560
    if points >= ENOUGH and _about_something_else(n, given):
        return 0
    return points


def _about_something_else(n: Number, given: Number) -> bool:
    """ "The train takes 4 hours", "the bus takes 6 hours" """
    if _ANY.match(n.sentence) and not _ANY.match(given.sentence):
        return True  # "an average cat weighs 4 kg", "my cat weighs 7 kg"
    a, b = _subject(n.sentence, n.at), _subject(given.sentence, given.at)
    beside = {n.left, n.right}
    others = n.words & given.words - beside
    if not (a and b) or len(others) > 3:
        return False
    here, there = _clause(n.sentence, n.at), _clause(given.sentence, given.at)
    if here - there and there - here and not here & there - beside and n.left not in n.names:
        return True  # "nginx listens on port 443", "my API server runs on port 8080"
    if "" in beside or beside != {given.left, given.right} or len(others) > 2:
        return False
    return not (_has(a, given.sentence) or _has(b, n.sentence))


_CLAUSE_END = re.compile(
    r"[,;:.!?()–—\n]\s|\s-\s|\s(?:and|but|or|so|which|that|because|while|und|aber|oder|dass|weil|et"
    r"|mais|ou|que|y|pero|e|ma|mas|en|maar|и|а|но|что|ve|ama)\s",
    re.IGNORECASE,
)


@lru_cache(maxsize=16384)
def _clause(sentence: str, at: int) -> frozenset[str]:
    """The words of the clause around a number."""
    start = max((m.end() for m in _CLAUSE_END.finditer(sentence, 0, at)), default=0)
    end = _CLAUSE_END.search(sentence, at)
    words = re.findall(_LETTERS, sentence[start : end.start() if end else len(sentence)])
    return frozenset(_stem(w) for w in words if _tells(w))


_SPEAKERS = re.compile(
    r"i|you|we|ich|du|sie|wir|ihr|je|tu|vous|nous|on|yo|tú|usted(?:es)?|nosotros|eu|voc[êe]s?|nós"
    r"|io|noi|voi|ik|jij|wij|я|ты|вы|мы|ben|sen|biz|siz",
    re.IGNORECASE,
)


@lru_cache(maxsize=16384)
def _subject(sentence: str, at: int) -> str:
    """The first word that is no article, in front of the verb: the "train" that takes 4 hours."""
    clause = _CLAUSE_END.split(sentence[:at])[-1]
    words = re.findall(_LETTERS, clause)[:-1]
    if not words or _SPEAKERS.fullmatch(words[0]):
        return ""
    if len(words) > 1 and (len(words[0]) <= 3 or _OWNER.fullmatch(words[0])):
        return _stem(words[1])
    return _stem(words[0]) if words and len(words[0]) > 3 else ""


@lru_cache(maxsize=16384)
def _has(stem: str, sentence: str) -> bool:
    return any(_stem(w) == stem for w in re.findall(_LETTERS, sentence))


def _in_series(n: Number, reply: Sequence[Number]) -> bool:
    """ "Week 1: 3 sessions, week 2: 4 sessions" """
    near = n.near
    return any(
        o.key != n.key
        and (
            (o.left, o.right) == (n.left, n.right) != ("", "")
            or (o.right == n.right != "" and 2 * len(o.near & near) >= len(near))
            or (o.sentence != n.sentence and 2 * len(o.near & near) >= max(2, len(near)))
        )
        for o in reply
    )  # fmt: skip


def _amount(n: Number) -> float | None:
    return _amount_of(n.key)


def _amount_of(key: str) -> float | None:
    try:
        amount = float(key)
    except ValueError:
        return None  # "8:30", "1.2.3"
    return amount if isfinite(amount) else None


@remember
def amounts(text: str) -> tuple[tuple[float, str], ...]:
    """The numbers of a text that one can calculate with, and the word behind each."""
    return tuple((x, n.right) for n in numbers(text) if (x := _amount(n)) is not None)


def is_calculated(n: Number, old: float, others: Sequence[tuple[float, str]]) -> bool:
    """Is this what one gets from the old number and one or two others?"""
    x = _amount(n)
    if not x or not old or len(others) > 6:  # with many numbers, some sum always fits
        return False
    if len(n.digits) > 2 and sorted(n.digits) == sorted(_digits(f"{old:g}")):
        return False  # 312 and 321
    results = [old * a / b for (a, _), (b, _) in permutations(others, 2) if b]
    for (a, unit), (b, other) in permutations([(old, n.right), *others], 2):
        results += [a * b, a / b if b else 0]
        if other in ("%", "perce", "proze"):
            results += [a * (1 + b / 100), a * (1 - b / 100)]
        if unit == other or not unit or not other:
            results += [a + b, a - b]
    rounding = 0.5 / 10 ** len(n.key.partition(".")[2])
    return any(abs(x - result) <= min(rounding, 0.01 * x) for result in results)


def is_rounded(n: Number, given: Number) -> bool:
    """ "about 15 km" for 14.6, "2,000 people" for 1,987"""
    x, y = _amount(n), _amount(given)
    if x is None or y is None:
        return False
    if n.rough:
        return abs(x - y) <= 0.1 * abs(y)
    whole, _, decimals = n.key.partition(".")
    places = len(decimals) or len(whole.rstrip("0")) - len(whole)
    return round(y, places) == x and abs(x - y) <= 0.05 * abs(y)
