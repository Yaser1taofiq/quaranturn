"""Turns sentences into claims: what is it about, which value does it give, how sure is it.

A sentence is tokenized, each token gets a one-letter tag, and small regular expressions over the
tag string find the subject that belongs to a value. "The API server is now listening on port 8080"
becomes `dnnBaVpo#`, which reads as noun phrase, "is", verb, "on port", value.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import StrEnum

from quaranturn.lexicon import (
    ADVERBS,
    ALIASES,
    APPROXIMATELY,
    BE,
    BOUNDS,
    BREAKS,
    CHANGED,
    CONTRASTS,
    DETERMINERS,
    DIRECTIVES,
    ENVIRONMENTS,
    FAMILY_WORDS,
    HAVING,
    HYPOTHETICAL,
    LISTENING,
    MODALS_FIRM,
    MODALS_SOFT,
    NAME_NOUNS,
    NEGATIONS,
    NEUTRAL,
    OTHERS,
    PARTICIPLES,
    PAST,
    PREPOSITIONS,
    PRONOUNS,
    QUESTION_WORDS,
    RETRACTIONS,
    STATES,
    SWITCHES,
    TENTATIVE,
    VERB_ATTRIBUTES,
)
from quaranturn.values import Value, family_member, find_values, flag, text_value

MAX_SENTENCE = 600


class Mood(StrEnum):
    FACT = "fact"
    CHANGE = "change"  # "I've raised the timeout to 60s"
    REQUEST = "request"  # "raise the timeout to 60s"
    TENTATIVE = "tentative"  # "I think it was 60s"
    PAST = "past"  # "it used to be 60s"


@dataclass(frozen=True, slots=True)
class Claim:
    about: frozenset[str]
    value: Value
    mood: Mood = Mood.FACT
    negated: bool = False
    scope: frozenset[str] = frozenset()  # environments, "default", "maximum", ...
    vague: bool = False  # the subject was a pronoun nobody could resolve
    label: str = ""
    firm: bool = False  # a full sentence about "the", "your" or a named thing, not a list label
    under: tuple[frozenset[str], ...] = ()  # what the headings above it are about
    bare: bool = False  # nothing was understood but a number and the words around it


@dataclass(slots=True)
class _Token:
    text: str
    low: str
    tag: str
    value: Value | None = None


@dataclass(slots=True)
class Context:
    """What the message has been about so far, to resolve "it" and bare list items."""

    subject: list[str] = field(default_factory=list)
    firm: bool = False
    topic: list[str] = field(default_factory=list)
    heading: list[str] = field(default_factory=list)


_WORD = re.compile(r"[A-Za-zÀ-ɏ0-9_](?:[\w/+#&.-]*[\w+#])?|'(?:s|re|m|ve|ll|d|t)\b|n't\b|[^\w\s]")
_CONTRACTION = re.compile(r"\b(ca|wo|sha)?(\w*)n't\b", re.IGNORECASE)

# Tags: # value, d determiner, n noun, o noun that takes a number ("port 80"), ' possessive,
# r pronoun, B be, V other verb, D do, m will/must, M could/might, a adverb, k bound ("at least"),
# x negation, f of/for, t to, F from, p other preposition, e colon or equals sign, c conjunction,
# S state word ("enabled"), and , ( ) for punctuation.
_SUBJECT = r"(?:(?P<np>(?:[dn'oSpf]|V(?=[no']))*[noS])|(?P<it>r)|(?<![^c,(])(?P<same>))"
_BE = re.compile(_SUBJECT + r"[am]*(?P<x>x?)[am]*(?P<verb>B)(?P<rest>[aBx]*V?[aptdofkFx]*)$")
_VERB = re.compile(_SUBJECT + r"[am]*D?(?P<x>x?)[amB]*(?P<verb>V)(?P<rest>[aptdofkF]*)$")
_LINK = re.compile(r"(?P<np>(?:[dn'oSpfV])*[noSV])\)?(?:Ba*[VS])?e(?P<rest>[a]*)$")
_TERSE = re.compile(r"(?:^|[c,(#])a*(?P<np>n{1,2})(?P<rest>)$")  # "fridge 14h, oven 230C"
_OF = re.compile(r"(?P<np>(?:[dn'oSp])*[noS])(?P<rest>f[adk]*)$")
_CHANGED_TO = re.compile(r"[Vn]d?(?P<np>(?:[dn'oSpf]|V(?=[no']))*[noS])[tp][ado]*$")
_FROM = re.compile(r"F[ado]*$")
_OLD_VALUE = re.compile(r"F[ado]*#(?=t[ado]*$)")
_OWNER = re.compile(r"(?P<np>(?:[dn'oS])*[noS])[am]*(?:V|B)[da]*$")
_AT = re.compile(r"(?P<np>(?:[dn'oSf])*[noS])(?P<rest>p[dao]*)$")
_CLAUSE_SUBJECT = re.compile(r"^[ca,]*(?P<np>(?:[dn'oSpf]|V(?=[no']))*[noS])[amx]*D?[amxM]*[BV]")
_LABELLED = re.compile(r"(?P<np>[dn'o]{1,4})e(?=[^#]*[VB][^#e]*#)")
_NOUNS_AFTER = re.compile(r"(?:f[da]*)?(?P<nouns>[no]{1,3})")

_LABELS = frozenset(
    "port ports version room gate seat floor terminal flight suite apartment release".split()
)
_SOFTWARE = frozenset(
    "node nodejs node.js java jdk php ubuntu ios android windows debian fedora postgres python "
    "ruby go swift kotlin angular react django laravel gcc llvm cuda".split()
)
_MEASURE_ADJECTIVES = {"old": "age", "tall": "height", "high": "height", "wide": "width",
                       "deep": "depth", "away": "distance", "long": "", "thick": "thickness",
                       "heavy": "weight", "each": "each", "total": ""}  # fmt: skip
_FILLERS = frozenset(
    "btw fyi please pls thanks thx ok okay yes yeah yep no nope hi hey hello oh well sorry im ive "
    "id think guess believe remember note sure lol kindly etc eg ie great perfect".split()
)
_RELATIVE_TIME = frozenset("ago later earlier before after left remaining more less extra".split())

_REQUEST = re.compile(
    r"^(?:(?:ok|okay|so|and|then|now|also|please|actually|just|hey|hi|yes|yeah|no|oh|btw|alright"
    r"|great|thanks|perfect|cool)[\s,.!]+)*"
    r"(?:(?:can|could|would|will) (?:you|we)(?: please| also| just)*|let's|lets|please|go ahead and"
    r"|(?:i|we)(?:'d| would)? (?:want|need|like|have|decided|prefer|plan)(?: you)? to"
    r"|make sure to|time to)?\s*(?:please |just |now )*(?P<verb>[a-z]+)\b",
    re.IGNORECASE,
)
_ANNOUNCED = re.compile(
    r"\b(?:i|we)(?:'ve| have|'ll| will|'m| am)?(?: just| already| now| also| going to| gone ahead"
    r"| and| then)* (?P<verb>[a-z]+)\b",
    re.IGNORECASE,
)


_CHOICE = re.compile(
    r"^(?:(?:ok|okay|yes|yeah|hmm|alright|right|then|so|well|oh)[\s,.!]+)*(?:let's |lets )?"
    r"(?:(?:go|going|stick|stay)(?: ahead)? with |use |(?:i'll )?take |(?:i )?prefer )?(?:the )?"
    r"(?P<name>[\w+#-]+(?:\.[\w+#-]+)*(?: [\w+#-]+)??)"
    r"(?:,? (?:then|please|pls|it is|sounds good|is fine|for me|for now|thanks))*[\s.!]*$",
    re.IGNORECASE,
)


def stem(word: str) -> str:
    """Singular, lower case, aliases folded: "Databases" and "db" are both "database"."""
    word = word.lower().strip("'`\"-_.")
    if word in ALIASES:
        return ALIASES[word]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith(("ches", "shes", "xes", "sses", "zes")):
            word = word[:-2]
        else:
            word = word[:-1]
    return ALIASES.get(word, word)


def _root(word: str) -> str:
    """Fold "caching" and "cache" together. The result is a key, not a word."""
    if len(word) > 6 and word.endswith("ing"):
        word = word[:-3]
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def split_identifier(name: str) -> list[str]:
    """`maxRetryCount`, `max_retry_count` and `max-retry-count` all give the same three words."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    return [w for w in re.split(r"[\s_./:\-\[\]]+", name) if w]


# Words the kind of a value already implies.
_IMPLIED = {
    "duration": {"time", "duration", "long", "period", "take", "last"},
    "money": {"price", "amount", "money"},
    "date": {"date", "day", "time", "schedule"},
    "time": {"time", "date", "hour", "schedule"},
    "weight": {"weight", "weigh"},
    "temperature": {"temperature", "temp", "degree", "heat"},
    "size": {"size", "space", "capacity", "folder", "directory", "disk"},
    "version": {"version"},
    "length": {"distance"},
    "speed": {"speed"},
    "percent": {"percentage", "rate", "percent"},
}


_SMALL_WORDS = PREPOSITIONS | frozenset("of for to from by and or no nr after".split())


def make_about(words: list[str], value: Value) -> tuple[frozenset[str], frozenset[str]]:
    """Normalize a noun phrase into (what it is about, scope)."""
    about, scope = set(), set()
    implied = _IMPLIED.get(value.kind, set())
    if value.kind == "name":
        implied = {*value.family.split(), "stack", "platform", "technology", "tech"}
        implied |= FAMILY_WORDS.get(value.family, frozenset())
    for raw in words:
        for part in split_identifier(raw) if re.search(r"[_\-./]|[a-z][A-Z]", raw) else [raw]:
            low = part.lower()
            if low in ENVIRONMENTS:
                scope.add(ENVIRONMENTS[low])
                continue
            if low in _SMALL_WORDS:
                continue
            word = stem(low)
            if word in CONTRASTS:
                scope.add(word)
            elif word not in NEUTRAL and low not in DETERMINERS and word not in implied and word:
                about.add(_root(word))
    return frozenset(about), frozenset(scope)


def _tokenize(sentence: str) -> list[_Token]:
    tokens: list[_Token] = []
    cursor = 0
    mentions = find_values(sentence)
    for mention in [*mentions, None]:
        stop = mention.start if mention else len(sentence)
        gap = _CONTRACTION.sub(_expand, sentence[cursor:stop])
        for m in _WORD.finditer(gap):
            low = m[0].lower()
            tokens.append(_Token(m[0], low, _tag(low)))
        if mention:
            tokens.append(
                _Token(mention.value.text, mention.value.text.lower(), "#", mention.value)
            )
            cursor = mention.end
    _retag(tokens)
    return tokens


def _expand(m: re.Match[str]) -> str:
    irregular = {"ca": "can", "wo": "will", "sha": "shall"}
    verb = irregular.get((m[1] or "").lower(), (m[1] or "") + m[2])
    return f"{verb} not"


def _tag(low: str) -> str:
    if low in _FILLERS:
        return "r" if low in ("im", "ive", "id") else "c"
    if low in (":", "=", "→"):
        return "e"
    if low in ",;":
        return ","
    if low in ("(", ")", "[", "]"):
        return "(" if low in "([" else ")"
    if not (low[0].isalnum() or low[0] in "'_"):
        return "c" if low in "–—-.!?/|" else "a"
    for tag, words in _TAGS:
        if low in words:
            return tag
    return "n"


_TAGS: tuple[tuple[str, frozenset[str]], ...] = (
    ("x", NEGATIONS),
    ("B", BE),
    ("o", _LABELS),
    ("D", frozenset({"do", "does", "did"})),
    ("m", MODALS_FIRM - HAVING),
    ("M", MODALS_SOFT),
    ("k", BOUNDS),
    ("f", frozenset({"of", "for"})),
    ("t", frozenset({"to"})),
    ("F", frozenset({"from"})),
    ("p", PREPOSITIONS),
    ("a", ADVERBS | APPROXIMATELY),
    ("c", BREAKS),
    ("d", DETERMINERS - {"this", "that", "these", "those"}),
    ("r", PRONOUNS),
    ("V", LISTENING | HAVING | PARTICIPLES | frozenset(VERB_ATTRIBUTES)),
    ("S", frozenset(STATES)),
)


def _retag(tokens: list[_Token]) -> None:
    """Fix words whose role depends on their neighbours."""
    for i, token in enumerate(tokens):
        before = tokens[i - 1].tag if i else ""
        after = tokens[i + 1].tag if i + 1 < len(tokens) else ""
        if token.value is not None and token.value.kind == "path":
            if before != "B" and after in ("n", "o", "B", "V", "D", "m", "a"):
                token.tag = "n"  # "orders.csv has 1500 lines"
            continue
        if token.value is not None and token.value.kind == "name":
            modifies = after in ("n", "o", "'") and before != "V"
            acts = after in ("B", "V", "D", "m", "a", "e") and before in ("", "d", "c", ",", "n")
            if (modifies or acts) and not _is_version(tokens, i + 1):
                token.tag = "n"  # "the Redis port is", "nginx listens on"
        elif token.low == "up" and before == "V" and tokens[i + 1 : i + 2] and after != "t":
            token.tag = "a"  # "takes up 58 GB", but "takes up to 5 minutes"
        elif token.low == "'s":
            token.tag = "'" if after in ("n", "o") and before in ("n", "o", "#") else "B"
        elif token.tag == "r" and token.low in ("this", "that", "these", "those"):
            if after in ("n", "o", "V") and token.low != "that":
                token.tag = "d"
            elif token.low == "that" and before in ("n", "V", "#", "r"):
                token.tag = "c"
        elif token.tag == "V" and token.low not in ("have", "has", "had"):
            noun = before in ("d", "'") or (before in ("n", "S") and after == "B")
            if (
                noun
                or (after == "e" and before in ("", "n", "c", ","))
                or (after == "n" and i + 2 < len(tokens) and tokens[i + 2].tag in ("B", "e", "V"))
            ):
                token.tag = "n"
        elif token.tag == "S" and (before == "d" or after in ("n", "o")):
            token.tag = "n"
        elif token.low in ("have", "has", "had") and i + 1 < len(tokens):
            nxt = next((t for t in tokens[i + 1 :] if t.tag not in "ax"), token)
            token.tag = "m" if nxt.tag in ("V", "B", "t") else "V"


def _is_version(tokens: list[_Token], i: int) -> bool:
    return i < len(tokens) and tokens[i].value is not None


_NOT_PROSE = re.compile(
    r"[;{}]\s*$|[{}]|\\\w|==|=>|\(\)|</?\w+[ >]|^\s*[\"']\w+[\"']\s*:"
    r"|\d\s*[-+*/×]\s*\d+\s*=|[=≈≤≥].*(?:[*^√∫∑±×÷]|\d\s*[-+/]\s*[\d(]|\blog\b|\bln\b)"
    r"|^\W*(?:\w\s*[=≈]\s*\S+\W*)+$|^\W*\d+(?:\.\d+)*\.?\s*$|\bP\("
)


def extract(sentence: str, context: Context, *, user: bool) -> list[Claim]:
    """Return the claims one sentence makes."""
    if not sentence or len(sentence) > MAX_SENTENCE or _NOT_PROSE.search(sentence):
        return []
    low = f" {sentence.lower()} "
    question = sentence.rstrip("\"') ").endswith("?") or bool(user and _ASKS.match(sentence))
    if not user and (question or any(p in low for p in RETRACTIONS)):
        return []
    tentative = any(f" {p}" in low for p in TENTATIVE)
    found: list[Claim] = []
    if user and not question:
        chosen = _CHOICE.match(sentence.strip())
        name = family_member(chosen["name"]) if chosen else None
        if name:
            return [Claim(frozenset(), name, Mood.REQUEST)]
    for clause in _clauses(_tokenize(sentence)):
        claims = list(_clause_claims(clause, context, user=user, question=question))
        if tentative:
            claims = [replace(c, mood=Mood.TENTATIVE) if c.mood is Mood.FACT else c for c in claims]
        found.extend(claims)
    if re.search(r"\bshould\b", sentence, re.I) if user else _SUPPOSES.search(sentence):
        found = [c for c in found if c.value.kind != "flag"]
    found = [c for c in found if not _is_difference(c, sentence)]
    if found and (context.topic or context.heading):
        above = (make_about(words, _NOTHING)[0] for words in (context.topic, context.heading))
        under = tuple(words for words in above if words)
        found = [replace(c, under=under) for c in found]
    return found


_NOTHING = Value("text", "", ("",))


# Many people leave out the question mark.
_ASKS = re.compile(
    r"\W*(?:how\s+(?:to|do|does|can|is|are|should|many|much|long)|whether"
    r"|(?:is|are|does|did)\s+(?!\w+ing\b|not\b|set\b|on\b|at\b|in\b|now\b))\b",
    re.IGNORECASE,
)
_SUPPOSES = re.compile(r"\b(?:if|when|whenever|unless|whether|in case|once|until)\b", re.IGNORECASE)


def _is_difference(claim: Claim, sentence: str) -> bool:
    """The height is not 5 meters if it is "5 meters greater than the base"."""
    than = rf"{re.escape(claim.value.text)}\s+(?:more|less|fewer|\w+er)\s+than\b"
    return bool(re.search(than, sentence, re.IGNORECASE))


def _clauses(tokens: list[_Token]) -> Iterator[list[_Token]]:
    start = 0
    for i, token in enumerate(tokens):
        after = tokens[i + 1] if i + 1 < len(tokens) else None
        if token.low in (";", "–", "—", "-", ".", "!") or (
            token.tag == ","
            and after is not None
            and (after.tag == "c" or after.low in QUESTION_WORDS or after.low in PRONOUNS)
        ):
            if start < i:
                yield tokens[start:i]
            start = i + 1
    if start < len(tokens):
        yield tokens[start:]


def _clause_claims(
    tokens: list[_Token], context: Context, *, user: bool, question: bool
) -> Iterator[Claim]:
    tags = "".join(t.tag for t in tokens)
    low = f" {' '.join(t.low for t in tokens)} "
    request = _request_verb(tokens, low)
    if request is None or not user:
        if any(p in low for p in HYPOTHETICAL) or (not user and any(p in low for p in OTHERS)):
            return
        first = tokens[0].low
        if question and (first in QUESTION_WORDS or tags[0] == "c"):
            return
    mood = Mood.FACT
    announced = _ANNOUNCED.search(low)
    if request is not None:
        mood = Mood.REQUEST
    elif announced and announced["verb"] in CHANGED | DIRECTIVES:
        mood = Mood.CHANGE
    elif " used to " in low or " no longer " in low or _is_past(tokens):
        mood = Mood.PAST

    label = _LABELLED.match(tags)
    if label:
        words = _words_of(tokens[: label.end("np")])
        if words:
            context.subject, context.firm = words, True
        tokens = tokens[label.end() :]
        tags = tags[label.end() :]
    subject = _CLAUSE_SUBJECT.match(tags)
    if subject and request is None:
        words = _words_of(tokens[subject.start("np") : subject.end("np")])
        if words:
            context.subject = words
            context.firm = _is_firm(tokens[subject.start("np") : subject.end("np")])

    for i, token in enumerate(tokens):
        if token.tag == "#":
            claim = _value_claim(tokens, tags, i, context, request, mood, user=user)
            if claim is not None:
                yield claim
    yield from _word_claims(tokens, tags, context, mood, user=user)
    yield from _inverse_claims(tokens, tags, mood)
    yield from _switch_claims(tokens, tags, request, mood)


def _is_past(tokens: list[_Token]) -> bool:
    if any(t.low in PAST for t in tokens):
        return True
    was = any(t.low in ("was", "were", "had") for t in tokens)
    return was and any(t.low in ("before", "earlier", "once", "ago") for t in tokens[1:])


def _request_verb(tokens: list[_Token], low: str) -> int | None:
    """Index of the verb when the clause tells somebody to change something."""
    m = _REQUEST.match(low.strip())
    if not m or (m["verb"] not in DIRECTIVES and m["verb"] not in SWITCHES):
        return None
    index = next((i for i, t in enumerate(tokens) if t.low == m["verb"]), None)
    if index is not None and index + 1 < len(tokens) and tokens[index + 1].tag == "e":
        return None  # "Set: 4 plates"
    return index


_DEFINITE = frozenset("the my our your this his her their its".split())
_OURS = frozenset("i we you my our your im ive we're you're".split())
_WISHES = frozenset(
    "need needs require requires required want minimum least upgrade upgrading update updating "
    "install installing switch switching move try to if once unless until".split()
)
_OR_NEWER = frozenset("newer later higher above older earlier below".split())


def _is_firm(tokens: list[_Token]) -> bool:
    """ "The gateway", "your budget", "Redis": something particular, not "a file" or "files"."""
    first = next((t for t in tokens if t.tag != "p"), tokens[0])  # "with your budget"
    return first.low in _DEFINITE or any(t.tag == "'" or t.value is not None for t in tokens)


def _words_of(tokens: list[_Token]) -> list[str]:
    """The nouns. A file name says more than what comes before it: "the data directory /srv/db"."""
    words: list[str] = []
    named = False
    for t in tokens:
        if t.value is not None and t.value.kind == "path":
            words, named = [re.split(r"[/\\]", t.text.rstrip("/\\"))[-1]], True
        elif t.tag in "noVS" and not (named and t.low in _FILE_WORDS):
            words.append(t.text)
    return words


_FILE_WORDS = frozenset("file files folder directory script document".split())


_TERSE_KINDS = frozenset({"duration", "temperature", "date", "time", "money", "size", "ident"})


def _value_claim(
    tokens: list[_Token], tags: str, i: int, context: Context, request: int | None, mood: Mood,
    *, user: bool,
) -> Claim | None:  # fmt: skip
    value = tokens[i].value
    assert value is not None
    left = tags[:i]
    lows = [t.low for t in tokens]
    if _FROM.search(left) and "#" in tags[i + 1 :]:
        return None  # "from port 8080 to port 9090"
    old = _OLD_VALUE.search(left)
    if old:
        a, b = old.span()
        tokens, tags = tokens[:a] + tokens[b:], tags[:a] + tags[b:]
        return _value_claim(tokens, tags, i - (b - a), context, request, mood, user=user)
    if lows[max(0, i - 2) : i] in (["instead", "of"], ["rather", "than"]):
        return None

    place = _PLACE.match(tags, i + 1) if value.kind == "duration" else None
    if place and mood is Mood.FACT and "M" not in left:  # "24 hours in the fridge"
        firm = any(t.low in _DEFINITE for t in tokens[i + 1 : place.start("np")])
        return _claim(
            _words_of(tokens[place.start("np") : place.end("np")]), value, mood, firm=firm
        )
    counted = (
        _COUNTED.match(tags, i + 1) if value.kind == "number" and _STARTS.search(left) else None
    )
    if counted and tokens[counted.end() - 1].low not in _PRESCRIPTIVE:
        words = _words_of(tokens[i + 1 : counted.end("nouns")])
        if words[0].lower() not in _RELATIVE_TIME:
            return _claim(words, value, mood)
    after = (
        None
        if _port_like(value) and tags[:i].endswith(("p", "o"))
        else _NOUNS_AFTER.match(tags, i + 1)
    )
    trailing = tokens[after.start("nouns") : after.end("nouns")] if after else []
    if trailing and trailing[0].low in _RELATIVE_TIME:
        return None
    nouns: list[str] = []
    for token in trailing:
        if token.low in _MEASURE_ADJECTIVES:
            nouns.append(_MEASURE_ADJECTIVES[token.low])
            break
        nouns.append(token.text)
    label = [tokens[i - 1].text] if left.endswith("o") else []

    software = _software_before(tokens, i)
    if software:
        # "You are on Node 20" and "your Python 3.12", but not "you need Python 3.13 or newer".
        before = {t.low for t in tokens[:i]}
        bound = any(t.low in _OR_NEWER for t in tokens[i + 1 : i + 3])
        owned = not bound and bool(before & _OURS) and not before & _WISHES
        stated = re.search(r"[VBpGe][apdt]*[n#]$", left) or (i > 1 and tokens[i - 2].low in _OURS)
        if not stated and mood is Mood.FACT:
            return None
        if value.kind == "number":
            value = replace(value, kind="version")
        return _claim([software], value, mood, tags=left, firm=owned)

    if request is not None and request < i:
        words = _words_of(tokens[request + 1 : i])
        between = tags[request + 1 : i]
        if "c" in between or "," in between:
            return None
        if not words and "r" in between:
            words = list(context.subject)
        return _claim([*words, *nouns], value, mood, tags=between, firm=True)

    if mood is Mood.CHANGE:
        m = _CHANGED_TO.search(left)
        if m:
            words = _words_of(tokens[m.start("np") : m.end("np")])
            return _claim([*words, *label, *nouns], value, mood, firm=True)
    m = _LINK.search(left) or _BE.search(left) or _VERB.search(left)
    if m is None and user and value.kind in _TERSE_KINDS and not nouns:
        m = _TERSE.search(left)
        if m:
            words = _words_of(tokens[m.start("np") : m.end("np")])
            return _claim(words, value, mood, firm=True)
    if m is None and nouns and value.kind != "number" and re.search(r"(?:^|[cp,fBV])[da]*$", left):
        owner = _OWNER.search(left)
        words = _words_of(tokens[owner.start("np") : owner.end("np")]) if owner else []
        return None if "M" in left else _claim([*words, *nouns], value, mood, firm=bool(owner))
    if m is None:
        m = _OF.search(left)
        if m is None and (value.kind in ("date", "time") or label or _port_like(value)):
            m = _AT.search(left)
            if _port_like(value) and not label and value.kind == "number":
                if lows[i - 1] == "in":
                    return None  # "the massacre in 1890"
                label = ["port"]
        if m is None or "M" in left or "r" in left[: m.start()]:
            return None
        words = _words_of(tokens[m.start("np") : m.end("np")])
        owner = _OWNER.search(left[: m.start()]) if m.re is _OF else None
        if owner:  # "the gateway has a timeout of 30s"
            words = [*_words_of(tokens[owner.start("np") : owner.end("np")]), *words]
        firm = bool(owner) or _is_firm(tokens[m.start("np") : m.end("np")])
        return _claim([*words, *label, *nouns], value, mood, tags=m["rest"], firm=firm)

    groups = m.groupdict()
    rest = groups.get("rest") or ""
    if "k" in rest or "M" in left[m.start() :]:
        return None
    verb = tokens[m.start("verb")].low if groups.get("verb") else ""
    participle = next((t.low for t in tokens[m.start("rest") : i] if t.tag == "V"), "")
    words, vague = _subject_words(tokens, m, context)
    past = verb in ("was", "were") and value.kind != "date"
    changed = {verb, participle} & CHANGED and "t" in rest
    if mood is Mood.FACT and changed and (user or not past):
        mood = Mood.CHANGE
    elif mood is Mood.FACT and past:
        mood = Mood.PAST
    main = participle or verb
    if main in LISTENING and value.kind == "number" and not nouns and _port_like(value):
        label = ["port"]
    elif main in VERB_ATTRIBUTES and not (nouns and value.kind == "number"):
        attribute = VERB_ATTRIBUTES[main]
        if attribute != "duration" or value.kind == "duration":  # "takes up 58 GB"
            words = [*words, attribute]
    negated = "x" in rest or bool(groups.get("x"))
    if negated and not user:
        return None
    if value.kind == "number" and nouns and not label and verb not in _POSSESSING:
        return None  # "they used 20 apples" says nothing about how many there are
    if m.re is _LINK:
        firm = False
    elif groups.get("np"):
        firm = _is_firm(tokens[m.start("np") : m.end("np")])
    else:
        addressed = groups.get("it") and tokens[m.start("it")].low in ("you", "we")
        firm = context.firm or user or bool(addressed)
    return _claim(
        [*words, *label, *nouns], value, mood, tags=rest, negated=negated, vague=vague,
        topic=context.topic if m.re is _LINK or not words else [],
        default="default" in lows, firm=firm,
    )  # fmt: skip


_PLACE = re.compile(r"p[dp]*(?P<np>n{1,2})(?![no'#])")
_STARTS = re.compile(r"(?:^|[c,e(])d?$")
_COUNTED = re.compile(r"(?P<nouns>[no]{1,3})[am]*[BV]")
_PRESCRIPTIVE = frozenset("need needs require requires fit fits make makes take takes".split())


_POSSESSING = BE | frozenset(
    "has have had contains contain includes include holds hold seats comes ships owns own booked "
    "invited hosting listens listen runs run".split()
)


def _port_like(value: Value) -> bool:
    if value.kind != "number":
        return False
    return "port" in value.key or (
        value.text.isdigit() and 80 <= int(value.text) <= 65535 and len(value.text) >= 2
    )


def _software_before(tokens: list[_Token], i: int) -> str:
    """The product a version number belongs to: "Python 3.11", "node 20"."""
    value = tokens[i].value
    if i == 0 or value is None or value.kind not in ("version", "number"):
        return ""
    before = tokens[i - 1]
    if before.value is not None:
        return before.text if before.value.kind == "name" and not _port_like(value) else ""
    if before.tag == "n" and (value.kind == "version" or before.low in _SOFTWARE):
        return before.text
    return ""


def _subject_words(
    tokens: list[_Token], m: re.Match[str], context: Context
) -> tuple[list[str], bool]:
    groups = m.groupdict()
    if groups.get("np"):
        return _words_of(tokens[m.start("np") : m.end("np")]), False
    if groups.get("it"):
        it, after = tokens[m.start("it")].low, [t.low for t in tokens[m.end() : m.end() + 2]]
        if it in ("i", "we", "you", "there", "here") or (it == "it" and "to" in after):
            return [], False  # "it takes 5 minutes to set up"
    return list(context.subject), not context.subject


def _claim(
    words: list[str], value: Value, mood: Mood, *, tags: str = "", negated: bool = False,
    vague: bool = False, topic: list[str] | None = None, default: bool = False, firm: bool = False,
) -> Claim | None:  # fmt: skip
    if "k" in tags:
        return None
    about, scope = make_about(words, value)
    if default:
        scope |= {"default"}
    if topic and len(about) <= 1:
        above, wider = make_about(topic, value)
        about, scope, words = about | above, scope | wider, [*topic, *words]
    if value.kind == "name":
        if negated or "x" in tags:
            return None
    elif not about or all(len(w) < 3 for w in about):
        return None  # variables: "x = 5"
    return Claim(about, value, mood, negated or "x" in tags, scope, vague, " ".join(words), firm)


_NAMED = re.compile(
    r"(?P<np>(?:[dn'oSpf]|V(?=[no']))*[noS])[am]*(?P<x>x?)"
    r"(?:B[aBx]*(?P<called>V?)a*d?|e)(?P<text>[nSV]{1,4})(?![no#B])"
)
_STATE = re.compile(
    r"(?P<np>(?:[dn'oSpf]|V(?=[no']))*[noS])[am]*(?P<x>x?)[am]*"
    r"B(?P<rest>[aBx]*V?a*)(?P<state>[Sp])(?=[cp,.()tf]|$)"
)


def _word_claims(
    tokens: list[_Token], tags: str, context: Context, mood: Mood, *, user: bool
) -> Iterator[Claim]:
    """Claims whose value is a word: "caching is disabled", "the branch is main"."""
    if "M" in tags:
        return
    for m in _STATE.finditer(tags):
        state = STATES.get(tokens[m.start("state")].low)
        if state is None:
            continue
        negated = bool(m["x"]) or "x" in m["rest"]
        value = flag(state[0], state[1] is not negated, tokens[m.start("state")].text)
        subject = tokens[m.start("np") : m.end("np")]
        claim = _claim(_words_of(subject), value, mood, firm=_is_firm(subject))
        if claim:
            yield claim
    for m in _NAMED.finditer(tags):
        head = stem(tokens[m.end("np") - 1].low)
        words = _words_of(tokens[m.start("np") : m.end("np")])
        phrase = tokens[m.start("text") : m.end("text")]
        text = " ".join(t.text for t in phrase)
        member = family_member(text)
        if member is None:
            named = bool(m["called"]) and tokens[m.start("called")].low in ("called", "named")
            if m["called"] and not named:
                continue
            capital = text[:1].isupper()
            if not named and not (head in _TITLES and capital) and head not in _PLAIN_WORD_NOUNS:
                continue
            if any(t.tag != "n" for t in phrase) or re.search(r"(?:ed|ing|ble|ful|ous|ly)$", text):
                continue  # "the branch is protected"
        value = member or text_value(text)
        if not value.key[0]:
            continue
        firm = (
            _is_firm(tokens[m.start("np") : m.end("np")]) and tags[m.end("np") : m.end()][:1] != "e"
        )
        claim = _claim(words, value, mood, negated=bool(m["x"]), topic=context.topic, firm=firm)
        if claim:
            yield claim


_INVERSE = re.compile(r"(?:^|(?<=[c,]))(?P<name>n{1,3})Ba*d(?P<np>(?:[dn'oSpf])*[no])(?=[,c.]|$)")


def _inverse_claims(tokens: list[_Token], tags: str, mood: Mood) -> Iterator[Claim]:
    """ "Ada is the project lead" says the same as "the project lead is Ada"."""
    for m in _INVERSE.finditer(tags):
        name = tokens[m.start("name") : m.end("name")]
        if stem(tokens[m.end("np") - 1].low) in NAME_NOUNS and all(
            t.text[0].isupper() for t in name
        ):
            words = _words_of(tokens[m.start("np") : m.end("np")])
            text = " ".join(t.text for t in name)
            claim = _claim(words, family_member(text) or text_value(text), mood)
            if claim:
                yield claim


_PLAIN_WORD_NOUNS = frozenset(
    "tier encoding protocol branch region timezone username database bucket environment".split()
)
_TITLES = frozenset(
    "owner lead manager maintainer author region city country hotel airline airport destination "
    "teacher doctor supervisor captain winner capital birthplace hometown landlord contact "
    "employer client customer sponsor vendor provider supplier".split()
)


def _switch_claims(
    tokens: list[_Token], tags: str, request: int | None, mood: Mood
) -> Iterator[Claim]:
    """ "Disable caching", "we've turned off notifications"."""
    for i, token in enumerate(tokens):
        verb = token.low.removesuffix("d") if token.low.endswith("ed") else token.low
        end = i + 1
        if (
            verb in SWITCHES
            and (i == request or token.low.endswith("d"))
            and not tags[:i].endswith("B")
        ):
            truth = SWITCHES[verb]
        elif token.low in ("turn", "turned", "switch", "switched") and tags[end : end + 1] == "p":
            if tokens[end].low not in ("on", "off"):
                continue
            truth = tokens[end].low == "on"
            end += 1
        else:
            continue
        m = re.compile(r"(?:[dn'o]|V(?=[no']))*[noV]").match(tags, end)
        if not m:
            continue
        switched = flag("enabled", truth, token.text)
        claim = _claim(_words_of(tokens[end : m.end()]), switched, mood, firm=True)
        if claim:
            yield claim if mood is not Mood.FACT else replace(claim, mood=Mood.CHANGE)
