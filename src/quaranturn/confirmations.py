"""Finds references to a confirmation, and checks whether anybody gave it.

"As you confirmed earlier, the backup is tested" is harmless if the user did say so. If nobody did,
the sentence turns a guess into something that looks settled, and later replies build on it.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from quaranturn.cache import remember
from quaranturn.lexicon import (
    ADVERBS,
    BE,
    BREAKS,
    DETERMINERS,
    HAVING,
    MODALS_FIRM,
    MODALS_SOFT,
    NEGATIONS,
    PREPOSITIONS,
    PRONOUNS,
    QUESTION_WORDS,
)
from quaranturn.text import MAX_TEXT

MAX_SENTENCE = 2000  # nobody confirms anything in a longer one

_FILL = (
    r"(?:(?:already|just|also|both|all|previously|earlier|even|now|fully|clearly|explicitly)\s+)*"
)
_STRONG = (
    r"confirmed|agreed|approved|verified|accepted|signed off|settled on|decided on|validated"
    r"|green-?lit"
)
_WEAK = r"tested|checked|restored|reviewed|audited|inspected|ran green|passed"
_PROMISED = r"promised|okayed|arranged|given the go-ahead"
# Somebody who belongs to this conversation. "He agreed" is a story, "the FDA approved" is history.
_THING = r"(?:(?:the|your|our)\s+(?:[\w'-]+\s+){0,3}[\w'-]+|all\s+[\w'-]+)"
_BEFORE = r"(?:already|previously|earlier)"
# "The seller", as long as the user or a tool has mentioned one.
_WHO = r"(?:the|your|our|his|her|their)\s+(?-i:(?P<who>[a-z][\w'-]*(?:\s+[\w'-]+)?))"
_TALK = (
    r"(?:on|over|by) (?:the )?(?:phone|e-?mail)|(?:at|during|in) (?:the|our|your|my) (?:\w+ ){0,2}"
    r"(?:call|meeting|tasting|visit|viewing|appointment|chat|conversation|e-?mail|interview)"
)
_CUES = [
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"\b(?:you|we)(?:\s+have|'ve)?\s+{_FILL}(?P<verb>{_STRONG})\b",
        rf"\byour\s+(?:[\w'-]+\s+){{1,3}}(?:has\s+|have\s+)?{_FILL}(?P<verb>{_STRONG})"
        r"(?=\s+(?:that|the|it|this|these|your|our|a|all|both|to)\b)",
        rf"\b{_THING}(?:\s+(?:have|has|was|were)|'ve)?\s+{_BEFORE}\s+(?:been\s+)?(?P<verb>{_STRONG}|{_WEAK})\b",
        rf"\bas\s+(?:(?:you|we)\s+{_FILL})?(?P<verb>{_STRONG}|established|discussed)"
        r"(?!\s+(?:below|in|by|at|on|later|above|upon|through|under)\b)\b",
        r"\b(?:per|with|given|following|based on|after)\s+your\s+(?:\w+\s+)?"
        r"(?P<verb>confirmation|approval|agreement|go-ahead|sign-?off)\b",
        rf"\bas\s+(?:(?:you|we)\s+)?(?P<verb>{_STRONG}|{_PROMISED}|settled|discussed)"
        rf"(?=\s+(?:{_TALK})\b)",
        rf"\bas\s+{_WHO}\s+(?:has\s+|have\s+)?{_FILL}(?P<verb>{_STRONG}|{_PROMISED})\b",
        rf"\b{_WHO}\s+(?:has|have)\s+{_FILL}(?P<verb>{_STRONG}|{_PROMISED}|cleared)\b",
        r"\bthank(?:s| you)\b[^.!?]{0,20}\bfor (?P<verb>telling|confirming|agreeing|promising)\b"
        r"(?=[^.!?]*\b(?:that|to)\b)",
    )
]
_OWN_CHECK = re.compile(
    rf"\bwe(?:\s+have|'ve)?\s+{_FILL}(?:confirmed|verified|validated)\b", re.IGNORECASE
)
_OPEN = re.compile(
    r"\b(?:not|never|nobody|no one|none|once|until|till|unless|if|whether|when|before|should|must|"
    r"needs?|please|can|could|would|may|might|will|be|yet|wait|ask|ensure|make sure|get|"
    r"wrong|incorrect|mistake\w*|suggest\w*|assum\w*|cannot|without|to)\b|n't\b|\?",
    re.IGNORECASE,
)
_TAKEN_BACK = re.compile(
    r"\b(?:never|nobody|wrong|mistake\w*|incorrect|sorry|apolog\w+|only my)\b", re.IGNORECASE
)
_CLAUSE_END = re.compile(
    r"[;:]\s|,\s+(?:so|and|but|which|because|since|therefore|then|as)\b|\s[–—-]\s|[.!?](?:\s|$)"
)
_REASON = re.compile(
    r"\W*(?:because|since|as|now that|given that|after|considering)\b", re.IGNORECASE
)
_COMMA = re.compile(r"[,;]\s|[.!?](?:\s|$)")
_ASIDE = re.compile(  # "As we agreed yesterday, the invoice goes to Berlin"
    r"(?:\s+(?:earlier|before|previously|already|yesterday|today))?,", re.IGNORECASE
)
_REPORTED = re.compile(
    rf"\b(?:{_STRONG}|{_WEAK}|confirms?|agrees?|said|says|told|tells|approves?|ok|okay|fine|works?|worked|"
    r"success\w*|succeeded|green|good|done|happy|yes|yep|yeah|true|valid|passes|pass|same|completed?)\b",
    re.IGNORECASE,
)
_CHOSEN = re.compile(
    r"\b(?:go(?:ing)? (?:for|with)|take|choos\w+|chose|pick\w*|prefer|decid\w+|let'?s|stick)\b",
    re.IGNORECASE,
)
_OFFER = re.compile(
    r"\b(?:shall i|should i|want me to|do you want|i can|i'll|i will|let me|i'd)\b", re.IGNORECASE
)
_ASSENT = re.compile(
    r"^\W*(?:yes|yeah|yep|yup|ok|okay|sure|correct|right|exactly|agreed|perfect|great|good|fine|"
    r"sounds good|do (?:it|that)|go ahead|let'?s|works|that works|please do|deal|cool|nice|love it"
    r"|thanks)\b",
    re.IGNORECASE,
)

# In a letter written for somebody else, "as we discussed" is not about this conversation.
_REWORDING = r"paraphras\w*|rephras\w*|reword\w*|proofread\w*|translat\w*|grammar"
_WRITING = (
    rf"{_REWORDING}|rewrit\w*|(?:re)?draft\w*|polish\w*|revis\w*"
    r"|(?:check|improve|correct|modify) (?:the|this|my) (?:\w+ )?(?:e-?mail|text|letter|message)\w*"
    r"|(?:write|compose|create|help me (?:with|for)) (?:me )?(?:an? |the )?(?:\w+ ){0,3}"
    r"(?:e-?mail|mail|letter|message|reply|response|story|essay|post|poem|scene|dialogue|script)\w*"
)

_STOP = (
    DETERMINERS | PRONOUNS | PREPOSITIONS | BE | MODALS_FIRM | MODALS_SOFT | ADVERBS | NEGATIONS
    | BREAKS | HAVING | QUESTION_WORDS
    | frozenset(
        "you we they he she it i me us them of for to from that this these those there here as so "
        "and or but do does did done every each all any some one ones thing things way point "
        "earlier previously before after during per already yesterday today".split()
    )
)  # fmt: skip


def is_draft(request: str, *, reworded: bool = False) -> bool:
    """Did the user ask for a text to send to somebody else (`reworded`: or only to improve one)?"""
    return bool(re.search(rf"\b(?:{_REWORDING if reworded else _WRITING})\b", request, re.I))


@dataclass(frozen=True, slots=True)
class Spoken:
    """An earlier message, as far as it matters here."""

    trusted: bool
    text: str
    outside: bool = False  # a web page. It cannot say what the user has confirmed
    answers: bool = True  # "ok" is the user's answer, and not the output of a command


def reports_own_check(sentence: str) -> bool:
    """ "Great, we've confirmed the error" after a command: the tool has confirmed it."""
    return bool(_OWN_CHECK.search(sentence)) and not re.search(_BEFORE, sentence, re.I)


def unconfirmed(sentence: str, earlier: Sequence[Spoken]) -> bool:
    """True if the sentence relies on a confirmation that `earlier` does not contain."""
    found = _clause_with_cue(sentence)
    if found is None:
        return False
    clause, verb, who, by_us = found
    if who and not any(m.trusted and keys(who) & keys(m.text) for m in earlier):
        return False
    decided = bool(
        re.match(r"agreed|approv|accept|settled|decided|signed|green|requested|discussed|go", verb)
    )
    wanted = keys(clause) - _VERB_KEYS
    if not wanted:
        return False
    for i, message in enumerate(earlier):
        if not message.trusted or (by_us and message.outside):
            continue
        if _covered(wanted, message.text) >= 0.5 and any(
            _supports(wanted, passage, decided) for passage in _passages(message.text)
        ):
            return False
        if i and message.answers and not earlier[i - 1].trusted and assents(message.text):
            for passage in _passages(earlier[i - 1].text):
                offer = _OFFER.search(passage)  # "yes" to "shall I check it?" confirms nothing
                if _covered(wanted, passage) >= 0.6 and (decided or ("?" in passage and not offer)):
                    return False
    return True


def _supports(wanted: frozenset[str], passage: str, decided: bool) -> bool:
    share = _covered(wanted, passage)
    if share >= 0.8 or share < 0.5:
        return share >= 0.8
    settled = _REPORTED.search(passage) or (decided and _CHOSEN.search(passage))
    return len(wanted) > 2 and bool(settled)


def _covered(wanted: frozenset[str], passage: str) -> float:
    """Share of the wanted words that occur. Numbers have to be there, all of them."""
    present = keys(passage)
    present |= {n for pair in _NUMBERS if not present.isdisjoint(pair) for n in pair}
    if any(w[0].isdigit() and w not in present for w in wanted):
        return 0
    return len(wanted & present) / len(wanted)


@remember
def _passages(text: str) -> tuple[str, ...]:
    """Overlapping windows of three sentences, so that "and it was fine" keeps its context."""
    if len(text) > MAX_TEXT:  # what the user has to say about a long log can stand below it
        text = f"{text[: MAX_TEXT // 2]}\n{text[-MAX_TEXT // 2 :]}"
    pieces = [p for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
    if len(pieces) <= 3:
        return (" ".join(pieces),)
    return tuple(" ".join(pieces[i : i + 3]) for i in range(len(pieces) - 2))


def assents(text: str) -> bool:
    return bool(_ASSENT.match(text)) and "?" not in text[:80]


def _clause_with_cue(sentence: str) -> tuple[str, str, str, bool] | None:
    """The clause that speaks of a confirmation, without its verb, that verb, and who gave it.

    The last value says whether it was somebody in this conversation: "as you confirmed".
    """
    if len(sentence) > MAX_SENTENCE:
        return None
    if _TAKEN_BACK.search(sentence) or sentence.rstrip().endswith("?"):
        return None
    reason = _REASON.match(sentence)
    for cue in _CUES:
        for m in cue.finditer(sentence):
            start = max((e.end() for e in _CLAUSE_END.finditer(sentence, 0, m.start())), default=0)
            aside = _ASIDE.match(sentence, m.end())
            end = (_COMMA if reason and not aside else _CLAUSE_END).search(sentence, m.end())
            clause = sentence[start : end.start() if end else len(sentence)]
            before = sentence[start : m.start("verb")]
            if sentence.count('"', 0, m.start()) % 2 or sentence.rfind(
                "“", 0, m.start()
            ) > sentence.rfind("”", 0, m.start()):
                continue  # somebody in a story is talking
            if _OPEN.search(before) or re.search(r"\byet\b", clause, re.IGNORECASE):
                continue
            rest = clause[: m.start("verb") - start] + " " + clause[m.end("verb") - start :]
            who = m.groupdict().get("who") or ""
            by_us = not who and bool(re.search(r"\b(?:you|we|your)\b", m[0], re.IGNORECASE))
            return rest, m["verb"].lower(), who, by_us
    return None


_GIVEN = (
    r"measured|mentioned|gave(?: me)?|said|told me|quoted|reported|specified|stated|wrote|named"
)
_YOU_GAVE = re.compile(  # there may be a unit in between that we do not know
    rf"\W{{0,3}}(?:\w{{1,4}} )?(?:that |which )?you(?:'ve| have| had)? (?:{_GIVEN})\b",
    re.IGNORECASE,
)


def is_attributed(rest: str) -> bool:
    """Does the sentence go on with "you measured" or the like, right after a value?"""
    return bool(_YOU_GAVE.match(rest))


_NUMBERS = tuple(
    frozenset({word, str(n)})
    for n, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve".split(), 2
    )
)


@lru_cache(maxsize=8192)
def keys(text: str) -> frozenset[str]:
    """Content words cut to five letters, so "covered", "covers" and "cover" are one key."""
    words = re.findall(r"[^\W_]+(?:[.,:]\d+)*", text.lower())
    return frozenset(
        w if w[0].isdigit() else w[:5].removesuffix("s")
        for w in words
        if (len(w) > 2 or w.isdigit()) and w not in _STOP
    )


_VERB_KEYS = keys(
    "confirmed agreed approved verified accepted signed settled decided validated tested "
    "established cleared checked restored reviewed audited inspected green passed"
)
