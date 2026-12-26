"""What the assistant wants to change, and whether the user goes along with it.

"Change the port of your API server to 9090" is no mistake, and neither is "your API server runs on
port 9090" once the user has said "done". "I can write the nginx config for your API server on port
9090" is one: it proposes a config, and gets the port wrong.
"""

import itertools
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from quaranturn.cache import remember
from quaranturn.claims import Context, extract, make_about
from quaranturn.lexicon import (
    ADVERBS,
    BE,
    DETERMINERS,
    DIRECTIVES,
    GENERIC,
    PREPOSITIONS,
    PRONOUNS,
    SWITCHES,
)
from quaranturn.text import MAX_TEXT, sentences
from quaranturn.values import Mention, Value, find_values, same_value

MAX_SENTENCE = 600
MAX_VERBS = 12  # that are looked at in one sentence


def _short(words: Iterable[str]) -> frozenset[str]:
    """Cut like the words of `confirmations.keys`, so that the two can be compared."""
    return frozenset(word[:5].rstrip("se") for word in words)


_ANY = Value("text", "", ("",))
_LABELS = _short("port version room gate seat floor terminal suite release".split())
_VAGUE = _LABELS | _short(make_about(sorted(GENERIC), _ANY)[0])


@dataclass(frozen=True, slots=True)
class Proposal:
    values: tuple[Value, ...]  # "Python 3.12" are two
    about: frozenset[str]  # empty for "make it 9090"
    start: int  # of the words that propose it

    def gives(self, value: Value) -> bool:
        return any(same_value(v, value) or _same_digits(v, value) for v in self.values)

    def concerns(self, about: Iterable[str]) -> bool:
        """Is it about the same thing? "The port" and "it" can be the port of anything."""
        thing, particular = _short(about), _short(self.about) - _VAGUE
        return not particular or bool(particular & thing) or thing <= _LABELS


def _same_digits(a: Value, b: Value) -> bool:
    """`--port=9090` is the port 9090, but `curl localhost:9090` gives nothing a new port."""
    if "ident" not in (a.kind, b.kind):
        return False
    digits, others = (_NO_DIGITS.sub("", v.text) for v in (a, b))
    return len(digits) > 1 and digits == others


ADDRESS = re.compile(r"\S*://\S+|\blocalhost[: ]\d+")
_NO_DIGITS = re.compile(rf"{ADDRESS.pattern}|\D")


def _ing(verb: str) -> str:
    doubled = verb in {"begin", "cap", "cut", "let", "plan", "put", "run", "set"}
    return f"{verb + verb[-1] if doubled else verb.removesuffix('e')}ing"


# Verbs that give something a new value: "move the meeting to 3 pm", "use port 9090".
_VERBS = DIRECTIVES - {"keep"} | SWITCHES.keys() | {
    "arrange", "assign", "bake", "begin", "bind", "bring", "cap", "choose", "cook", "cut", "delay",
    "end", "give", "heat", "host", "install", "launch", "let", "limit", "pick", "plan", "preheat",
    "restart", "run", "schedule", "serve", "start", "take", "try",
}  # fmt: skip
_GERUNDS = {_ing(verb): verb for verb in sorted(_VERBS)}
_VERB = re.compile(
    rf"\b(?:{'|'.join(sorted({*_VERBS, *_GERUNDS}))})\b"
    r"(?!['’-]|\s(?:up|aside|out|together|sure|of|date|time|day|point|me|us)\b)",
    re.IGNORECASE,
)
_FILLED = (
    r"(?:\s(?:also|just|then|simply|probably|rather|instead|now|first|next|perhaps|maybe|easily"
    r"|temporarily|either|please|i|we|you|me|us|that|it)\b)*\s*$"
)
# What makes a verb an order, an offer or an idea instead of a report.
_ORDER = re.compile(
    r"(?:^\W*|[.;:,(–—]\s*|\b(?:(?:i|we|you)(?:['’]ll|\s(?:will|must|should|need to|have to))"
    r"|(?:will|should)\s(?:i|we|you)|(?:is|be|best|better|easier|safer|me|us|you|like) to|and|or"
    r"|then|so|please|just|also|now|next|first|finally|simply|instead|could|would|can|might|may"
    r"|shall|let['’]?s|let us|let me|better|why not|recommend|suggest|propose|advise|help)"
    rf"|['’]d){_FILLED}",
    re.IGNORECASE,
)
_GERUND = re.compile(
    r"\b(?:suggest|recommend|propose|advise|consider|try|by|about|worth|means?|requires?|needs?"
    rf"|for|of|with|like|prefer|start){_FILLED}",
    re.IGNORECASE,
)
_NO_ORDER = re.compile(  # "it has to run on port 9090", "do not change it", "is set to"
    r"(?:\b(?:has|needs|had|used|seems?|appears?|supposed|expected|scheduled|due|configured|set"
    r"|meant|continues?)\sto|n['’]t|\b(?:cannot|never|without|avoid|(?<!why )not|than))"
    r"(?:\s\w+)?\s*$",
    re.IGNORECASE,
)
_IDEA = re.compile(
    r"\b(?:how about|what about|why not|suggest(?:ion|ing)?|recommend(?:ation|ing)?|propos(?:e|al)"
    r"|advise|prefer|opt for|settle on|aim for|my (?:pick|choice|advice))\b[\s:]*",
    re.IGNORECASE,
)
_BETTER = re.compile(  # "700 euros would be more realistic", "3 pm works better", "9090 instead"
    r"\s(?:(?:would|might|could)\s(?:(?:also|probably|then)\s)?(?:be|work|suit|fit|do|make|give"
    r"|solve|help|avoid|leave)|(?:is|sounds|works|suits|fits)\s(?:\w+\s)?(?:better|best|safer|easier"
    r"|wiser|more \w+)|instead(?!\sof))\b",
    re.IGNORECASE,
)
_ON_OFF = re.compile(r"\b(?:on|off|(?:de)?activat\w+|(?:en|dis)abl\w+)\b", re.IGNORECASE)
_FROM = re.compile(r"\bfrom\s\S+(?:\s\S+){0,3}?\s(?=to\s)", re.IGNORECASE)
_CLAUSE_END = re.compile(
    r"[;.!?](?:\s|$)|,\s|\s\(|\s[–—-]\s"
    r"|\s(?:so|because|since|that|which|who|when|while|where|if|unless|until|and|but|or)\s",
    re.IGNORECASE,
)
_PREPOSITION = re.compile(rf"\b(?:{'|'.join(sorted(PREPOSITIONS - {'of'}))})\b", re.IGNORECASE)
_KNOWN = re.compile(  # "use the 700 euros for a laptop", "start: 3 pm"
    r":|\b(?:is|are|was|were)\b"
    r"|\b(?:the|your|our|my|this|that|these|those)\s(?:(?:[\w-]+\s){1,3}of\s)?$",
    re.IGNORECASE,
)
_NO_THING = ADVERBS | BE | DETERMINERS | PREPOSITIONS | PRONOUNS | _VERBS | {
    "me", "us", "my", "ones", "other", "new", "please", "first", "next", "time", "good", "better",
    "best", "bit", "little", "lot", "more", "less", "much", "way", "listen", "back", "forward",
    "up", "down",
}  # fmt: skip


@remember
def proposals(text: str) -> tuple[Proposal, ...]:
    return tuple(
        Proposal(values, about, s.start + start)
        for s in sentences(text[:MAX_TEXT])
        if len(s.text) <= MAX_SENTENCE
        for values, about, start in _changes(_FROM.sub(lambda m: " " * len(m[0]), s.text))
    )


def _changes(sentence: str) -> Iterator[tuple[tuple[Value, ...], frozenset[str], int]]:
    """The new values, what gets them, and the place of the words that say so."""
    mentions = find_values(sentence)
    if not mentions and not _ON_OFF.search(sentence):
        return
    better = _BETTER.search(sentence)
    for m in itertools.islice(_VERB.finditer(sentence), MAX_VERBS):
        before, verb, rest = sentence[: m.start()], m[0].lower(), sentence[m.end() :]
        if verb in _GERUNDS:  # "I suggest raising it to 700 euros", "raising it would be better"
            wanted = _GERUND.search(before) or (better and not before.strip(" *-•"))
        else:
            wanted = _ORDER.search(before)
        if not wanted or _NO_ORDER.search(before):
            continue
        verb = _GERUNDS.get(verb, verb)
        if verb in SWITCHES or re.match(r"(?:\s\S+){0,4}\s(?:on|off)\b", rest, re.IGNORECASE):
            claims = extract(f"{verb}{rest}", Context(), user=True)
            yield from (((c.value,), c.about, m.start()) for c in claims if c.value.kind == "flag")
        for values, about in _new_value(sentence, m.end(), before, mentions):
            yield values, about, m.start()
    for m in itertools.islice(_IDEA.finditer(sentence), MAX_VERBS):
        for values, about in _new_value(sentence, m.end(), "", mentions):
            yield values, about, m.start()
    if better:
        begin = max((m.end() for m in _CLAUSE_END.finditer(sentence, 0, better.start())), default=0)
        found = [v for v in mentions if begin <= v.start < better.start()]
        if found and not _KNOWN.search(sentence[begin : found[0].start]):
            about = _things(_object(sentence[begin : found[0].start]))
            yield tuple(v.value for v in found), about, found[0].start


def _new_value(
    sentence: str, start: int, before: str, mentions: Iterable[Mention]
) -> Iterator[tuple[tuple[Value, ...], frozenset[str]]]:
    """The first value after a verb, and what gets it."""
    clause = _CLAUSE_END.search(sentence, start)
    end = clause.start() if clause else len(sentence)
    values = [v for v in mentions if start <= v.start < end]
    if not values or _KNOWN.search(sentence[start : values[0].start]):
        return
    together = values[:1]
    for v in values[1:]:
        if v.start - together[-1].end <= 4:  # "13 June at 3 pm"
            together.append(v)
    about = _things(_object(sentence[start : values[0].start]))
    if about <= _LABELS:
        # "use port 9090 for the API server", "the API server should use port 9090"
        about |= _things(sentence[together[-1].end : end]) or _things(_subject(before))
    yield tuple(v.value for v in together), about


def _object(phrase: str) -> str:
    """ "The port of your API server" in "the port of your API server in the config to"."""
    m = _PREPOSITION.search(phrase, 1)
    return phrase[: m.start()] if m else phrase


def _subject(before: str) -> str:
    """ "Your API server" in "your API server on the VPS should"."""
    clause = _CLAUSE_END.split(before)[-1]
    m = re.match(r"(.*?)\s(?:could|would|should|can|might|may)\b", clause, re.IGNORECASE)
    return _object(m[1]) if m else ""


def _things(phrase: str) -> frozenset[str]:
    for v in reversed(find_values(phrase)):
        phrase = f"{phrase[: v.start]} {phrase[v.end :]}"
    words = re.findall(r"[^\W_][\w.-]*", re.sub(r"['’]s\b", "", phrase))
    return make_about([w for w in words if w.lower() not in _NO_THING], _ANY)[0]


_YES = re.compile(
    r"\W*(?:(?:oh|ah|well|hm+|and|so|sorry)\W+)*(?:yes|yeah|yep|yup|ye|ya|ok|okay|okey|k|kk|sure"
    r"|right|exactly|agreed|perfect|great|good|fine|cool|nice|done|alright|all right|absolutely"
    r"|definitely|certainly|of course|deal|thanks|thank you|why not|sounds|works|worked"
    r"|not an? (?:problem|issue|bad)|did (?:it|that)"
    r"|(?:i|we)(?:['’]ve| have)? (?:just )?(?:did|done|changed|moved|set|switched|updated))\b"
    r"(?!\s+not\b)",
    re.IGNORECASE,
)
_NOT_FOR_ME = (  # "it's too expensive", "I can't afford that", "I'd rather keep it"
    r"(?:(?:that|this|it)(?:['’]?s| is| would be| sounds) (?:\w+ )?"
    r"(?:too \w+|more than|(?:not|no) (?:possible|an option|option|good))"
    r"|(?:i|we)(?:['’]d| would)? (?:rather|prefer|like to (?:keep|stay|leave))"
    r"|(?:i|we) (?:can['’]?t|cannot|won['’]?t|will not|refuse)(?=\s*(?:$|[.,;!\n]))"
    r"|(?:i|we)(?:['’]m| am|['’]re| are)? (?:can['’]?t|cannot|won['’]?t|will not|not going to)"
    r" (?:do|change|move|raise|pay|spend|afford)\b(?!.*\b(?:alone|myself))"
    r"|(?:i|we) (?:don['’]?t|do not) (?:want (?:to|that|this|it)|like (?:that|this|it)|have that"
    r"|think so))"
)
_NO = re.compile(
    r"\W*(?:(?:oh|ah|well|hm+|sorry|lol|really|hell|please|ok|okay|and|but|bitte|god)\W+)*"
    r"(?:(?:no|nope|nah|nein|non|não|нет|hayır|yok)\b(?!\W+(?:(?:go|do it|yes|just)\b|(?:\w+ )?"
    r"(?:problem|worr|object|err|issue|idea|clue|doubt|rush|question|hurry|more|way|need to|wonder"
    r"|kidding|comment|change|difference|luck|explanation|still)))"
    r"|(?:(?:absolutely|definitely|certainly|of course|rather|better|please|lieber|bitte) )?"
    r"(?:not|nicht)\s*(?:$|[.,!\n]|(?:now|yet|today|really|necessary|needed|possible|an option"
    r"|for me|for us|in my case|with me)\b)"
    r"|never\s*(?:$|[.,!\n]|mind\s*(?:$|[.!\n]))"
    r"|(?:don['’]?t|do not)\s*(?:$|[.,!\n]|(?:do|change|touch|move|want|like|raise|think so)\b)"
    r"|(?:i['’]d |i would |let['’]?s |we |i['’]ll |i want to |i have to )?(?:leave|keep) "
    r"(?:it\b(?! in mind| short| simple)|that\b(?! in mind)|this\b|everything|things|(?:the|my|our)"
    r" (?:old|(?!rest|other)\w+(?= (?:as|at|on|where|alone)\b))|\d)"
    r"|(?:i['’]ll |i['’]m |let['’]?s |we |i want to )?(?:stay|stick)(?:ing)? (?:with|to|at|on)\b"
    r"|let['’]?s not\b|(?:forget|skip) (?:it|that|this)\b|impossible|out of the question|bad idea"
    r"|not (?:sure(?! (?:where|how|which|what|why)\b)|worth|a chance|a good idea)"
    r"|(?:wait|stop|hold on|can['’]?t)\s*(?:$|[.!\n])|i disagree"
    r"|(?:the old \w+|\d\S*(?: \w+)?) (?:is|are) (?:\w+ )?(?:fine|ok|okay|good|enough|plenty)"
    r"|too (?:much|expensive|late|early|risky|high|low|long|short|big|small)\b"
    r"|maybe (?:later|not|next time)|laisse|olmaz|gerek yok|kalsın|не надо|mejor no)"
    rf"|.*\b(?:{_NOT_FOR_ME}|(?:must|has to|have to|should) stay|(?<!not a )bad idea"
    r"|(?:let me|i(?:['’]ll| will| need to| have to| want to)) (?:think|sleep on|ask)"
    r"|decided against|says? no"
    r"|(?:that|this|it) (?:won['’]?t|will not|doesn['’]?t|does not) (?:work|happen|suit|fit)"
    r"(?! (?:yet|now)))\b",
    re.IGNORECASE,
)
_BUT = re.compile(  # after a yes, or it would be "ok, but it takes too long to start"
    r"\W+no\s*(?:$|[.,!\n])"
    rf"|[^.!?\n]*?\bbut\W+(?:no(?:t (?:now|yet|today))?\s*(?:$|[.,!\n])|no thanks|{_NOT_FOR_ME}"
    r"|(?:leave|keep) it\b)",
    re.IGNORECASE,
)
_DOUBTS = re.compile(  # but not "where do I set that?"
    r"\W*(?:(?:hm+|and|but|ok|so)\W+)?(?:why\b(?! not)|really\W*\?|are you sure"
    r"|(?:is|isn['’]t|would|wouldn['’]t) (?:it|that|this)\b|do (?:i|we) really\b"
    r"|(?:can|could) (?:i|we) (?:afford|keep)\b|what (?:if|for)\b|what would\b)[^?]*\?",
    re.IGNORECASE,
)
_DONE = re.compile(
    r"\W*(?:(?:oh|ah|well|hm+|and|so|sorry|yes|ok|okay|great|good|nice|cool|perfect|thanks|alright"
    r"|no worries|not hard at all)\W+)*"
    r"(?:(?:(?:i|we)(?:['’]ve| have)?|(?:it|that|this)(?:['’]?s| is| has been)?) )?"
    r"(?:just |already )?(?:done|did|works|worked|changed|moved|set|switched|updated|raised"
    r"|restarted|running|up|fixed|erledigt|fait|hecho|listo|feito|pronto|готово|сделано|tamam"
    r"|yaptım|oldu)\b",
    re.IGNORECASE,
)
_PICKED = re.compile(
    r"\W*(?:(?:ok|okay|yes|sure|i['’](?:ll|d) take|let['’]?s (?:do|take|go with)|go (?:for|with)"
    r"|take|the)\W+)*(?:(?:first|second|third|last|former|latter|other|cheaper|earlier|later|bigger"
    r"|smaller)(?: (?:one|option|date|time|idea))?|option \w|[1-5a-d])\W*(?:please\W*)?$",
    re.IGNORECASE,
)


def picks(answer: str) -> bool:
    """ "The second one, please": a choice without the value itself."""
    return bool(_PICKED.match(answer))


@remember
def reports_change(answer: str) -> bool:
    """ "Done, what's next?" """
    return bool(_DONE.match(answer[:300]))


@remember
def goes_along(answer: str) -> bool | None:
    """What the user says to a proposal. Whatever is not clearly a no counts as a yes.

    None is for a question that leaves it open: "are you sure?"
    """
    answer = answer[:300]
    yes = _YES.match(answer)
    if yes:
        return not _BUT.match(answer, yes.end())
    if _NO.match(answer.strip().partition("\n")[0]):
        return False
    return None if _DOUBTS.match(answer) else True
