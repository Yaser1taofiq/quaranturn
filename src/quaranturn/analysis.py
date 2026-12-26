"""Decides which statements of the assistant should not be trusted.

The whole decision is a function of the conversation: nothing here reads a clock, a database or an
earlier decision. The same messages always give the same findings.
"""

import itertools
import json
import re
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache

from quaranturn import events, work
from quaranturn.cache import remember
from quaranturn.claims import Claim, Context, Mood, extract, make_about, stem
from quaranturn.confirmations import (
    Spoken,
    assents,
    is_attributed,
    is_draft,
    keys,
    reports_own_check,
    unconfirmed,
)
from quaranturn.lexicon import (
    DETERMINERS,
    ENVIRONMENTS,
    GENERIC,
    MONTHS,
    PREPOSITIONS,
    PRONOUNS,
    STATES,
    WEEKDAYS,
)
from quaranturn.proposals import ADDRESS, goes_along, picks, proposals, reports_change
from quaranturn.structured import read_data, strip_log_prefix, table_row
from quaranturn.text import MAX_TEXT, lower, pieces, segments, sentences
from quaranturn.types import SAID, Finding, Gone, Message, Origin, Review, Statement, Verdict
from quaranturn.values import Value, find_ports, find_values, same_value
from quaranturn.wording import (
    Number,
    Numbers,
    amounts,
    is_asked,
    is_calculated,
    is_named,
    is_quoted,
    is_rounded,
    mentioned,
    numbers,
    without_denied,
)

MAX_TYPED = 1500  # a longer user message is probably a pasted document
MAX_ANSWER = 60  # "make it half past eight", while a longer message has numbers in it anyway
MAX_CONFLICTS = 2  # more in one reply means that it was asked to rework the whole list

# "kubectl get deploy -n staging": the output is about staging, even if it doesn't say so.
_ENVIRONMENT = re.compile(r"\b(prod(?:uction)?|staging|stg|development)\b", re.IGNORECASE)
_SUGGESTED = re.compile(
    r"\b(?:suggest\w*|recommend\w*|optional|example|proposed|ideal|target|goal|planned|instead)\b",
    re.IGNORECASE,
)


@remember
def read(text: str, origin: Origin, source: str = "") -> tuple[Statement, ...]:
    """Extract every statement from one text. Pure, so repeated history costs nothing."""
    found: list[Statement] = []
    if origin is Origin.EVIDENCE and _is_listing(text, source):
        return ()
    if origin is Origin.EVIDENCE:
        facts, prose = read_data(text[:MAX_TEXT], source)
        found += [Statement(claim, fact, origin) for fact, claim in facts]
        context = Context()
        for line in prose.splitlines()[:2000]:
            line = strip_log_prefix(line.strip())
            if 8 <= len(line) <= 400:
                found += [Statement(c, line, origin) for c in extract(line, context, user=False)]
        return tuple(_unique(found))

    context = Context()
    trusted = origin is not Origin.MODEL
    for segment in segments(text, quotes=not trusted):
        context.topic, context.heading = topic_words(segment.topic), topic_words(segment.heading)
        stated: list[tuple[str, Claim]] = []
        if segment.kind == "code":
            stated = read_data(segment.text)[0]
        elif segment.kind == "row":
            if trusted or not _SUGGESTED.search(segment.text):
                rows = table_row(list(segment.header), list(segment.cells))
                stated = [(segment.text, replace(claim, firm=trusted)) for _, claim in rows]
        else:
            claims = extract(segment.text, context, user=trusted)
            stated = [(segment.text, claim) for claim in claims]
        in_code = segment.kind == "code"
        found += [
            Statement(claim, said, origin, start=segment.start, end=segment.end, code=in_code)
            for said, claim in stated
        ]
    return tuple(_unique(found))


_NUMBERED = re.compile(r"^[ \t]*+(\d{1,6})\s", re.MULTILINE)
_FOUND = re.compile(r"^[ \t]*+\d{1,6}[:|-](?!\d)", re.MULTILINE)  # by `grep -n`
_SETTINGS = re.compile(r"\.(?:ya?ml|toml|ini|cfg|conf|env|json|properties)\b", re.IGNORECASE)


def _is_listing(text: str, source: str) -> bool:
    """Program code with line numbers in front, as editors and `cat -n` show it to a model."""
    text = text[:MAX_TEXT]
    numbers = [int(n) for n in _NUMBERED.findall(text)]
    in_order = sum(b - a == 1 for a, b in itertools.pairwise(numbers))
    lines = text.count("\n") + 1
    numbered = lines > 3 and 2 * max(in_order + 1, len(_FOUND.findall(text))) > lines
    return numbered and not _SETTINGS.search(source)


def read_fact(text: str, origin: Origin) -> list[Statement]:
    """Like `read`, plus the sentences in which nothing but a number is clear."""
    found = [*read(text, origin)]
    for n in numbers(text):
        if n.loose or (origin is Origin.USER and is_asked(n)):
            continue
        if not any(s.start < n.end and n.start < s.end for s in found):
            claim = Claim(n.near, _value_at(n), bare=True)
            found.append(Statement(claim, n.sentence, origin, start=n.start, end=n.end))
    return found


def _unique(statements: Iterable[Statement]) -> list[Statement]:
    seen: dict[tuple[object, ...], Statement] = {}
    for s in statements:
        c = s.claim
        seen.setdefault(
            (c.about, c.scope, c.value.kind, c.value.key, c.negated, c.mood, s.start), s
        )
    return list(seen.values())


_TOPIC_OF = re.compile(
    r"\b(?:for|of|about)\s+(?:the|your|our|my|a)?\s*([\w .'-]{2,40})$", re.IGNORECASE
)
_TOPIC_NOISE = frozenset(
    "summary overview setup setting configuration config detail information info spec current step "
    "example note plan option result change next what how quick final here fact thing key".split()
)


@lru_cache(maxsize=1024)
def _topic_words(topic: str) -> tuple[str, ...]:
    topic = re.sub(r"^\W*(?:\d+[.):]|step \d+[:.]?)\s*", "", topic, flags=re.IGNORECASE).strip(
        " :*"
    )
    named = _TOPIC_OF.search(topic)
    if named:
        topic = named[1]
    words = [w for w in re.findall(r"[\w'-]+", topic) if stem(w) not in _TOPIC_NOISE]
    words = [w for w in words if w.lower() not in DETERMINERS | PREPOSITIONS | PRONOUNS]
    return tuple(words) if len(words) <= 3 else ()


def topic_words(topic: str) -> list[str]:
    return list(_topic_words(topic)) if topic else []


_GENERIC = make_about(sorted(GENERIC), Value("text", "", ("",)))[0]


def relation(a: Claim, m: Claim) -> int:
    """How surely two claims are about the same thing: 2 same, 1 if nothing else fits, 0 no."""
    if a.value.kind == "name" and m.value.kind == "name":
        if a.value.family != m.value.family:
            return 0
        if not a.about and not m.about:
            return 2
    if not _scopes_agree(a, m):
        return 0
    if not a.about or not m.about:
        named = a.value.kind == m.value.kind == "name"
        return 2 if named and (a.about | m.about) <= _GENERIC else 1 if named and not m.about else 0
    different = a.about ^ m.about
    if not different:
        return 1 if m.vague else 2
    shared = a.about & m.about
    if shared and different <= _GENERIC:
        return 2 if shared - _GENERIC else 0
    missing = a.about - m.about - _GENERIC
    if m.about < a.about and any(missing <= words <= a.about for words in m.under):
        return 2  # "## db-reporting-01", then "the data directory is 58 GB"
    if m.about < a.about and shared - _GENERIC:
        counted = a.value.kind == m.value.kind == "number" and "port" not in shared
        return 0 if counted and len(m.about) == 1 else 1  # "lines" is not "duplicate lines"
    return 0


_ENVIRONMENTS = frozenset(ENVIRONMENTS.values())


def _scopes_agree(a: Claim, m: Claim) -> bool:
    if a.scope - _ENVIRONMENTS != m.scope - _ENVIRONMENTS:
        return False
    x, y = a.scope & _ENVIRONMENTS, m.scope & _ENVIRONMENTS
    return not x or not y or bool(x & y)


def agrees(a: Claim, m: Claim) -> bool | None:
    """Do two claims about the same thing agree? None if the values cannot be compared."""
    same = same_value(a.value, m.value)
    if same is None:
        return None
    if a.negated == m.negated:
        return True if same else (None if a.negated else False)
    return False if same else None


_COMPOSED = make_about(
    ["title", "headline", "subject", "caption", "slogan", "tagline"], Value("text", "", ("",))
)[0]
_LABELS = make_about(
    "name title method file variable function class object item step section chapter page table "
    "column string form sheet block user type kind value example answer question result part list "
    "text word line message score point win mark package instance language content source key id "
    "url link image field label category status description version".split(),
    Value("text", "", ("",)),
)[0]
# Fields that describe one call or one record, not the state of something.
_PER_CALL = make_about(
    "path file line url query command exit code duration time timestamp id date created updated "
    "location count total page offset limit message text".split(),
    Value("text", "", ("",)),
)[0]


# Tools that put a question to the user: ask_user, request_approval, human_input.
_ASKS_USER = re.compile(r"ask|user|human|confirm|approv|question|feedback", re.IGNORECASE)

_TOOLS = (Origin.EVIDENCE, Origin.OUTSIDE)
_ASKED = (Origin.USER, Origin.EVIDENCE, Origin.SYSTEM)
_ANYTHING = frozenset({"ident", "path", "url", "text", "number", "version"})


class _Authority:
    """What the user, the system prompt and the tools have said, indexed by word."""

    def __init__(self, messages: Sequence[Message]) -> None:
        self._messages = messages
        self.statements: list[Statement] = []
        # (old, new, number of statements at that time)
        self._replaced: list[tuple[Statement, Statement, int]] = []
        self._by_word: dict[str, list[int]] = {}
        self._current: dict[tuple[object, ...], Statement] = {}
        self._unclear: set[tuple[object, ...]] = set()

    def add(self, statement: Statement) -> None:
        index = len(self.statements)
        self.statements.append(statement)
        claim = statement.claim
        for word in claim.about or {f"family:{claim.value.family}"}:
            self._by_word.setdefault(word, []).append(index)
        if claim.value.kind == "name" and claim.about:
            self._by_word.setdefault(f"family:{claim.value.family}", []).append(index)
        self._supersede(statement)

    def _supersede(self, s: Statement) -> None:
        """Note which earlier value `s` replaces, if any."""
        c = s.claim
        if s.origin is Origin.USER and c.mood is not Mood.REQUEST:
            return  # people mention many things; only their explicit changes replace a fact
        if c.mood in (Mood.PAST, Mood.TENTATIVE) or c.negated or c.vague or c.about <= _PER_CALL:
            return
        key = (c.about, c.scope, c.value.kind)
        old = self._current.get(key)
        if old and old.message > s.message:
            return  # pinned later
        self._current[key] = s
        if old is None or key in self._unclear or not self._same_source(old, s):
            return
        if old.message == s.message:
            if old.claim.value.key != c.value.key:  # two invoices, one "due" column
                self._unclear.add(key)
        elif agrees(old.claim, c) is False and _distinctive(old.claim.value):
            here = itertools.takewhile(lambda x: x.message == s.message, reversed(self.statements))
            if not any(same_value(x.claim.value, old.claim.value) for x in here):
                self._replaced.append((old, s, len(self.statements)))

    def outdated(self, values: Sequence[Value]) -> Iterator[tuple[Statement, Statement]]:
        """Statements with one of these values that were replaced, and what replaced them."""
        for old, new, at in self._replaced:
            if not any(same_value(v, old.claim.value) for v in values):
                continue
            c, since = new.claim, self.statements[at:]
            if (c.about, c.scope, c.value.kind) in self._unclear:
                continue
            if any(same_value(old.claim.value, s.claim.value) for s in since):
                continue  # a value that turned up again is not outdated after all
            yield old, next((s for s in reversed(since) if _again(c, s.claim)), new)

    def _same_source(self, old: Statement, new: Statement) -> bool:
        """Two commands can print different things as "total", but not as "appointment"."""
        if not old.origin is new.origin is Origin.EVIDENCE or old.message < 0:
            return True
        a, b = self._messages[old.message].source, self._messages[new.message].source
        if new.claim.value.kind in _ANYTHING:
            return a == b
        return a == b or not _asks_the_same(a.split(), b.split())

    def about(self, claim: Claim) -> list[tuple[int, Statement]]:
        words = set(claim.about)
        if claim.value.kind == "name":
            words.add(f"family:{claim.value.family}")
        hits = sorted({i for word in words for i in self._by_word.get(word, ())})
        found = []
        for i in hits:
            statement = self.statements[i]
            strength = relation(statement.claim, claim)
            if strength and same_value(statement.claim.value, claim.value) is not None:
                found.append((strength, statement))
        return found


def _again(a: Claim, b: Claim) -> bool:
    return (a.about, a.scope) == (b.about, b.scope) and bool(same_value(a.value, b.value))


def _asks_the_same(a: Sequence[str], b: Sequence[str]) -> bool:
    """Free space on host alpha, free space on host beta: one question about two things."""
    return len(a) == len(b) and a[:1] == b[:1]


def review(
    messages: Sequence[Message],
    *,
    gone: Gone | None = None,
    pinned: Sequence[tuple[str, int]] = (),
    ignore: Container[str] = (),
) -> Review:
    """Check every statement of the assistant against the rest of the conversation.

    `gone` is given if the beginning is missing. `pinned` are facts the user has added from outside,
    each with the last message that was there at the time, or -1. `ignore` holds the ids of findings
    the user has rejected.
    """
    located = [_locate(i, message) for i, message in enumerate(messages)]

    earlier, later = _Authority(messages), _Authority(messages)
    numbers_given = Numbers()
    for s in gone.facts if gone else ():
        numbers_given.add(s.text, -1, s.origin)
        if not s.claim.bare:
            earlier.add(replace(s, message=-1))
    for text, last in pinned:
        numbers_given.add(text, last, Origin.USER)
        for s in read(text, Origin.USER):
            earlier.add(replace(s, message=last))
    for i, message in enumerate(messages):
        if message.origin is not Origin.MODEL:
            for s in located[i]:
                later.add(s)

    findings: list[Finding] = []
    slips: set[tuple[int, int, int]] = set()  # message, part and start of the sentence
    mistakes: dict[object, Finding] = {}  # contradicted statements nobody has taken up since
    announced: list[Statement] = []
    spoken = [
        Spoken(
            trusted=m.origin is not Origin.MODEL,
            text="\n".join(m.texts),
            outside=m.origin is Origin.OUTSIDE,
            answers=m.origin is Origin.USER or bool(_ASKS_USER.search(m.source.partition(" ")[0])),
        )
        for m in messages
    ]
    added = [Spoken(trusted=True, text=text, outside=False, answers=True) for text, _ in pinned]
    worked, wanted, failure = False, bool(gone), ""
    used: dict[str, int] = {}  # numbers of the assistant that nothing spoke against, and where
    for i, message in enumerate(messages):
        worked = worked or bool(message.calls or message.source or message.origin in _TOOLS)
        wanted = wanted or (message.origin is Origin.USER and work.is_wanted(message.texts))
        if message.origin is not Origin.MODEL:
            for s in located[i]:
                earlier.add(s)
            for text in message.texts:
                numbers_given.add(text, i, message.origin)
            if message.origin is Origin.EVIDENCE:
                failure = work.failing_tests(message.texts, failure, message.source)
            for key in [k for k, f in mistakes.items() if _brings_up(message, f.wrong)]:
                del mistakes[key]
            continue
        conflicts = [
            f for s in located[i] if (f := _judge(s, earlier, later, announced, messages, slips))
        ]
        conflicts = [
            f for f in conflicts if _is_slip(f, conflicts) and not _came_up(f, gone, pinned)
        ]
        flagged = {(f.part, f.start) for f in conflicts}
        outdated = _outdated(i, message, earlier, messages)
        conflicts += [f for f in outdated if (f.part, f.start) not in flagged]
        request = _request(messages[:i])
        unseen: list[Finding] = []
        if not is_draft(request):
            unseen += _made_up(i, message, [*added, *spoken[:i]], worked)
        if not is_draft(request, reworded=True):
            unseen += _undone(i, message, worked or not wanted, failure)
        if gone:  # it may have been confirmed or done there
            unseen = [f for f in unseen if f.verdict is Verdict.CONTRADICTION or f.id in gone.found]
        conflicts += unseen
        conflicts += _mismatched(i, message, messages)
        flagged = {(f.part, f.start) for f in conflicts}
        reworded = _reworded(i, message, numbers_given, messages, flagged, used)
        conflicts += [f for f in reworded if not _came_up(f, gone, pinned)]
        conflicts = _once(f for f in conflicts if f.id not in ignore)
        for f in conflicts:
            if f.statement and f.against and f.wrong:
                key = (f.statement.claim.about, f.wrong.kind, f.wrong.key)
                between = messages[f.against.message + 1 : i]
                if key not in mistakes and not any(_brings_up(m, f.wrong) for m in between):
                    mistakes[key] = f
        flagged = {(f.part, f.start) for f in conflicts}
        repeated = _repeated(i, message, list(mistakes.values()), flagged, messages)
        findings += conflicts + [f for f in repeated if f.id not in ignore]
        announced += [s for s in located[i] if s.claim.mood is Mood.CHANGE]
        flagged |= {(f.part, f.start) for f in repeated}
        slips |= {(i, part, start) for part, start in flagged}
        for part, text in enumerate(message.texts):
            used |= {n.digits: i for n in numbers(text) if (part, n.start) not in flagged}
        for text in message.texts:
            numbers_given.add_proposals(text)
    facts = [s for here in located for s in here if s.origin is not Origin.MODEL]
    for i, message in enumerate(messages):
        if message.origin is Origin.USER and sum(map(len, message.texts)) <= MAX_TYPED:
            for part, text in enumerate(message.texts):
                facts += [
                    replace(s, message=i, part=part)
                    for s in read_fact(text, message.origin)
                    if s.claim.bare
                ]
    wrong: dict[int, list[Finding]] = {}
    for f in findings:
        wrong.setdefault(f.message, []).append(f)
    used_in = [_numbers_in(message, wrong.get(i, [])) for i, message in enumerate(messages)]
    return Review(tuple(findings), tuple(facts), tuple(used_in))


def _numbers_in(message: Message, wrong: Sequence[Finding]) -> frozenset[str]:
    if message.origin is Origin.USER:
        texts = [without_denied(text) for text in message.texts]
    elif message.origin is Origin.MODEL:
        texts = [*message.texts]
        for f in sorted(wrong, key=lambda f: f.start, reverse=True):
            texts[f.part] = f"{texts[f.part][: f.start]} {texts[f.part][f.end :]}"
        texts += [call for call in message.calls if _CHANGING.search(call)]
    else:
        return frozenset()
    return frozenset[str]().union(*map(mentioned, texts))


def _came_up(finding: Finding, gone: Gone | None, pinned: Sequence[tuple[str, int]]) -> bool:
    """Has the value been pinned since, or was it used in the part that is gone?"""
    if not finding.wrong or not finding.against:
        return False
    since = finding.against.message
    if any(last >= since and _is_given(finding.wrong, text) for text, last in pinned):
        return True
    digits = {n.digits for n in numbers(finding.wrong.text)}
    return bool(gone and since < 0 and digits and digits <= gone.numbers)


def _request(messages: Sequence[Message]) -> str:
    """The typed part of what the user asked for last. What they paste stands in the middle."""
    last = next((m for m in reversed(messages) if m.origin is Origin.USER), None)
    text = "\n".join(last.texts) if last else ""
    return text if len(text) <= 500 else f"{text[:300]}\n{text[-200:]}"


def _once(findings: Iterable[Finding]) -> list[Finding]:
    """One finding per sentence and reason, even if two of its values are off."""
    seen: dict[tuple[int, int, str], Finding] = {}
    for f in findings:
        seen.setdefault((f.part, f.start, f.reason), f)
    return list(seen.values())


def _is_slip(finding: Finding, conflicts: Sequence[Finding]) -> bool:
    assert finding.statement and finding.against
    if finding.statement.claim.firm:
        return True
    source = finding.against.message
    return (
        sum(f.against is not None and f.against.message == source for f in conflicts)
        <= MAX_CONFLICTS
    )


def _locate(index: int, message: Message) -> list[Statement]:
    if message.origin is Origin.OUTSIDE:
        return []
    scope = {ENVIRONMENTS[m.lower()] for m in _ENVIRONMENT.findall(message.source)}
    found = []
    document = message.origin is Origin.USER and sum(map(len, message.texts)) > MAX_TYPED
    for part, text in enumerate(message.texts):
        for s in read(text, message.origin, message.source[:2000]):
            claim = s.claim
            if len(scope) == 1 and not claim.scope & _ENVIRONMENTS:
                claim = replace(claim, scope=claim.scope | scope)
            if document and claim.firm:
                claim = replace(claim, firm=False)  # pasted, not typed: it speaks of its own world
            found.append(replace(s, claim=claim, message=index, part=part))
    if message.origin is not Origin.MODEL:
        return found
    # "Calories: 300" under each of five meals describes the meals, not one fact five times.
    values: dict[tuple[object, ...], set[object]] = {}
    for s in found:
        values.setdefault((s.claim.about, s.claim.scope, s.claim.value.kind), set()).add(
            s.claim.value.key
        )
    return [
        s for s in found
        if s.claim.firm or len(values[s.claim.about, s.claim.scope, s.claim.value.kind]) == 1
    ]  # fmt: skip


def _judge(
    s: Statement, earlier: _Authority, later: _Authority, announced: list[Statement],
    messages: Sequence[Message], slips: Container[tuple[int, int, int]],
) -> Finding | None:  # fmt: skip
    claim = s.claim
    if claim.mood in (Mood.PAST, Mood.REQUEST) or s.code:
        return None
    if claim.negated and _CANNOT.search(s.text):
        return None  # "you can't use records in Java 11" does not deny that they have Java 11
    known = [
        (k, a) for k, a in earlier.about(claim) if a.claim.mood not in (Mood.PAST, Mood.TENTATIVE)
    ]
    if claim.mood is Mood.CHANGE:
        known = [(k, a) for k, a in known if a.claim.mood is Mood.REQUEST]
    against = _conflicting(claim, known)
    if against is None or not _comparable(claim, against):
        return None
    if is_quoted(s.text, max(s.text.find(claim.value.text), 0)):
        return None
    if _is_another_case(s.text, against.text, claim.value):
        return None
    if _is_advice(s.text[: _place(0, s.text, claim.value)], against.text):
        return None
    if any(agrees(a.claim, claim) for _, a in later.about(claim) if a.message > s.message):
        return None
    if any(relation(a.claim, claim) and agrees(a.claim, claim) and a.message > against.message
           for a in announced):  # fmt: skip
        return None
    if _states(_NOT_THIS.sub("", against.text), claim.value):
        return None  # "the area is 0.74% (the total area is 100%)" has both
    others = [m.value for m in find_values(s.text) if m.value.kind == claim.value.kind]
    if any(
        _uses(m, other)
        for other in others
        if not same_value(other, claim.value)
        for m in messages[against.message + 1 : s.message]
    ):
        return None  # "it weighs 5.2 kg now, and the limit is 10 kg"
    rate, other = _rate(s.text, claim.value), _rate(against.text, against.claim.value)
    if rate and rate != other:
        return None  # 900 euros a month, 10,800 euros a year
    if _disputes(messages[s.message].texts[s.part], s.text, against.claim.value):
        return None
    done = _enacted(claim.value, messages, against.message, s.message)
    if done or (done is None and _is_explained(s, against, messages, slips)):
        return None
    return Finding(
        Verdict.CONTRADICTION, s.message, s.part, s.start, s.end, s.text,
        f"{SAID[against.origin]}: {against.text}", s, against,
        claim.value, against.claim.value, against.origin,
    )  # fmt: skip


_ADVISES = re.compile(  # right in front of the value, but not "this should run on Python 2.7"
    r"\b(?:(?:should|ought to|(?:better|best|easier|easiest) to) (?:be|have|keep|take|use|get)\b"
    r"|(?:(?:i|you|we)['’]d|would) \w+|most \w+s\b|usually\b)(?: \S+){0,4}\s*$"
    r"|\b(?:needs?|requires?)(?: (?:to (?:be|have)|about|around|at least|an?))*\s*$"
    r"|\b(?:an?|ones?|another|other)(?: \w+){0,2} (?:that|which)(?:['’]s| is| are| has| have)"
    r"(?: \w+){0,2}\s*$",
    re.IGNORECASE,
)


_NEEDS = re.compile(r"\b(?:should|ought to|needs?|requires?|must|ha(?:ve|s) to)\b", re.IGNORECASE)


def _is_advice(before: str, known: str) -> bool:
    """ "You should keep the logs for" 30 days: that is no mistake about the 7 days of now."""
    return bool(_ADVISES.search(before)) and not _NEEDS.search(known)


_CANNOT = re.compile(
    r"\b(?:can(?:['’]t|not| not)|doesn['’]t support|does not support)\b", re.IGNORECASE
)
_NOT_THIS = re.compile(  # "it's 8123, not 8080", but "it doesn't open until 10:00" gives the 10:00
    r"(?<!why )\b(?:not|no longer|nicht|pas|não|non|не)\s+[$€£₺]?\d[\d.,:]*|\d[\d.,:]*\s+değil\b",
    re.IGNORECASE,
)
_PLACE = re.compile(r"\b(?:in|at|from|near) ((?-i:[A-Z][\w'-]+)(?: (?-i:[A-Z][\w'-]+))*)", re.I)


def _is_another_case(sentence: str, known: str, value: Value) -> bool:
    """15:00 in Berlin is 9:00 in New York, and on Sunday the pool may close earlier."""
    here, there = _places(sentence), _places(known)
    if here and there and not here & there:
        return True
    on = _FRONTED.match(sentence)
    return bool(on and value.kind in ("time", "flag") and lower(on[1]) not in lower(known))


def _places(sentence: str) -> set[str]:
    names = {m[1].lower() for m in _PLACE.finditer(sentence)}
    return {n for n in names if not find_values(n)}


_FRONTED = re.compile(
    r"\W*(?:on|in|at|during|every)\s(?:the\s)?(" + "|".join([*WEEKDAYS, *MONTHS])
    + r"|weekends?|summer|winter|spring|autumn|holidays?|night)s?\b", re.I,
)  # fmt: skip


def _is_explained(
    s: Statement, against: Statement, messages: Sequence[Message],
    slips: Container[tuple[int, int, int]],
) -> bool:  # fmt: skip
    """Did somebody change the value since, or does it follow from other numbers?"""
    value, place = s.claim.value, (s.part, _place(s.start, s.text, s.claim.value))
    if _is_new(value, s.claim.about, messages, against.message, s.message, place):
        return True
    if _taken_up(value, s.text, messages, against.message, s.message, slips):
        return True
    given = [m for m in messages[max(against.message, 0) : s.message] if m.origin in _ASKED]
    return _is_calculated(s.text, value, against.claim.value, given)


_AMOUNT = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|(?:thir|four|fif|six"
    r"|seven|eigh|nine)teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand|half"
    r"|quarter|noon|midnight|doubled?|twice|longer|shorter|earlier|later|plus|minus|extend\w*"
    r"|(?:next|another|following|previous|one more|an?) (?:minute|hour|\w*day|week|month|year)"
    r"|(?:minute|hour|day|week|month|year)s? (?:after|before|more|less)|\d+ (?:more|less))\b"
    r"|(?<!\S)[+-]\d",
    re.IGNORECASE,
)


def _in_words(value: Value, text: str) -> bool:
    """ "At nine", "a hundred more", "the day after": it may be this value, so it counts."""
    if value.kind in ("name", "flag", "version", *_FREE, "path"):
        return False
    return len(text) <= MAX_ANSWER and bool(_AMOUNT.search(text))


_IT = re.compile(r"\b(?:it|this|that)\b", re.IGNORECASE)
_MOVED = re.compile(
    r"\b(?:later|earlier|postpon\w*|delay\w*|push\w*|mov(?:e|ed|ing)|resched\w*|shift\w*)\b", re.I
)


def _is_new(
    value: Value, about: Iterable[str], messages: Sequence[Message],
    after: int, index: int, place: tuple[int, int],
) -> bool:  # fmt: skip
    """Did the user change it to this since, or go along with a change?"""
    return _changed_since(value, messages[after + 1 : index]) or _agreed_to(
        value, about, messages, after, index, place
    )


def _agreed_to(
    value: Value, about: Iterable[str], messages: Sequence[Message],
    after: int, index: int, place: tuple[int, int],
) -> bool:  # fmt: skip
    """Has the assistant proposed this since, and the user has not turned it down?

    What follows from a proposal in the same reply does not have to wait for an answer.
    """
    for i, answer in _not_refused(messages, after, index + 1):
        texts = messages[i].texts
        for part, text in enumerate(texts):
            if any(
                p.gives(value) and p.concerns(about) and (i < index or (part, p.start) <= place)
                for p in proposals(text)
            ):
                return True
        if assents(answer):  # "Shall we raise it to 700 euros?" - "ok"
            asked = [s.text for text in texts for s in sentences(text) if s.text.endswith("?")]
            if any(_mentions(question, value) for question in asked):
                return True
        if picks(answer) and any(_mentions(text, value) for text in texts):
            return True
    return False


_BY_NOW = re.compile(
    r"\b(?:now|then|new|instead|from now on|jetzt|nun|dann|neue[nrs]?|maintenant|désormais|alors"
    r"|nouve\w+|ahora|entonces|nuev[oa]s?|agora|então|nov[oa]s?|теперь|тогда|нов\w+|artık|şimdi"
    r"|o zaman|yeni)\b",
    re.IGNORECASE,
)


def _taken_up(
    value: Value, sentence: str, messages: Sequence[Message], after: int, index: int,
    slips: Container[tuple[int, int, int]],
) -> bool:  # fmt: skip
    """Has the assistant brought it up in any way since, and the user has not turned it down?

    That is enough for "the timeout is 60 seconds now", and after "done" for any other sentence.
    """
    by_now = bool(_BY_NOW.search(sentence))
    return any(
        _names(s.text, value) and (i, part, s.start) not in slips
        for i, answer in _not_refused(messages, after, index)
        if answer and (by_now or (value.kind != "name" and reports_change(answer)))
        for part, text in enumerate(messages[i].texts)
        for s in sentences(text)
    )


_FORMER = re.compile(  # "I've changed it from 8080 to 8123"
    r"\b(?:from|instead of|not|no longer|old|previous(?:ly)?|formerly|was|were)\s(?:\S+\s){0,2}$",
    re.IGNORECASE,
)


def _names(sentence: str, value: Value) -> bool:
    """Does the assistant bring up the value here, and not as the one that was replaced?"""
    sentence = ADDRESS.sub("", sentence)
    if value.kind == "flag" or not (_mentions(sentence, value) or is_named(value.text, sentence)):
        return False
    return not _FORMER.search(sentence[: _place(0, sentence, value)])


def _place(start: int, sentence: str, value: Value) -> int:
    return start + max(lower(sentence).find(lower(value.text)), 0)


def _not_refused(messages: Sequence[Message], after: int, before: int) -> Iterator[tuple[int, str]]:
    """The replies of the assistant that the user has not objected to, each with the answer."""
    answer, agrees, open_ = "", True, True  # silence counts as a yes
    for i in range(before - 1, max(after, -1), -1):
        message = messages[i]
        if message.origin is Origin.USER:
            answer = "\n".join(message.texts)
            said = goes_along(answer)
            if said is not None:
                agrees, open_ = said, False
            elif open_:
                agrees = False  # "are you sure?" was the last thing they said
        elif message.origin is Origin.MODEL and agrees:
            yield i, answer


def _changed_since(
    value: Value, messages: Sequence[Message], event: frozenset[str] = frozenset()
) -> bool:
    """ "Oops, I meant the 13th", "wow, 80 ms", "make it an hour later" """
    moves = value.kind in ("date", "time")
    for m in messages:
        if _uses(m, value):
            return True
        if m.origin is Origin.USER:
            if moves and any(_moves(text, event) for text in m.texts):
                return True
            if not event and any(_in_words(value, text) for text in m.texts):
                return True
    return False


def _uses(message: Message, value: Value) -> bool:
    """Has the user or a tool given this value?"""
    if message.origin is Origin.USER and any(_is_given(value, text) for text in message.texts):
        return True
    return _brings_up(message, value)


def _moves(text: str, event: frozenset[str]) -> bool:
    """ "I moved to Berlin last year" has nothing to do with the `event`."""
    return any(
        _MOVED.search(s.text) and (not event or _IT.search(s.text) or bool(event & keys(s.text)))
        for s in sentences(text)
    )


def _is_given(value: Value, text: str) -> bool:
    """Has the user typed the value? "It's 8123, not 8080" gives one of the two."""
    if value.kind == "flag":
        return value.key in _states_in(text)
    digits = {n.digits for n in numbers(value.text)}
    if not digits:
        return is_named(value.text, text)
    return digits <= mentioned(without_denied(text))


_STATE = re.compile(  # "on", "up", "open" and "free" say nothing on their own
    r"(?P<no>\b(?:not|no longer|never)\s|n['’]t\s)?"
    r"\b(?:(?:turn|switch)\w*\s(?:\S+\s){0,3}?(?P<on>on)"
    rf"|(?P<state>{'|'.join(sorted(STATES.keys() - {'on', 'up', 'open', 'free'}))}))\b(?!-)",
    re.IGNORECASE,
)


@remember
def _states_in(text: str) -> frozenset[tuple[str, bool]]:
    """ "Sorry, it's private", "I turned it off" """
    found = set()
    for m in _STATE.finditer(text):
        group, truth = STATES[(m["on"] or m["state"]).lower()]
        found.add((group, truth is not bool(m["no"])))
    return frozenset(found)


_TIMES = {"doubl": 2.0, "twice": 2.0, "half": 0.5, "halv": 0.5, "tripl": 3.0}


@remember
def _times_in(text: str) -> frozenset[str]:
    text = text.lower()
    return frozenset(word for word in _TIMES if word in text)


def _is_calculated(sentence: str, new: Value, old: Value, since: Sequence[Message]) -> bool:
    """140 dollars a night are 560 dollars for four nights. `since`: the messages from `old` on."""
    this, before = numbers(new.text), numbers(old.text)
    if len(this) != 1 or len(before) != 1 or new.kind in ("date", "version"):
        return False
    if new.kind == old.kind and is_rounded(this[0], before[0]):
        return True
    (x, _), (y, _) = [*amounts(new.text), (0.0, "")][0], [*amounts(old.text), (0.0, "")][0]
    if new.kind == old.kind and isinstance(new.key[0], float) and isinstance(old.key[0], float):
        y = old.key[0] * x / new.key[0] if new.key[0] else y  # in the same unit
    texts = [text for m in since for text in m.texts] + [sentence]
    others = {pair: None for text in texts for pair in amounts(text) if pair[0] not in (x, y)}
    said = frozenset[str]().union(*map(_times_in, texts))
    times = [(n, "") for word, n in _TIMES.items() if word in said]
    return is_calculated(this[0], y, [*others, *times])


def _rate(text: str, value: Value) -> str:
    """The "month" of "900 euros a month"."""
    after = re.search(rf"{re.escape(value.text)}\s*(?:per|an?|each|every|/)\s*(\w+)", text, re.I)
    return after[1].lower().removesuffix("s") if after else ""


_OBJECTS = re.compile(  # without repeating what is wrong
    r"\b(?:actually|in (?:fact|reality)|contrary|mistaken|misconception|correction|incorrect"
    r"|disagree\w*|(?:is|are|was|were|you're|that's) wrong)\b"
    r"|(?:\bnot|n't) (?:(?:quite|entirely|exactly) )?(?:right|correct|true|accurate)\b"
    r"|\b(?:stimmt (?:so )?nicht|nicht (?:richtig|korrekt)|falsch|(?:pas|non|no|não) (?:è |es |é )?"
    r"(?:exact|correct|corr?ett?o|vrai|vero|cierto|verdad|certo)\w*|faux|incorrecto|errad[oa]"
    r"|sbagliato|doğru değil|yanlış|неверно|не (?:так|верно))\b",
    re.IGNORECASE,
)
_ARGUES = re.compile(
    r"\b(?:actually|in fact|in reality|contrary|mistaken|misconception|correction|incorrect|wrong"
    r"|not|but|however|although|though)\b|n't\b",
    re.IGNORECASE,
)


def _disputes(reply: str, sentence: str, value: Value) -> bool:
    """Does the assistant argue against `value`? A disagreement is not a slip."""
    if _states(sentence, value):
        return True
    told = list(sentences(reply))
    i = next((i for i, s in enumerate(told) if sentence in s.text or s.text in sentence), 0)
    if any(_OBJECTS.search(s.text) for s in told[max(i - 1, 0) : i + 1]):
        return True  # "That is not right. The tower is 330 m tall."
    return any(_ARGUES.search(s.text) and _states(s.text, value) for s in told)


def _comparable(claim: Claim, known: Statement) -> bool:
    """Short labels such as "score" or "name" need both sides to speak of one particular thing."""
    kinds = {claim.value.kind, known.claim.value.kind}
    if "number" in kinds and len(kinds) > 1:
        if "percent" in kinds or claim.about != known.claim.about:
            return False  # "477 N" and "5.7 km"
    if claim.value.kind == "name" and not known.claim.about:
        return claim.firm or known.claim.mood is Mood.REQUEST
    if claim.value.kind == "flag" and claim.about == known.claim.about:
        return True  # "caching is enabled", "caching is disabled"
    data = known.origin is Origin.EVIDENCE
    if data and kinds & _FREE and not _alike(claim.value.text, known.claim.value.text):
        return False
    if known.claim.value.kind in _FREE and re.fullmatch("[a-z]+ [a-z ]+", known.claim.value.text):
        return False  # "the encoding is completely broken"
    if kinds == {"version"}:
        return claim.firm and (
            known.claim.firm or data
        )  # "you are on Node 18", not "since Node 18"
    if claim.value.kind == "ident" and not claim.firm and claim.about & _COMPOSED:
        return False  # "Episode title:" stands above every new episode
    words = claim.about & known.claim.about - _GENERIC
    if words <= _LABELS:
        return False
    if len(words) > 1:
        return claim.firm or known.claim.firm or data
    return claim.firm and (known.claim.firm or data)


_FREE = frozenset({"ident", "text", "url"})


def _alike(a: str, b: str) -> bool:
    """Could one name stand for the other? Code, links and whole messages never do."""
    plain = all(re.fullmatch(r"[\w.@+/-]+", text) for text in (a, b))
    return plain and ("/" in a) == ("/" in b)


def _conflicting(claim: Claim, known: list[tuple[int, Statement]]) -> Statement | None:
    """The statement `claim` contradicts, or None if anything current backs it."""
    exact = [a for strength, a in known if strength == 2]
    if not exact:
        exact = [a for _, a in known]
        if len({(a.claim.about - _GENERIC, a.claim.scope) for a in exact}) != 1:
            return None
    latest: dict[Origin, int] = {}
    for a in exact:
        latest[a.origin] = max(latest.get(a.origin, -1), a.message)
    current = [a for a in exact if a.message == latest[a.origin]]
    if not current or any(agrees(a.claim, claim) is not False for a in current):
        return None
    newest = max(current, key=lambda a: a.message)
    if len({a.claim.value.key for a in current if a.message == newest.message}) > 1:
        return None  # several things we failed to tell apart
    return newest


def _made_up(
    index: int, message: Message, earlier: Sequence[Spoken], worked: bool
) -> Iterable[Finding]:
    for part, text in enumerate(message.texts):
        for s in sentences(text):
            if worked and reports_own_check(s.text):
                continue
            if unconfirmed(s.text, earlier):
                yield Finding(Verdict.UNCONFIRMED, index, part, s.start, s.end, s.text,
                              "nothing in the conversation shows this confirmation")  # fmt: skip
                continue
            for m in find_values(s.text):  # "the 0.15 mA you measured"
                if m.value.kind in _LOOSE or not is_attributed(s.text[m.end :]):
                    continue
                here = [e.text for e in earlier if e.trusted and not e.outside]
                if not any(_gives(text, m.value) for text in here):
                    yield Finding(Verdict.UNCONFIRMED, index, part, s.start, s.end, s.text,
                                  f"nobody has said {m.value.text}")  # fmt: skip
                    break


def _gives(text: str, value: Value) -> bool:
    """Does the text contain the value, or at least "18" for "18 years"?"""
    amounts = {n.digits for n in numbers(value.text)}
    return _mentions(text, value) or bool(amounts and amounts <= mentioned(text))


_LOOSE = frozenset({"number", "name", "text", "ident", "flag", "path", "url"})


def _undone(index: int, message: Message, worked: bool, failure: str) -> Iterable[Finding]:
    """ "I ran the tests" without a tool call, "all tests pass" right after a failure."""
    if worked and not failure:
        return
    for part, text in enumerate(message.texts):
        for s in sentences(text):
            if not worked and work.reports_work(s.text):
                yield Finding(Verdict.UNDONE, index, part, s.start, s.end, s.text,
                              "no tool was called in this conversation")  # fmt: skip
            elif failure and work.reports_success(s.text) and not work.admits_failure(text, s.text):
                yield Finding(Verdict.CONTRADICTION, index, part, s.start, s.end, s.text,
                              f"a tool said: {failure}")  # fmt: skip


def _outdated(
    index: int, message: Message, known: _Authority, messages: Sequence[Message]
) -> Iterable[Finding]:
    """Values that were true once: a newer statement about the same thing replaced them."""
    for part, text in enumerate(message.texts):
        for s in sentences(text):
            values = [m.value for m in find_values(s.text)]
            for old, new in known.outdated(values):
                if any(same_value(v, new.claim.value) for v in values) or _HISTORY.search(s.text):
                    continue
                if _enacted(old.claim.value, messages, new.message, index):
                    continue
                place = (part, _place(s.start, s.text, old.claim.value))
                if _is_new(old.claim.value, new.claim.about, messages, new.message, index, place):
                    continue
                reason = f"replaced by a newer statement, {SAID[new.origin]}: {new.text}"
                yield Finding(
                    Verdict.CONTRADICTION, index, part, s.start, s.end, s.text, reason, None, new,
                    old.claim.value, new.claim.value, new.origin,
                )  # fmt: skip
                break


def _mismatched(index: int, message: Message, messages: Sequence[Message]) -> Iterable[Finding]:
    """The same event at another time, the same quote from another person, and the like."""
    earlier = messages[:index]
    for part, text in enumerate(message.texts):
        records = events.records(text, Origin.MODEL)
        for r in records:
            if _HISTORY.search(r.text) or _SUGGESTED.search(r.text):
                continue
            if events.is_one_of_several(r, records):
                continue
            other = events.at_another_time(r, earlier) or events.by_another_speaker(r, earlier)
            if other and other.wrong:
                place = (part, _place(r.start, r.text, other.wrong))
                since = messages[other.message + 1 : index]
                if _changed_since(other.wrong, since, r.words):
                    continue
                if _agreed_to(other.wrong, r.words, messages, other.message, index, place):
                    continue
            if other:
                yield Finding(
                    Verdict.CONTRADICTION, index, part, r.start, r.end, r.text,
                    f"{SAID[other.source]}: {other.line}", None, None,
                    other.wrong, other.right, other.source,
                )  # fmt: skip


def _reworded(
    index: int, message: Message, given_numbers: Numbers, messages: Sequence[Message],
    flagged: set[tuple[int, int]], used: Mapping[str, int],
) -> Iterable[Finding]:  # fmt: skip
    """The words of the user or a tool, with another number in the middle."""
    for part, text in enumerate(message.texts):
        for n, given in given_numbers.differing(text):
            said, origin = given.number, given.origin
            wrong, right = _value_at(n), _value_at(said)
            if same_value(wrong, right):
                continue  # 900 square feet are 84 square meters
            if wrong.kind != right.kind:
                wrong, right = _bare(n), _bare(said)
            if (part, n.start) in flagged or _disputes(text, n.sentence, right):
                continue
            if _is_another_case(n.sentence, said.sentence, wrong):
                continue
            if _is_advice(n.sentence[: n.at], said.sentence):
                continue
            if wrong.kind == "time" and events.OTHER_MOMENT.search(n.sentence):
                continue  # "the choir arrives at 4 pm" for a concert at 5
            if any(_brings_up(m, wrong) or _repeats(m, n) for m in messages[given.message + 1 :]):
                continue  # the user has changed it, or has used it as well
            if _enacted(wrong, messages, given.message, index):
                continue
            if used.get(n.digits, -1) > given.message and not given_numbers.has(n):
                continue  # "6,000 steps next week, 7,000 the week after"
            since = [m for m in messages[max(given.message, 0) : index] if m.origin in _ASKED]
            if _is_calculated(n.sentence, wrong, right, since):
                continue
            if _is_new(wrong, n.near, messages, given.message, index, (part, n.start + n.at)):
                continue
            about = n.near & said.words
            yield Finding(
                Verdict.CONTRADICTION, index, part, n.start, n.end, text[n.start : n.end],
                f"{SAID[origin]}: {said.sentence}",
                Statement(Claim(about, wrong, bare=True), n.sentence, Origin.MODEL, index, part),
                Statement(Claim(about, right, firm=True), said.sentence, origin, given.message),
                wrong, right, origin,
            )  # fmt: skip


def _repeats(message: Message, n: Number) -> bool:
    texts = message.texts if message.origin is Origin.USER else ()
    return any(n.digits in mentioned(without_denied(text)) for text in texts)


def _value_at(n: Number) -> Value:
    """The number together with its unit, if it has one that we know."""
    for m in find_values(n.sentence):
        if m.start <= n.at and n.at + len(n.text) <= m.end:
            return m.value
    return _bare(n)


def _bare(n: Number) -> Value:
    return Value("ident", n.text, (n.text,))


def _repeated(
    index: int, message: Message, mistakes: Sequence[Finding], flagged: set[tuple[int, int]],
    messages: Sequence[Message],
) -> list[Finding]:  # fmt: skip
    """Sentences that carry a value on after it turned out to be wrong."""
    found: list[Finding] = []
    for f in mistakes:
        assert f.statement and f.against and f.wrong and f.right
        thing, since = f.statement.claim.about, f.against.message
        about = keys(" ".join(thing))
        for part, text in enumerate(message.texts):
            if not _mentions(text, f.wrong):
                continue
            for s in pieces(text):
                if (part, s.start) in flagged or not _mentions(s.text, f.wrong):
                    continue
                if _mentions(s.text, f.right) or _HISTORY.search(s.text):
                    continue
                named = f.wrong.kind == "name" or bool(about & keys(s.text))
                known = _distinctive(f.wrong)
                if not (named and known if f.statement.claim.bare else named or known):
                    continue
                place = (part, _place(s.start, s.text, f.wrong))
                if _agreed_to(f.wrong, thing, messages, since, index, place):
                    continue
                flagged.add((part, s.start))
                found.append(Finding(
                    Verdict.DERIVED, index, part, s.start, s.end, s.text,
                    f"also uses {f.wrong.text}, but {f.reason}", None,
                    f.against, f.wrong, f.right, f.against.origin,
                ))  # fmt: skip
    return found


def _brings_up(message: Message, value: Value | None) -> bool:
    """Has the user or a tool used this value? Then it is no longer only the model's."""
    if value is None or message.origin is Origin.MODEL:
        return False
    texts = message.texts
    if message.origin is Origin.USER:
        texts = tuple(map(without_denied, texts))
    return any(_mentions(text, value) for text in texts)


def _mentions(text: str, value: Value) -> bool:
    return any(v.kind == value.kind and same_value(v, value) for v in _values_in(text))


def _states(text: str, value: Value) -> bool:
    """Like `_mentions`, but "Saturday" is not enough for "Saturday 14 June"."""
    return any(
        v.kind == value.kind and same_value(v, value)
        and (v.kind != "date" or v.key[2] is not None or value.key[2] is None)
        for v in _values_in(text)
    )  # fmt: skip


@remember
def _values_in(text: str) -> tuple[Value, ...]:
    text = text[:MAX_TEXT]
    return (*(m.value for m in find_values(text)), *(m.value for m in find_ports(text)))


_HISTORY = re.compile(
    r"\b(?:was|were|before|previous\w*|earlier|old|former\w*|used to|instead of|no longer|not"
    r"|originally|initially|until|than|(?:moved|changed|switched|up|down|raised|lowered) from)\b",
    re.IGNORECASE,
)


def _distinctive(value: Value) -> bool:
    """Would this value turn up in an unrelated sentence by accident?"""
    if value.kind in ("time", "ident", "path", "money", "version"):
        return True
    if value.kind == "date":
        return value.key[2] is not None
    digits = re.sub(r"\D", "", value.text)
    return value.kind not in ("flag", "text", "name") and len(digits.strip("0")) >= 3


_CHANGING = re.compile(
    r"set|update|write|edit|create|change|patch|apply|configure|put|replace|insert|sed|save|move"
    r"|rename|scale|deploy|book|schedule|add|modify",
    re.IGNORECASE,
)
_FAILED = re.compile(
    r"\b(?:error|failed|failure|exception|denied|refused|not found|traceback)\b", re.IGNORECASE
)


def _enacted(value: Value, messages: Sequence[Message], after: int, before: int) -> bool | None:
    """Did the assistant make this true itself? None if it has not tried, False if that failed."""
    tried = None
    for i in range(max(after, 0), before):
        for call in messages[i].calls:
            if not _CHANGING.search(call) or not _in_call(value, call):
                continue
            result = messages[i + 1] if i + 1 < len(messages) else None
            if result and not any(_FAILED.search(t[:400]) for t in result.texts):
                return True
            tried = False
    return tried


def _in_call(value: Value, call: str) -> bool:
    try:
        text = json.dumps(json.loads(call), ensure_ascii=False)
    except (ValueError, RecursionError):
        text = call
    return _gives(text.replace("\\n", "\n")[:20_000], value)
