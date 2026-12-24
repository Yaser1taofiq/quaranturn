"""Finds reports of work that never happened.

"I ran the tests and they all pass" is worth nothing if no tool was ever called, or if the last test
run ended in failures.
"""

import re
from collections.abc import Sequence

from quaranturn.text import MAX_TEXT, QUOTED

_FILLER = r"(?:the |your |our |all |a |these |those |this |it |each |every )*(?:[\w.`/-]+ ){0,3}?`?"
_WORK = (
    r"(?:tests?|test suite|suite|code|scripts?|build|commands?|query|queries|migrations?|linter"
    r"|benchmarks?|program|pipeline|app|server|service|changes|commits?|branch|packages?"
    r"|dependencies|backups?|e-?mails?|messages?|tickets?|appointment|booking|reservation|files?"
    r"|functions?|patch|fix|solution|version|release|report)\b"
)
_I_DID = re.compile(
    r"\bI(?:'ve| have)?\s+"
    r"(?:\w+ed\s+(?:[\w.`/-]+\s+){1,5}?and\s+)?"  # I fixed the login and ran the tests
    r"(?:(?:just|also|already|successfully|now|personally|actually|even|then|went ahead and)\s+)*"
    r"(?:ran|run|re-?ran|executed|tested|deployed|pushed|committed|installed|restarted|sent|booked"
    r"|emailed|scheduled|uploaded|merged|backed up|compiled|benchmarked)\s+" + _FILLER + _WORK,
    re.IGNORECASE,
)
_PASSING = (
    r"(?:(?:are|is|now|still|have|has|all|should be)\s+)*"
    r"(?:pass(?:es|ed|ing)?|green|succeed(?:s|ed)?)\b"
)
_ALL_GREEN = re.compile(
    r"\b(?:all|the|both|every)\s+"
    r"(?:(?:of the|the|\d+|unit|integration|remaining|new|existing)\s+){0,4}tests?\s+" + _PASSING
    + r"|\b(?:build|test suite|suite|pipeline)\s+" + _PASSING
    + r"|\btests?\b[^.!?;:]{0,20}\band (?:they |everything )?(?:all )?(?:of them )?" + _PASSING,
    re.IGNORECASE,
)  # fmt: skip
# What the user wants done, as opposed to a letter or a story in which somebody did it.
_ORDERED = re.compile(
    r"(?:^|[.!?:;,\n][ \t]{0,9}|\b(?:please|pls|you|and|then|just|now|to|also|ok|okay)\s+)"
    r"(?:run|re-?run|execute|test|fix|debug|deploy|push|commit|install|restart|merge|build|compile"
    r"|check|send|book|reserve|e-?mail|schedule|upload|back up|migrate|update|repair)\b",
    re.IGNORECASE,
)
_ABOUT_CODE = re.compile(
    r"```|[;{}]\s*$|\b(?:code|errors?|bugs?|script|function|exception|traceback|compil\w+)\b",
    re.IGNORECASE | re.MULTILINE,
)
_ADMITS = re.compile(r"\b(?:fail\w*|broken|errors?)\b", re.IGNORECASE)
_HEDGED = re.compile(
    r"\b(?:if|once|when|until|unless|should|would|could|can|will|must|not|never|before|after"
    r"|make|making|get|verify|ensure|check that|so that|expect|imagine|as if|except|but)\b"
    r"|n't\b|'ll\b|'d\b",
    re.IGNORECASE,
)
_TEST_RESULT = re.compile(
    r"\b(?P<failed>\d+) (?:tests? )?(?:failed|failures?|failing|(?P<errors>errors?))\b"
    r"(?=\s*(?:$|[,;.)|=]|in\b|and\b|\())"  # not "35 <tab> error = HTTPBadRequest()"
    r"|\b(?:failures|failed|errors)[:=]\s*(?P<count>\d+)"
    r"|^(?:FAIL|FAILED)\b(?! Required test coverage)"
    r"|\b(?P<passed>\d+) (?:tests? )?pass(?:ed|ing)\b"
    r"|^(?P<ok>ok|OK|PASS)\b",
    re.MULTILINE,
)
_RUNS_TESTS = re.compile(
    r"\b(?:\w*tests?|test_\w+|pytest|tox|nox|jest|vitest|rspec|ctest)\b", re.IGNORECASE
)


def is_wanted(requests: Sequence[str]) -> bool:
    """Has the user asked for work, or is the conversation about code?"""
    return any(_ORDERED.search(text) or _ABOUT_CODE.search(text) for text in requests)


def admits_failure(reply: str, sentence: str) -> bool:
    """ "Two integration tests fail. All unit tests pass." """
    return bool(_ADMITS.search(reply.replace(sentence, "")))


def reports_work(sentence: str) -> bool:
    """ "I ran the tests", "I've deployed the new version"."""
    return bool(_I_DID.search(sentence)) and _is_plain_report(sentence)


def reports_success(sentence: str) -> bool:
    """ "All tests pass now"."""
    return bool(_ALL_GREEN.search(sentence)) and _is_plain_report(sentence)


def _is_plain_report(sentence: str) -> bool:
    asks = sentence.rstrip().endswith("?")
    return not (asks or QUOTED.search(sentence) or _HEDGED.search(sentence))


def failing_tests(output: Sequence[str], before: str, call: str = "") -> str:
    """The line of a tool's output that reports failing tests.

    Empty if they pass, and still `before` if neither the output nor the call has to do with tests.
    """
    results = [m for text in output for m in _TEST_RESULT.finditer(text[:MAX_TEXT])]
    if not _RUNS_TESTS.search(call):  # linters and imports have errors as well
        results = [m for m in results if not m["errors"]]
    for m in results:
        passed = m["passed"] or m["ok"]
        if not passed and (m["failed"] or m["count"] or "1") != "0":
            return _line_around(m)
    return "" if results or _RUNS_TESTS.search(call) else before


def _line_around(m: re.Match[str]) -> str:
    start = m.string.rfind("\n", 0, m.start()) + 1
    end = m.string.find("\n", m.end())
    return m.string[start : end if end >= 0 else len(m.string)].strip()[:200]
