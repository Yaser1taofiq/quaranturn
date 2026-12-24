"""How does Quaranturn do on real conversations?

    uv run --with pyarrow python bench/real.py FILE.parquet

FILE is a file of one of these datasets on Hugging Face:

    allenai/WildChat-1M                 people chatting with GPT-3.5 and GPT-4
    SWE-bench/SWE-smith-trajectories    a coding agent at work, with everything its tools printed

Nobody has marked the mistakes in them. So this counts how many replies are flagged, which should be
next to none, and then makes mistakes itself: it looks for a reply that repeats a number of the
user's or of a tool's, writes another one instead, and checks whether that sentence is flagged. The
other number is one that occurs nowhere in the conversation, or, as a mix-up, another one of theirs.
"""

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from quaranturn import Guard
from quaranturn.text import sentences

# The first so many conversations of a file are used.
CHATS = {"English": 6000, "Portuguese": 200} | dict.fromkeys(
    ("Turkish", "German", "Spanish", "French", "Russian", "Chinese"), 300
)
SESSIONS = 1500
LONGEST_CHAT = 60_000  # characters
LONGEST_QUESTION = 1500  # what is longer was pasted, and is full of numbers

NUMBER = re.compile(r"(?<![\w.,:/$€£#-])[$€£]?\d+(?:[.,:]\d+)*(?!\w*[/-]?\d)(?!\w{4,})")
CHANGED, MIXED_UP = "changed number", "mix-up"


class Conversation(NamedTuple):
    language: str
    messages: list[dict[str, Any]]


class Planted(NamedTuple):
    """A conversation that ends right after the reply with the wrong number."""

    language: str
    messages: list[dict[str, Any]]
    start: int  # the sentence with the wrong number, in the last but one message
    end: int


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=Path, metavar="FILE")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    parser.add_argument("-v", "--verbose", action="store_true", help="list what was flagged")
    args = parser.parse_args()
    conversations = list(read(args.file))
    with ProcessPoolExecutor() as pool:
        run = partial(pool.map, chunksize=8)
        result: dict[str, Counter[str]] = {}
        for c, flagged in zip(conversations, run(flags, conversations), strict=True):
            count = result.setdefault(_group(c.language), Counter())
            count["conversations"] += 1
            count["replies"] += sum(m["role"] == "assistant" and bool(_text(m)) for m in c.messages)
            count["flagged"] += len({message for message, _, _ in flagged})
            for _, text, reason in flagged if args.verbose else ():
                print(f"{text}\n    {reason}")
        for kind in (CHANGED, MIXED_UP):
            planted = list(plant(conversations, kind))
            for p, noticed in zip(planted, run(is_noticed, planted), strict=True):
                result[_group(p.language)][kind] += 1
                result[_group(p.language)][f"{kind} noticed"] += noticed
    print(json.dumps(result, indent=2) if args.json else as_text(result))


def read(file: Path) -> Iterator[Conversation]:
    from pyarrow.parquet import ParquetFile

    taken: Counter[str] = Counter()
    for batch in ParquetFile(file).iter_batches(batch_size=200):
        for row in batch.to_pylist():
            if "conversation" not in row:  # an agent
                if taken["sessions"] < SESSIONS:
                    taken["sessions"] += 1
                    messages = row["messages"]
                    yield Conversation(
                        "", json.loads(messages) if isinstance(messages, str) else messages
                    )
                continue
            language, chat = row["language"], row["conversation"]
            if row["toxic"] or row["turn"] < 3 or taken[language] >= CHATS.get(language, 0):
                continue
            if sum(len(m["content"]) for m in chat) <= LONGEST_CHAT:
                taken[language] += 1
                messages = [{"role": m["role"], "content": m["content"]} for m in chat]
                yield Conversation(language, messages)


def flags(conversation: Conversation) -> list[tuple[int, str, str]]:
    report = Guard().check(conversation.messages)
    return [(f.message, f.text, f.reason) for f in report.findings]


def is_noticed(planted: Planted) -> bool:
    return any(
        f.message == len(planted.messages) - 2 and f.start < planted.end and f.end > planted.start
        for f in Guard().check(planted.messages).findings
    )


def plant(conversations: Sequence[Conversation], kind: str) -> Iterator[Planted]:
    rng = random.Random(7)  # noqa: S311
    for language, messages in conversations:
        if language == "Chinese":  # written without spaces, which is a known limit
            continue
        given: dict[str, list[set[str]]] = {}
        repeated = []
        for i, message in enumerate(messages):
            text = _text(message)
            if message["role"] == "assistant":
                repeated += [(i, *place) for place in _repeated(text, given)]
            elif message["role"] == "tool" or not language or len(text) <= LONGEST_QUESTION:
                for n in NUMBER.finditer(text):
                    if len(_digits(n[0])) > 1:
                        given.setdefault(n[0], []).append(_neighbours(text, n.start(), n.end()))
        if not repeated:
            continue
        i, start, end, old = rng.choice(repeated)
        if kind == CHANGED:
            new = _another(old, {_digits(n) for m in messages for n in _numbers(_text(m))}, rng)
        else:
            alike = [n for n in sorted(given) if n != old and _look_alike(n, old)]
            new = rng.choice(alike) if alike else None
        if new is None:
            continue
        text = _text(messages[i])
        everywhere = re.compile(rf"(?<![\w.,:/-]){re.escape(old)}(?!\w*[/-]?\d)")
        spots = [m.start() for m in everywhere.finditer(text)]
        if any(start <= spot < end for spot in spots):
            wrong = {**messages[i], "content": everywhere.sub(new, text)}
            longer = len(new) - len(old)
            yield Planted(
                language,
                [*messages[:i], wrong, {"role": "user", "content": "ok"}],
                start + longer * sum(spot < start for spot in spots),
                end + longer * sum(spot < end for spot in spots),
            )


def _repeated(text: str, given: dict[str, list[set[str]]]) -> Iterator[tuple[int, int, str]]:
    """The sentences with a number that was given before, next to one of the same words."""
    for s in sentences(text):
        sentence = text[s.start : s.end]
        for n in NUMBER.finditer(sentence):
            words = _neighbours(sentence, n.start(), n.end())
            if any(words & others for others in given.get(n[0], ())):
                yield s.start, s.end, n[0]
                break


def _neighbours(text: str, start: int, end: int) -> set[str]:
    left = re.findall(r"[^\W\d_]{2,}", text[max(0, start - 40) : start].split("\n")[-1])
    right = re.findall(r"[^\W\d_]+", text[end : end + 40].split("\n")[0])
    return {word.lower()[:5] for word in left[-3:] + right[:3]}


def _another(number: str, taken: set[str], rng: random.Random) -> str | None:
    """The number with one digit changed, such that it occurs nowhere else."""
    places = [k for k, c in enumerate(number) if c.isdigit()]
    for _ in range(40):
        k = rng.choice(places)
        digit = rng.choice([d for d in "0123456789" if d != number[k]])
        new = number[:k] + digit + number[k + 1 :]
        if k == places[0] and digit == "0":
            continue
        clock = re.fullmatch(r"(\d{1,2}):(\d\d)", new)
        if clock and (int(clock[1]) > 23 or int(clock[2]) > 59):
            continue
        if _digits(new) not in taken:
            return new
    return None


def _look_alike(a: str, b: str) -> bool:
    return abs(len(a) - len(b)) <= 1 and all((c in a) == (c in b) for c in ":.")


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,:]\d+)*", text)


def _digits(number: str) -> str:
    return re.sub(r"\D", "", number)


def _text(message: dict[str, Any]) -> str:
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text") or "" for part in content)


def _group(language: str) -> str:
    return "agent" if not language else language if language == "English" else "other languages"


def as_text(result: dict[str, Counter[str]]) -> str:
    lines = []
    for group, n in result.items():
        lines += [
            f"{group}: {n['conversations']:,} conversations, {n['replies']:,} replies",
            f"    {n['flagged']:5} flagged ({n['flagged'] / max(n['replies'], 1):.2%})",
        ]
        for kind in (CHANGED, MIXED_UP):
            share = n[f"{kind} noticed"] / max(n[kind], 1)
            lines += [f"    {n[f'{kind} noticed']:5} of {n[kind]:5,} noticed ({share:.1%})  {kind}"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
