"""How many labelled mistakes are found, and how often is a correct statement flagged?

python bench/detect.py                the test set
python bench/detect.py --tuning       the conversations that the rules were tuned on
python bench/detect.py -v             list what was missed and what was flagged wrongly
python bench/detect.py my-chats.json  your own conversations, in the format of bench/data
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from quaranturn import Guard

DATA = Path(__file__).parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("files", nargs="*", type=Path, metavar="FILE")
    parser.add_argument("--tuning", action="store_true")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    files = args.files or (
        sorted(DATA.glob("tuning*.json")) if args.tuning else [DATA / "test.json"]
    )
    conversations = [c for file in files for c in json.loads(file.read_text(encoding="utf-8"))]
    result = score(conversations, verbose=args.verbose)
    print(json.dumps(result, indent=2) if args.json else as_text(result))


def score(conversations: list[dict[str, Any]], *, verbose: bool = False) -> dict[str, Any]:
    labelled: Counter[str] = Counter()
    found: Counter[str] = Counter()
    flagged = false_alarms = clean = disturbed = 0
    guard = Guard()
    started = time.perf_counter()
    reports = [guard.check(c["messages"]) for c in conversations]
    elapsed = time.perf_counter() - started
    for c, report in zip(conversations, reports, strict=True):
        hit: set[int] = set()
        wrong = 0
        for f in report.findings:
            matches = {
                i
                for i, bad in enumerate(c["bad"])
                if f.message == bad["message"] and _overlap(c, bad, f.start, f.end)
            }
            hit |= matches
            if not matches:
                wrong += 1
                if verbose:
                    print(f"false alarm  {c['id']} #{f.message}: {f.text}\n             {f.reason}")
        for i, bad in enumerate(c["bad"]):
            labelled[bad["kind"]] += 1
            found[bad["kind"]] += i in hit
            if verbose and i not in hit:
                print(f"missed       {c['id']} #{bad['message']}: {bad['text']}")
        flagged += len(report.findings)
        false_alarms += wrong
        clean += not c["bad"]
        disturbed += bool(wrong and not c["bad"])
    return {
        "conversations": len(conversations),
        "mistakes": dict(labelled),
        "found": dict(found),
        "flagged": flagged,
        "false_alarms": false_alarms,
        "clean_conversations": clean,
        "clean_conversations_with_a_false_alarm": disturbed,
        "ms_per_conversation": round(1000 * elapsed / max(len(conversations), 1), 1),
    }


def _overlap(conversation: dict[str, Any], bad: dict[str, Any], start: int, end: int) -> bool:
    at = conversation["messages"][bad["message"]]["content"].index(bad["text"])
    return bool(start < at + len(bad["text"]) and end > at)


def as_text(r: dict[str, Any]) -> str:
    total, found = sum(r["mistakes"].values()), sum(r["found"].values())
    lines = [f"{r['conversations']} conversations, {r['ms_per_conversation']} ms each"]
    if total:
        lines += [f"found   {found} of {total} mistakes ({found / total:.0%})"]
    lines += [f"        {r['found'][kind]:3} of {n:3}  {kind}" for kind, n in r["mistakes"].items()]
    lines += [f"flagged {r['flagged']} statements, {r['false_alarms']} of them wrongly"]
    lines += [
        f"        {r['clean_conversations_with_a_false_alarm']} of {r['clean_conversations']} "
        "conversations without a mistake got a false alarm"
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
