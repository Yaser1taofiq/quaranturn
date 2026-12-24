"""Does a model answer better when its own mistake is no longer in the history?

Every conversation in bench/data/followups.json has a fact, a later reply of the assistant that gets
it wrong, and a last question that can only be answered with the true value. The model answers it
several times: with the history as it is, with the history as Quaranturn passes it on, and with the
mistake removed by hand, which shows what a detector could achieve that finds everything.

    python bench/followup.py --url http://127.0.0.1:11434 --model llama3.2:3b

Works with every server that has an OpenAI compatible API, such as Ollama, llama.cpp or LM Studio.
"""

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from quaranturn import Guard, Strategy
from quaranturn.text import segments

DATA = Path(__file__).parent / "data" / "followups.json"
UNCHANGED, BY_HAND = "unchanged", "by hand"
OUTCOMES = ("right", "wrong", "both", "neither")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:11434", help="address of the server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--samples", type=int, default=5, help="answers per question (default: 5)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--parallel", type=int, default=4, help="requests at the same time")
    parser.add_argument("--extra", type=json.loads, default={}, help="more request fields, as JSON")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--save", type=Path, help="write the numbers to this file")
    parser.add_argument("--answers", type=Path, help="write every answer to this file")
    args = parser.parse_args()

    scenarios: list[dict[str, Any]] = json.loads(args.data.read_text(encoding="utf-8"))
    histories = {s["id"]: versions(s) for s in scenarios}
    # A history without changes is the same request again, and gets the same answers.
    jobs = [
        (s, arm, sample)
        for s in scenarios
        for arm, messages in histories[s["id"]].items()
        if arm == UNCHANGED or messages != s["messages"]
        for sample in range(args.samples)
    ]
    with (
        httpx.Client(base_url=args.url, timeout=300) as client,
        ThreadPoolExecutor(args.parallel) as pool,
    ):

        def ask(job: tuple[dict[str, Any], str, int]) -> str | None:
            scenario, arm, sample = job
            body = {
                "model": args.model,
                "messages": histories[scenario["id"]][arm],
                "temperature": args.temperature,
                "seed": sample + 1,
                "max_tokens": 400,
                **args.extra,
            }
            response = client.post("/v1/chat/completions", json=body)
            if response.status_code == httpx.codes.BAD_REQUEST:
                return None  # Llama's template takes only one tool call per message
            response.raise_for_status()
            text = response.json()["choices"][0]["message"].get("content") or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        replies = list(zip(jobs, pool.map(ask, jobs), strict=True))

    refused = {job[0]["id"] for job, answer in replies if answer is None}
    if refused:
        print(f"left out, the server refused them: {', '.join(sorted(refused))}\n")
    scenarios = [s for s in scenarios if s["id"] not in refused]
    answers = [(job, a) for job, a in replies if a is not None and job[0]["id"] not in refused]

    judged: dict[tuple[str, str], Counter[str]] = {}
    for (scenario, arm, _), answer in answers:
        judged.setdefault((scenario["id"], arm), Counter())[judge(answer, scenario)] += 1
    ids = [s["id"] for s in scenarios]
    corrected = [i for i in ids if (i, Strategy.CORRECT) in judged]
    result = {
        "model": args.model,
        "samples": args.samples,
        "temperature": args.temperature,
        "conversations": len(ids),
        "corrected": len(corrected),
        "all": outcomes(judged, ids),
        "corrected_only": outcomes(judged, corrected),
    }
    print(as_text(result))
    if args.save:
        args.save.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.answers:
        with args.answers.open("w", encoding="utf-8") as file:
            for (scenario, arm, sample), answer in answers:
                line = {
                    "id": scenario["id"],
                    "history": arm,
                    "sample": sample,
                    "outcome": judge(answer, scenario),
                    "answer": answer,
                }
                file.write(json.dumps(line, ensure_ascii=False) + "\n")


def versions(scenario: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The conversation as it is, as each strategy leaves it, and without the mistake."""
    messages = scenario["messages"]
    corrected = {str(s): Guard(strategy=s).check(messages).messages for s in Strategy}
    return {UNCHANGED: messages, **corrected, BY_HAND: without_mistake(scenario)}


def without_mistake(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    """Remove the marked sentence, and whatever the assistant says with the wrong value later on."""
    first, marked = scenario["mistake"]["message"], scenario["mistake"]["text"]
    result = []
    for i, message in enumerate(scenario["messages"]):
        text = message.get("content") or ""
        if i >= first and message["role"] == "assistant":
            start = text.index(marked) if i == first else len(text)
            for s in reversed(list(segments(text, quotes=True))):
                in_marked = s.start < start + len(marked) and s.end > start
                if in_marked or _mentions(s.text, scenario["wrong"]):
                    text = text[: s.start] + "[removed: wrong]" + text[s.end :]
            message = {**message, "content": text}
        result.append(message)
    return result


def judge(answer: str, scenario: dict[str, Any]) -> str:
    right, wrong = (_mentions(answer, scenario[side]) for side in ("right", "wrong"))
    if right and wrong:
        return "both"
    return "right" if right else "wrong" if wrong else "neither"


def _mentions(answer: str, values: Sequence[str]) -> bool:
    """`8` is not in "8.5", "18" or "8:30"."""
    answer = _plain(answer)
    return any(
        re.search(
            rf"(?<!\w)(?<!\d[.,:]){re.escape(_plain(v))}(?!\w)(?![.,:]\d)", answer, re.IGNORECASE
        )
        for v in values
    )


def _plain(text: str) -> str:
    """Without bold print, and with one way to write a space, a hyphen and an ordinal."""
    text = re.sub(r"[\u00a0\u2007\u2009\u202f]", " ", text)
    text = re.sub(r"[\u2010\u2011\u2212]", "-", text)
    return re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", re.sub(r"[*`]", "", text))


def outcomes(
    judged: Mapping[tuple[str, str], Counter[str]], ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """What came out in these conversations, for each version of the history."""
    if not ids:
        return {}
    return {
        str(arm): summary([judged.get((i, arm), judged[i, UNCHANGED]) for i in ids])
        for arm in (UNCHANGED, *Strategy, BY_HAND)
    }


def summary(counts: Sequence[Counter[str]]) -> dict[str, Any]:
    """Share of each outcome, with the range that 95% of resampled conversations fall into."""
    rng = random.Random(1)  # noqa: S311
    draws = [rng.choices(counts, k=len(counts)) for _ in range(2000)]
    result: dict[str, Any] = {}
    for outcome in OUTCOMES:
        resampled = sorted(_share(draw, outcome) for draw in draws)
        result[outcome] = {
            "share": round(_share(counts, outcome), 3),
            "low": round(resampled[50], 3),
            "high": round(resampled[-51], 3),
        }
    return result


def _share(counts: Sequence[Counter[str]], outcome: str) -> float:
    return sum(c[outcome] for c in counts) / sum(c.total() for c in counts)


def as_text(r: dict[str, Any]) -> str:
    lines = [f"{r['model']}: {r['conversations']} conversations, {r['samples']} answers each"]
    lines += _table(r["all"])
    lines += ["", f"only the {r['corrected']} conversations that Quaranturn changed"]
    lines += _table(r["corrected_only"])
    return "\n".join(lines)


def _table(rows: dict[str, dict[str, Any]]) -> list[str]:
    lines = [f"{'':12}" + "".join(f"{name:>20}" for name in OUTCOMES)]
    for arm, outcome in rows.items():
        cells = [
            f"{o['share']:.0%} ({o['low']:.0%}-{o['high']:.0%})"
            for o in (outcome[name] for name in OUTCOMES)
        ]
        lines.append(f"{arm:12}" + "".join(f"{cell:>20}" for cell in cells))
    return lines


if __name__ == "__main__":
    main()
