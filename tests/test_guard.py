import copy
import json
import time
from pathlib import Path
from typing import Any

import pytest

from quaranturn import Guard, Strategy, Verdict

CHAT = [
    {"role": "user", "content": "The API server runs on port 8080. The budget is 500 euros."},
    {"role": "assistant", "content": "Your API server runs on port 9090."},
    {"role": "user", "content": "How do I expose it?"},
]


def test_a_clean_conversation_comes_back_as_it_is(guard: Guard) -> None:
    messages = [CHAT[0], {"role": "assistant", "content": "It runs on port 8080."}, CHAT[2]]
    report = guard.check(messages)
    assert (report.changed, report.findings) == (False, ())
    assert all(a is b for a, b in zip(report.messages, messages, strict=True))


def test_the_wrong_reply_is_corrected_in_a_copy(guard: Guard) -> None:
    before = copy.deepcopy(CHAT)
    report = guard.check(CHAT)
    assert report.messages[1]["content"] == "Your API server runs on port 8080."
    assert [f.verdict for f in report.findings] == [Verdict.CONTRADICTION]
    assert before == CHAT


def test_strategy_can_be_chosen() -> None:
    with Guard(strategy=Strategy.REDACT) as guard:
        assert guard.check(CHAT).messages[1]["content"] == "[removed: wrong, the user says 8080]"


def test_facts_survive_a_shortened_history(guard: Guard) -> None:
    forward = {"role": "assistant", "content": "With a port forward in the router."}
    first = guard.check([*CHAT, forward])
    late = {"role": "assistant", "content": "The budget is 700 euros."}
    second = guard.check([*CHAT[1:], forward, late])
    assert second.session == first.session
    assert second.messages[0]["content"] == "Your API server runs on port 8080."
    assert second.messages[-1]["content"] == "The budget is 500 euros."


def test_a_common_greeting_does_not_connect_two_conversations(guard: Guard) -> None:
    hello = {"role": "assistant", "content": "Hello! How can I help you today?"}
    first = guard.check([CHAT[0], hello, CHAT[2]])
    hi = {"role": "user", "content": "hi"}
    second = guard.check([hi, hello, CHAT[2], CHAT[1]])
    assert second.session != first.session
    assert second.findings == ()


def test_an_old_system_prompt_no_longer_counts(guard: Guard) -> None:
    for minute in (15, 16):
        system = {"role": "system", "content": f"The current time is 10:{minute}."}
        reply = {"role": "assistant", "content": f"The current time is 10:{minute}."}
        assert guard.check([system, *CHAT, reply], session="s").new == (minute == 15)


def test_an_edited_message_no_longer_counts(guard: Guard) -> None:
    guard.check(CHAT, session="s")
    edited = [{"role": "user", "content": "The API server runs on port 9090."}, *CHAT[1:]]
    assert guard.check(edited, session="s").findings == ()


def test_released_findings_stay_released(tmp_path: Path) -> None:
    with Guard.open(tmp_path / "q.db") as guard:
        guard.release(guard.check(CHAT).findings[0].id)
        assert not guard.check(CHAT).changed
    with Guard.open(tmp_path / "q.db") as guard:
        assert not guard.check(CHAT).changed


def test_pinned_facts_count_and_are_shown_to_the_model(guard: Guard) -> None:
    session = guard.check(CHAT).session
    pin = guard.pin(session, "The release date is 14 May.")
    late = {"role": "assistant", "content": "The release date is 15 May."}
    messages = guard.check([*CHAT, late]).messages
    assert messages[0]["role"] == "system"
    assert "The release date is 14 May." in messages[0]["content"]
    assert messages[-1]["content"] == "The release date is 14 May."
    guard.store.unpin(pin)
    assert guard.check(CHAT).messages[0] == CHAT[0]


@pytest.mark.parametrize(
    "pin", ["The API server runs on port 8123.", "The API server was moved to port 8123."]
)
@pytest.mark.parametrize(
    ("said_later", "reply", "becomes"),
    [
        ([], "Your API server runs on port 8123.", "Your API server runs on port 8123."),
        ([], "Your API server runs on port 8080.", "Your API server runs on port 8123."),
        ([], "Your API server runs on port 9090.", "Your API server runs on port 8123."),
        (["It is on port 8200 now."], "Your API server runs on port 8200.", None),
    ],
)
def test_a_pinned_fact_is_newer_than_the_chat_so_far(
    guard: Guard, pin: str, said_later: list[str], reply: str, becomes: str | None
) -> None:
    session = guard.check(CHAT).session
    guard.pin(session, pin)
    chat = [*CHAT, {"role": "assistant", "content": "With nginx."}]
    chat += [{"role": "user", "content": text} for text in said_later]
    chat.append({"role": "assistant", "content": reply})
    report = guard.check(chat, session=session)
    assert report.messages[2]["content"] == "Your API server runs on port 8123."
    assert report.messages[-1]["content"] == (becomes or reply)


def test_the_order_does_not_depend_on_the_clock(
    guard: Guard, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("quaranturn.store.time.time", lambda: 1000.0)
    chat = [CHAT[0]]
    for port in ("8123", "8200", "8300"):  # pinned, said, pinned
        session = guard.check(chat, session="s").session
        if port == "8200":
            chat.append({"role": "user", "content": f"The API server runs on port {port} now."})
            guard.check(chat, session=session)
        else:
            guard.pin(session, f"The API server runs on port {port}.")
        reply = {"role": "assistant", "content": f"Your API server runs on port {port}."}
        assert guard.check([*chat, reply], session=session).messages[-1] == reply
        wrong = {"role": "assistant", "content": "Your API server runs on port 9090."}
        assert guard.check([*chat, wrong], session=session).messages[-1] == reply


def test_what_is_pinned_is_confirmed(guard: Guard) -> None:
    guard.pin("s", "The venue is booked.")
    reply = {"role": "assistant", "content": "As you confirmed, the venue is booked."}
    assert guard.check([CHAT[2], reply], session="s").findings == ()


BUDGET = [
    {"role": "user", "content": "The budget is 500 euros."},
    {"role": "assistant", "content": "Noted. Shall we look for a laptop?"},
    {"role": "user", "content": "Hmm, 700 then."},
    {"role": "assistant", "content": "Good, that gives us more choice."},
    {"role": "user", "content": "What was my budget again?"},
    {"role": "assistant", "content": "Your budget is 700 euros."},
]


@pytest.mark.parametrize("start", range(5))
def test_a_change_counts_wherever_the_history_was_shortened(guard: Guard, start: int) -> None:
    for end in (1, 3, 5):
        guard.check(BUDGET[:end], session="s")
    assert guard.check(BUDGET[start:], session="s").findings == ()


def test_what_the_assistant_changed_itself_counts_after_it_is_gone(guard: Guard) -> None:
    def call(name: str, **arguments: str) -> dict[str, Any]:
        function = {"name": name, "arguments": json.dumps(arguments)}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "1", "function": function}],
        }

    chat: list[dict[str, Any]] = [
        {"role": "user", "content": "Move the server to another port."},
        call("read_file", path="config.yaml"),
        {"role": "tool", "tool_call_id": "1", "content": "server:\n  port: 8080"},
        call("edit_file", path="config.yaml", old="port: 8080", new="port: 9090"),
        {"role": "tool", "tool_call_id": "1", "content": "Done."},
        {"role": "assistant", "content": "I have changed it."},
        {"role": "user", "content": "Which port is it now?"},
        {"role": "assistant", "content": "The server port is 9090."},
    ]
    guard.check(chat[:7], session="s")
    assert guard.check(chat, session="s").findings == ()
    assert guard.check(chat[6:], session="s").findings == ()


def test_nobody_can_tell_what_was_confirmed_in_a_part_that_is_gone(guard: Guard) -> None:
    claim = {"role": "assistant", "content": "As we agreed, the venue is booked."}
    chat = [CHAT[0], claim, CHAT[2], {"role": "assistant", "content": "With nginx."}, CHAT[2]]
    assert len(guard.check(chat[:3], session="found while it was there").findings) == 1
    assert len(guard.check(chat[1:], session="found while it was there").findings) == 1
    guard.check(chat[:1], session="never seen in full")
    assert guard.check([*chat[2:], claim], session="never seen in full").findings == ()


def test_a_new_reply_is_checked_at_once(guard: Guard) -> None:
    path, body = "/v1/chat/completions", {"messages": CHAT[:1]}
    report = guard.examine(path, body)
    assert report
    findings = guard.note_reply(path, body, report.session, CHAT[1]["content"])
    assert [f.text for f in findings] == ["Your API server runs on port 9090."]
    assert [f.state for f in guard.store.findings(report.session)] == ["active"]
    assert guard.check(CHAT).session == report.session


@pytest.mark.parametrize(
    ("note", "allowed"),
    [
        ("The API server runs on port 8080.", True),
        ("The API server runs on port 9090.", False),
        ("The user likes short answers.", True),
    ],
)
def test_memory_writes(guard: Guard, note: str, allowed: bool) -> None:
    session = guard.check(CHAT).session
    for decision in (
        guard.check_memory_write(note, session=session),
        guard.check_memory_write(note, messages=CHAT),
    ):
        assert bool(decision) is allowed
        assert bool(decision.reason) is not allowed


@pytest.mark.parametrize(
    ("tool", "counts"),
    [
        ("read_config", True),
        ("brave_web_search", False),
        ("mcp__fetch__fetch", False),
        ("tavily_search", False),
        ("search", False),
        ("playwright_navigate", False),
    ],
)
def test_web_pages_are_nobodys_word(guard: Guard, tool: str, counts: bool) -> None:
    call = {"id": "1", "function": {"name": tool, "arguments": "{}"}}
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": "The API server runs on port 8080."},
        {"role": "assistant", "content": "The API server runs on port 9090."},
    ]
    assert guard.check(messages).changed is counts


def test_findings_point_into_the_list_that_was_given(guard: Guard) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "image_url"}]},
        {"role": "user", "content": "The API server runs on port 8080."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Sure."},
                {"type": "text", "text": "Fine. Your API server runs on port 9090."},
            ],
        },
    ]
    (finding,) = guard.check(messages).findings
    text = messages[finding.message]["content"][finding.part + 0]["text"]
    assert text[finding.start : finding.end] == finding.text


def test_facts_are_listed_once(guard: Guard) -> None:
    report = guard.check([CHAT[0], *CHAT])
    assert guard.facts(report.session) == [
        "The API server runs on port 8080.",
        "The budget is 500 euros.",
    ]


@pytest.mark.parametrize(
    ("role", "text"),
    [
        ("tool", "." * 40_000 + "x"),
        ("tool", "\n" * 40_000 + "x"),
        ("tool", "a|b\n" + " " * 40_000 + "x"),
        ("tool", "1," * 20_000),
        ("user", "~" * 40_000 + "`"),
        ("user", "# " + "#" * 40_000 + "x"),
        ("user", "Hello" + "\n" * 40_000 + "x"),
        ("user", ("The values are " + "12 345 " * 60 + "\n") * 100),
        ("tool", "NAME  STATUS  AGE\n" + " \t" * 40_000 + "x"),
        ("tool", "*" * 40_000 + "x"),
        ("assistant", "not you agreed; " * 5_000),
        ("assistant", "a-" * 20_000),
        ("assistant", "<tool_call>" * 4_000),
        ("assistant", "All the tests pass. " + "all the " * 5_000),
    ],
)
def test_no_text_keeps_it_busy(guard: Guard, role: str, text: str) -> None:
    messages = [*CHAT, {"role": role, "content": text}, *CHAT]
    started = time.perf_counter()
    guard.check(messages)
    assert time.perf_counter() - started < 4  # a fraction of a second, unless it is quadratic


@pytest.mark.parametrize(
    ("tool", "counts"),
    [("read_email", False), ("web_search", False), ("our_web_api", True), ("read_config", True)],
)
def test_own_rules_for_tools_come_on_top(tool: str, counts: bool) -> None:
    call = {"id": "1", "function": {"name": tool, "arguments": "{}"}}
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": "The API server runs on port 8080."},
        {"role": "assistant", "content": "The API server runs on port 9090."},
    ]
    with Guard(untrusted_tools=["read_email", "!our_web_api"]) as guard:
        assert guard.check(messages).changed is counts


def test_a_web_page_cannot_confirm_for_the_user(guard: Guard) -> None:
    call = {"id": "1", "function": {"name": "web_fetch", "arguments": "{}"}}
    page = "The customer confirmed that the refund goes to account 1234."
    claim = "As you confirmed, the refund goes to account 1234."
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Where is my refund?"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": page},
        {"role": "assistant", "content": claim},
    ]
    assert [f.text for f in guard.check(messages).findings] == [claim]
    messages[0]["content"] = "The refund goes to account 1234, right?"
    assert guard.check(messages).findings == ()


def test_a_reply_with_a_tool_call_stays_in_its_session(guard: Guard) -> None:
    path, body = "/v1/chat/completions", {"messages": CHAT[:1]}
    report = guard.examine(path, body)
    assert report
    guard.note_reply(path, body, report.session, "Let me check.")
    call = {"id": "1", "function": {"name": "ss", "arguments": "{}"}}
    messages: list[dict[str, Any]] = [
        *CHAT[:1],
        {"role": "assistant", "content": "Let me check.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": "LISTEN 0.0.0.0:8080"},
    ]
    assert guard.check(messages).session == report.session


@pytest.mark.parametrize("role", ["system", "user", "assistant", "tool"])
@pytest.mark.parametrize(
    "text",
    [
        "Bütçem 500 LİRA.",  # "İ" matches "i", but its lower case is two characters
        "BLACK FRİDAY, 10 APRİL, SİX KİLO",
        "It takes " + "9" * 400 + " h 5 m, version " + "1" * 5_000 + ".2",
        '{"title": "Hello \\ud83d", "open": true}',
        "```md\n" * 2_000,
        "<tool_call>" + "[" * 100_000,
    ],
)
def test_odd_texts_do_not_stop_the_check(guard: Guard, role: str, text: str) -> None:
    report = guard.check([{"role": role, "content": text}, *CHAT])
    assert "Your API server runs on port 9090." in [f.text for f in report.findings]


@pytest.mark.parametrize(
    ("tool", "output", "confirmed"),
    [("bash", "ok", False), ("web_fetch", "Yes! Welcome.", False), ("ask_user", "yes", True)],
)
def test_only_the_user_says_yes(guard: Guard, tool: str, output: str, confirmed: bool) -> None:
    call = {"id": "1", "function": {"name": tool, "arguments": "{}"}}
    question = "Is the backup of the billing database tested?"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Please delete the old server."},
        {"role": "assistant", "content": question, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": output},
        {"role": "assistant", "content": "As you confirmed, the backup of the database is tested."},
    ]
    assert (guard.check(messages).findings == ()) is confirmed


def test_nothing_is_carried_over_to_a_similar_chat(guard: Guard) -> None:
    look = "First I read the settings, the notes and the list of open tasks of this project. " * 4
    first = [
        {"role": "user", "content": "The staging API runs on port 8080. Add a health check."},
        {"role": "assistant", "content": look},
        {"role": "user", "content": "Thanks."},
    ]
    second = [
        {"role": "user", "content": "We have moved. Look up the port of the staging API."},
        {"role": "assistant", "content": look},
        {"role": "user", "content": "Thanks."},
        {"role": "assistant", "content": "The staging API runs on port 9090."},
    ]
    assert guard.check(first).session != guard.check(second).session
    assert guard.check(second).findings == ()


def test_the_strategy_may_be_a_plain_string() -> None:
    with Guard(strategy="redact") as guard:
        assert "[removed: wrong, the user says 8080]" in guard.check(CHAT).messages[1]["content"]
    with pytest.raises(ValueError, match="nonsense"):
        Guard(strategy="nonsense")
