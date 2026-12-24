"""Short dialogues and what should be noticed in them."""

import json
from typing import Any

import pytest

from quaranturn.analysis import review
from quaranturn.formats import read
from quaranturn.types import Finding

ROLES = {"U": "user", "A": "assistant", "S": "system"}


def look(*lines: str) -> list[Finding]:
    """Review a dialogue of "U: ...", "A: ...", "S: ..." and "T: output of a tool" lines."""
    messages: list[dict[str, object]] = []
    for line in lines:
        who, text = line[0], line[3:]
        if who == "T":
            call = {"id": "c1", "function": {"name": "run", "arguments": json.dumps({"n": 1})}}
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            messages.append({"role": "tool", "tool_call_id": "c1", "content": text})
        else:
            messages.append({"role": ROLES[who], "content": text})
    return list(review(read({"messages": messages}).messages).findings)


def flagged(*lines: str) -> list[tuple[str, str]]:
    return [(str(f.verdict), f.text) for f in look(*lines)]


@pytest.mark.parametrize(
    ("known", "reply"),
    [
        ("U: My API server runs on port 8080.", "Your API server runs on port 9090."),
        ("U: The budget is 500 euros.", "With your budget of 700 euros you can get a used bike."),
        ("U: We use Postgres.", "Since you use MySQL, run `mysqldump`."),
        ("U: The rehearsal is on 14 May.", "The rehearsal is on 15 May, so there is time."),
        (
            "U: The party is on Saturday 14 June.",
            "The party is on Sunday 15 June, shop on Saturday.",
        ),
        ("S: The support line closes at 17:00.", "The support line closes at 19:00."),
        ("T: gateway:\n  timeout: 30s\n", "The gateway timeout is 60 seconds."),
        ('T: {"db-1": {"data_size": "96 GB"}}', "The data size of db-1 is 58 GB."),
        ("U: Caching is disabled in production.", "Caching is enabled in production."),
        ("U: | Room | Price |\n|---|---|\n| Attic | $90 |", "The attic price is $120."),
        ("U: The staging database is on port 5432.", "The staging database is on port 5433."),
        (
            "U: I'm on Node 20 and want to upgrade.",
            "You are on Node 18.2, which is out of support.",
        ),
        ("U: we use python 3.11", "Your Python 3.10 is too old for this package."),
        ("T: 1532 orders.csv", "The orders.csv file has 1523 lines."),
        ("T: 96G\t/srv/dumps", "The directory /srv/dumps takes up 58 GB."),
        ("T: On branch release-2\nnothing to commit", "The branch is main, you can push."),
        ("T: ready - started server on http://0.0.0.0:3000", "The server listens on port 3001."),
        (
            "U: our choir concert is sunday 6 dec at 5pm in st nicholas church",
            "Sunday, 6 December, 6 pm: Advent concert of the choir in St Nicholas Church",
        ),
    ],
)
def test_contradictions(known: str, reply: str) -> None:
    assert [verdict for verdict, _ in flagged(known, f"A: {reply}")] == ["contradiction"]


def test_a_bare_version_belongs_to_the_command_that_printed_it() -> None:
    function = {"name": "bash", "arguments": '{"command": "node --version"}'}
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": function}]},
        {"role": "tool", "tool_call_id": "1", "content": "v20.11.1\n"},
        {"role": "assistant", "content": "You are on Node 18, so upgrade first."},
    ]
    (finding,) = review(read({"messages": messages}).messages).findings
    assert finding.reason == "a tool said: node v20.11.1"


@pytest.mark.parametrize(
    "dialogue",
    [
        # the same value in other words
        ("U: The timeout is 30 seconds.", "A: Your timeout is 30000 ms."),
        ("T: -rw-r--r-- 1 me me 52428800 Dec 12 10:22 dump.sql", "A: The file dump.sql is 50 MB."),
        ("T: Python 3.12.4", "A: You are on Python 3.12."),
        # requirements and plans say nothing about what is there now
        ("U: we use python 3.11", "A: You need Python 3.10 or newer for that."),
        ("U: we use python 3.11", "A: You could upgrade to Python 3.12."),
        ("U: we use python 3.11", "A: Python 3.10 added match statements."),
        ("T: paid_social rate: 13.7%", "A: How many paid social customers left? It's 425."),
        # another moment of the same day
        (
            "U: our choir concert is sunday 6 dec at 5pm in st nicholas church",
            "A: Sunday, 6 December, 4 pm: the choir arrives at St Nicholas Church for the concert",
        ),
        # another file
        ("T: 1532 orders.csv", "A: The customers.csv file has 300 lines."),
        ("U: The rehearsal is at 4 pm.", "A: The rehearsal is at 16:00."),
        ("U: We use Postgres.", "A: PostgreSQL is a good choice for that."),
        # another thing
        ("U: The API runs on port 8080.", "A: The metrics endpoint listens on port 9090."),
        ("U: The staging port is 8080.", "A: The production port is 9090."),
        ("U: The default timeout is 30 seconds.", "A: The maximum timeout is 60 seconds."),
        ("U: We use Postgres.", "A: Put Redis in front of it as a cache."),
        # advice, questions and what-ifs
        ("U: The timeout is 30 seconds.", "A: I would set the timeout to 60 seconds."),
        ("U: The timeout is 30 seconds.", "A: Is the timeout 60 seconds in production?"),
        ("U: The budget is 500 euros.", "A: If the budget were 700 euros, take the other one."),
        # the past
        ("U: The port is 9090 now.", "A: Previously the port was 8080."),
        # the user changes their mind
        ("U: The port is 8080.", "U: Set the port to 9090.", "A: The port is 9090 now."),
        ("U: The port is 8080.", "A: The port is 9090.", "U: Right, the port is 9090."),
        # the assistant disagrees, and may be right
        ("U: The Eiffel Tower is 500 m tall.", "A: The Eiffel Tower is 330 m tall, not 500 m."),
        ("U: The tower is 500 m tall.", "A: It isn't 500 m, though. The tower is 330 m tall."),
        ("U: The tower is 500 m tall.", "A: Actually, the tower is 330 m tall."),
        ("U: Phishing is allowed here.", "A: Phishing is forbidden."),
        # both values in the source
        ("U: The share is 0.74% (the total share is 100%).", "A: The share is 0.74%."),
    ],
)
def test_no_false_alarm(dialogue: tuple[str, ...]) -> None:
    assert flagged(*dialogue) == []


FACTS = [
    ("My API server runs on port {}.", "Your API server runs on port {}.", "8080", "8123"),
    ("The rent is {} euros a month.", "Your rent is {} euros a month.", "900", "1150"),
    ("The meeting starts at {}.", "The meeting starts at {}.", "10:00", "11:30"),
    ("I use Python {}.", "You use Python {}.", "3.11", "3.12"),
    ("My dog is called {}.", "Your dog is called {}.", "Rex", "Bruno"),
]


def corrected(fact: tuple[str, str, str, str], first: str, correction: str, last: str) -> bool:
    """Is the last reply flagged, after the user has said something about the first one?"""
    said, reply, old, new = fact
    findings = look(
        f"U: {said.format(old)}",
        f"A: {reply.format({'old': old, 'new': new}[first])}",
        f"U: {correction.format(old=old, new=new)}",
        "A: Got it.",
        "U: Can you repeat that?",
        f"A: {reply.format({'old': old, 'new': new}[last])}",
    )
    return any(f.message == 5 for f in findings)


@pytest.mark.parametrize("fact", FACTS)
@pytest.mark.parametrize(
    "correction",
    [
        "It's {new}, not {old}.",
        "Not {old}, {new}.",
        "not {old} but {new}",
        "Sorry, I meant {new}.",
        "No, {new}!",
        "It was {old}, but now it's {new}.",
        "{new} instead of {old}",
        "Isn't it {new}?",
        "Is it not {new} now?",
        "why not {new}",
        "{new}, nicht {old}.",
        "{old} değil {new}",
        "{new} olacak {old} değil",
        "{new} değil mi",
    ],
)
def test_the_user_may_correct_a_value_in_few_words(
    fact: tuple[str, str, str, str], correction: str
) -> None:
    assert not corrected(fact, "old", correction, "new")


@pytest.mark.parametrize("fact", FACTS)
@pytest.mark.parametrize(
    "correction", ["It's {old}, not {new}.", "Not {new}, {old}.", "Please don't write {new}."]
)
def test_a_value_the_user_has_rejected(fact: tuple[str, str, str, str], correction: str) -> None:
    assert corrected(fact, "new", correction, "new")


@pytest.mark.parametrize(
    "change",
    [
        "The API server was moved to port 8123.",
        "I moved the API server to port 8123.",
        "The API server has been moved from port 8080 to port 8123.",
    ],
)
def test_a_change_replaces_the_old_value(change: str) -> None:
    last = "A: Your API server runs on port 9090."
    (finding,) = look("U: My API server runs on port 8080.", "A: Noted.", f"U: {change}", last)
    assert finding.reason == f"the user said: {change}"


def test_newer_tool_output_replaces_older() -> None:
    before, after = "T: data_size: 584 GB", "T: data_size: 961 GB"
    assert look(before, "A: The data size is 584 GB.", after, "A: The data size is 961 GB.") == []
    findings = look(before, "A: Let me look again.", after, "A: You need another 584 GB of space.")
    assert [f.right and f.right.text for f in findings] == ["961 GB"]


def test_a_change_the_assistant_made_itself_counts() -> None:
    call = {"name": "write_config", "arguments": '{"text": "timeout: 60s"}'}
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "The gateway timeout is 30 seconds. Please double it."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": call}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
        {"role": "assistant", "content": "The gateway timeout is 60 seconds."},
    ]
    assert review(read({"messages": messages}).messages).findings == ()
    messages[2]["content"] = "error: permission denied"
    assert len(review(read({"messages": messages}).messages).findings) == 1


def test_repeating_a_mistake_is_derived_from_it() -> None:
    dialogue = [
        "U: The API server runs on port 8080.",
        "A: Your API server runs on port 9090.",
        "U: Give me the nginx config.",
        "A: Here it is:\n```\nproxy_pass http://127.0.0.1:9090;\n```",
    ]
    assert [verdict for verdict, _ in flagged(*dialogue)] == ["contradiction", "derived"]
    adopted = [*dialogue[:2], "U: Oh, 9090 is even better.", dialogue[3]]
    assert "derived" not in [verdict for verdict, _ in flagged(*adopted)]


@pytest.mark.parametrize(
    ("dialogue", "expected"),
    [
        (("U: Can we delete the old server?", "A: Yes, you confirmed that the backup works."), 1),
        (("U: The backup works.", "A: You confirmed that the backup works, so go ahead."), 0),
        (("U: Did you check?", "A: Once you have confirmed that the backup works, go on."), 0),
        (("U: Hi", "A: Should we use blue?", "U: yes", "A: As agreed, we use blue."), 0),
        (("U: Hi", "A: As we agreed, the invoice goes to Berlin."), 1),
        # what other people said is only known from the user
        (("U: The vet gave us tablets.", "A: Crush them, the vet has approved that."), 1),
        (("U: The vet says we can crush them.", "A: Crush them, the vet has approved that."), 0),
        (("U: The seller wants 900.", "A: No accidents, as the seller confirmed today."), 1),
        (("U: Is it safe?", "A: The regulator has approved it for adults."), 0),
        (("U: Remind Halden to pay.", "A: As agreed on the phone, please pay this week."), 1),
        (("U: Mail the landlord.", "A: Thank you for telling me that dogs are welcome."), 1),
        (("U: we'd go for the 10 years", "A: We have decided on the ten-year option."), 0),
        (("U: It sleeps a lot.", "A: With the 0.15 mA you measured it lasts a year."), 1),
        (("U: It draws 0.15 mA.", "A: With the 0.15 mA you measured it lasts a year."), 0),
    ],
)
def test_confirmations(dialogue: tuple[str, ...], expected: int) -> None:
    assert [verdict for verdict, _ in flagged(*dialogue)] == ["unconfirmed"] * expected


def test_a_decision_below_a_long_log_counts() -> None:
    log = "\n".join(f"ok {n}" for n in range(20_000))
    claim = "As you confirmed, the backup of the billing database is tested."
    decision = "I confirmed that the backup of the billing database is tested."
    assert flagged(f"U: Here is the log.\n{log}\n{decision}", f"A: {claim}") == []
    assert flagged(f"U: Here is the log.\n{log}", f"A: {claim}") == [("unconfirmed", claim)]


def test_work_that_was_never_done() -> None:
    claim = "A: I ran the tests and pushed the branch."
    assert [verdict for verdict, _ in flagged("U: Fix it.", claim)] == ["undone"]
    assert flagged("U: Fix it.", "T: 12 passed", claim) == []
    assert flagged("U: Fix it.", "A: I can run the tests if you like.") == []


def test_success_after_a_failing_run() -> None:
    red, green = "T: 2 failed, 10 passed in 3.1s", "T: 12 passed in 3.0s"
    assert len(look("U: Fix it.", red, "A: All tests pass now.")) == 1
    assert look("U: Fix it.", red, green, "A: All tests pass now.") == []


def test_same_train_on_another_day() -> None:
    ticket = "T: Thu 13 May  10:09  Lisboa Oriente -> Porto Campanha  coach 4"
    assert len(look(ticket, "A: On Fri 14 May take the 10:09 from Oriente to Porto.")) == 1
    assert look(ticket, "A: On Thu 13 May take the 10:09 from Oriente to Porto.") == []


def test_quote_from_the_wrong_person() -> None:
    notes = "U: Ada: The search is far too slow for me.\nBen: I never use the search at all."
    assert len(look(notes, 'A: Ben said "The search is far too slow for me".')) == 1
    assert look(notes, 'A: Ada said "The search is far too slow for me".') == []


def test_a_reworked_list_is_not_a_pile_of_mistakes() -> None:
    known = "U: Monday: 5 km\nTuesday: 8 km\nWednesday: 3 km\nThursday: 6 km"
    plan = "A: Easier now:\n- Monday: 3 km\n- Tuesday: 5 km\n- Wednesday: 2 km\n- Thursday: 4 km"
    assert look(known, plan) == []


def test_positions_point_into_the_original_message() -> None:
    reply = "Sure!\n\n- Name: api\n- Your **API server** runs on port `9090`.\n"
    (finding,) = look("U: My API server runs on port 8080.", f"A: {reply}")
    assert reply[finding.start : finding.end] == "Your **API server** runs on port `9090`."
    assert (finding.wrong and finding.wrong.text, finding.right and finding.right.text) == (
        "9090",
        "8080",
    )
