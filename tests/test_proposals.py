"""What counts as a proposal, and as an answer to one."""

import pytest

from quaranturn.proposals import goes_along, picks, proposals, reports_change


@pytest.mark.parametrize(
    ("text", "value", "about"),
    [
        ("Change the port of your API server to 9090.", "9090", {"api", "port", "server"}),
        ("The easiest fix is to run the API server on port 9090.", "9090", {"api", "server"}),
        ("Your API server could use port 9090.", "9090", {"api", "port", "server"}),
        ("Use port 9090 for the API server.", "9090", {"api", "port", "server"}),
        ("I'd change the port from 8080 to 9090.", "9090", {"port"}),
        ("Do you want me to move the dinner to 13 June?", "13 June", {"dinner"}),
        ("I suggest raising the budget to 700 euros.", "700 euros", {"budget"}),
        ("How about 3 pm?", "3 pm", set()),
        ("A budget of 700 euros would be more realistic.", "700 euros", {"budget"}),
        ("Let's switch the shop to PostgreSQL.", "PostgreSQL", {"shop"}),
        ("You could enable caching on the staging server.", "enable", {"cach"}),
        ("Start the API server with `--port=9090`.", "--port=9090", {"api", "server"}),
    ],
)
def test_proposals(text: str, value: str, about: set[str]) -> None:
    first = proposals(text)[0]
    assert (first.values[0].text, set(first.about)) == (value, about)


@pytest.mark.parametrize(
    "text",
    [
        "Your API server runs on port 9090.",
        "I started the API server on port 9090.",
        "It has to run on port 9090.",
        "Do not move the meeting to 3 pm.",
        "Shall I write the nginx config for your API server on port 9090?",
        "Let's use the 700 euros for a laptop.",
        "I can send Anna a reminder that the meeting starts at 3 pm.",
        "The gateway has a timeout of 60 seconds, that is better than nothing.",
        "To make it run on port 9090, you need root.",
        "Never simply set the port to 9090.",
        "Let me check whether your budget of 700 euros is enough.",
    ],
)
def test_no_proposals(text: str) -> None:
    assert proposals(text) == ()


@pytest.mark.parametrize(
    ("answer", "agrees"),
    [
        ("yes please", True),
        ("Done, what's next?", True),
        ("I changed it, what now?", True),
        ("No problem, I'll do that.", True),
        ("Done. The old one was too high anyway.", True),
        ("It says: cannot find module express", True),
        ("How do I do that?", True),
        ("Ok, no problem.", True),
        ("Done. No errors so far.", True),
        ("No, go ahead.", True),
        ("Yes, and keep the rest as it is.", True),
        ("Not a bad idea.", True),
        ("No, leave it.", False),
        ("Yes, but I'd rather keep 500.", False),
        ("Hmm, that is too expensive.", False),
        ("Not sure, let me think about it.", False),
        ("Of course not.", False),
        ("Sorry, no.", False),
        ("I won't.", False),
        ("Thanks, but that is too expensive.", False),
        ("8080 is fine.", False),
        ("Why?", None),
        ("Are you sure?", None),
        ("What would I get for that? Is it faster?", None),
    ],
)
def test_answers(answer: str, agrees: bool | None) -> None:
    assert goes_along(answer) is agrees


def test_where_a_proposal_starts() -> None:
    [first] = proposals("Your server runs on port 9090, so use port 9090 in nginx.")
    assert first.start == 34


def test_reported_changes() -> None:
    assert reports_change("Done, what's next?")
    assert reports_change("ok I changed it")
    assert not reports_change("What do I have to do?")


def test_choices() -> None:
    assert picks("Ok, let's take the second one.")
    assert picks("option b please")
    assert not picks("Second, I need a config.")
