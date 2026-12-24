import pytest

from quaranturn.text import fingerprint, plain, segments, sentences

MESSAGE = """\
# Setup

Your server runs **on port 8080**. Restart it, e.g. with `systemctl`.

- Timeout: 30 s
- [x] The *backup* is done

| Host | Disk |
|------|------|
| db-1 | 96 GB |

```yaml
port: 8080
```

> We met on Friday.
"""


def test_segments_know_where_they_come_from() -> None:
    found = [(s.kind, s.text, MESSAGE[s.start : s.end]) for s in segments(MESSAGE)]
    assert found == [
        ("sentence", "Your server runs on port 8080.", "Your server runs **on port 8080**."),
        ("sentence", "Restart it, e.g. with `systemctl`.", "Restart it, e.g. with `systemctl`."),
        ("sentence", "Timeout: 30 s", "Timeout: 30 s"),
        ("sentence", "The backup is done", "The *backup* is done"),
        ("row", "db-1 | 96 GB", "| db-1 | 96 GB |"),
        ("code", "port: 8080", "port: 8080"),
    ]


def test_quoted_drafts_are_read_on_request() -> None:
    assert "We met on Friday." not in [s.text for s in segments(MESSAGE)]
    assert "We met on Friday." in [s.text for s in sentences(MESSAGE)]


def test_headings_and_list_items_give_context() -> None:
    text = "## db-1\n\n1. **Storage**\n   - Size: 96 GB\n"
    size = next(s for s in segments(text) if "96" in s.text)
    assert (size.heading, size.topic) == ("db-1", "Storage")


def test_windows_line_endings_do_not_shift_anything() -> None:
    text = "First line.\r\n\r\n- Port: 8080\r\n"
    assert [text[s.start : s.end] for s in segments(text)] == ["First line.", "Port: 8080"]


def test_thoughts_of_the_model_are_no_statements() -> None:
    text = "<think>\nMaybe port 9090?\n</think>\nIt runs on port 8080."
    assert [(s.text, text[s.start : s.end]) for s in segments(text)] == [
        ("It runs on port 8080.", "It runs on port 8080.")
    ]


def test_fingerprint_survives_what_clients_do_to_a_reply() -> None:
    original = "<think>hm</think>The answer  is\n42. "
    assert fingerprint("model", original) == fingerprint("model", "The answer is 42.")
    assert fingerprint("model", "The answer is 42.") != fingerprint("model", "The answer is 43.")
    assert fingerprint("model", "42") != fingerprint("user", "42")


def test_plain_drops_markup_and_invisible_characters() -> None:
    assert plain("**Port**: [8080](http://x.y) \u200bopen\u202e ~~9090~~") == "Port: 8080 open"
    assert plain("snake_case_name stays, _emphasis_ goes") == "snake_case_name stays, emphasis goes"


@pytest.mark.parametrize(
    "text",
    [
        "Port 9090?\n</think>\n\nIt runs on port 8080.",  # the prompt ended in <think>
        "It runs on port 8080.\n<think>\nOr port 9090?",  # cut off
        'It runs on port 8080. <tool_call>{"name": "open", "arguments": 9090}',
        "It runs on port 8080.\n<function=open>\n<parameter=port>9090",
    ],
)
def test_the_first_or_the_last_tag_may_be_missing(text: str) -> None:
    assert [s.text for s in segments(text)] == ["It runs on port 8080."]


@pytest.mark.parametrize("tag", ["`<think>`", "<think>", "</think>", "<tool_call>", "<invoke x>"])
def test_a_tag_that_is_only_mentioned_hides_nothing(tag: str) -> None:
    text = f"I see {tag} in the chat. It runs on port 8080."
    assert [s.text for s in segments(text)][1:] == ["It runs on port 8080."]
