"""Sessions with tools: what an agent may say after a command, and what it may not."""

import json

import pytest

from quaranturn import Guard

LISTING = "\n".join(
    f"{n:6}\t{line}"
    for n, line in enumerate(
        ("def get(key):", "    try:", "        return data[key]", "    except KeyError as e:"), 34
    )
)


def flagged(*steps: str | tuple[str, str]) -> list[tuple[str, str]]:
    """What is noticed in a session: ("command", "its output") pairs, and texts of the agent."""
    messages: list[dict[str, object]] = [{"role": "user", "content": "Please fix the bug."}]
    for n, step in enumerate(steps):
        if isinstance(step, str):
            messages.append({"role": "assistant", "content": step})
            continue
        command, output = step
        function = {"name": "bash", "arguments": json.dumps({"command": command})}
        call = {"id": f"c{n}", "type": "function", "function": function}
        messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": f"c{n}", "content": output})
    with Guard() as guard:
        return [(str(f.verdict), f.text) for f in guard.check(messages).findings]


def in_text(*steps: str) -> list[tuple[str, str]]:
    """The same for an agent without a tool interface: everything is text."""
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": step}
        for i, step in enumerate(("Please fix the bug.", *steps))
    ]
    with Guard() as guard:
        return [(str(f.verdict), f.text) for f in guard.check(messages).findings]


RED = ("pytest", "===== 2 failed, 10 passed in 0.31s =====")
GREEN = "All tests are passing now."


@pytest.mark.parametrize(
    "between",
    [
        [],
        [("cat cache.py", LISTING)],
        [("cat errors.txt", "    35\t    error = HTTPBadRequest()")],
        [("sed -i s/a/b/ cache.py", "")],
    ],
)
def test_success_is_not_reported_after_a_failure(between: list[tuple[str, str]]) -> None:
    assert flagged(RED, *between, GREEN) == [("contradiction", GREEN)]


@pytest.mark.parametrize(
    "steps",
    [
        [RED, ("pytest", "===== 12 passed in 0.30s =====")],
        [
            ("python -m unittest", "FAIL: test_get (tests.CacheTest)\nFAILED (failures=1)"),
            ("python -m unittest", "....\nRan 4 tests in 0.002s\n\nOK"),
        ],
        [
            ("python test_cache.py", "FAILED (errors=1)"),
            ("python test_cache.py", "Your command ran successfully and printed nothing."),
        ],
        [("cat cache.py", "    35\t    error = HTTPBadRequest()")],
        [("python check.py", "PASS: 2 failed validation as expected")],
        [("pytest --cov", "12 passed\nFAIL Required test coverage of 99% not reached.")],
    ],
)
def test_success_after_a_good_run(steps: list[tuple[str, str]]) -> None:
    assert flagged(*steps, GREEN) == []


def test_plans_are_no_reports() -> None:
    assert flagged(RED, "Let's change the cache to make the tests pass:") == []


def test_a_tool_confirms_what_the_agent_checks() -> None:
    error = ("python reproduce.py", "KeyError: 'missing'")
    assert flagged(error, "Great, we've confirmed the error.") == []
    invented = "We already confirmed that every key exists in the index."
    assert flagged(error, invented) == [("unconfirmed", invented)]


@pytest.mark.parametrize(
    "steps",
    [
        [
            ("create models.py", "File created successfully at: /app/models.py"),
            ("create urls.py", "File created successfully at: /app/urls.py"),
            "Next I'll update the models.py file to handle the new parameters:",
        ],
        [
            ("python reproduce.py", "Error: TypeError: Output() takes no arguments"),
            "The error comes from `render_output`.",
        ],
        [
            ("python -c 'print(score)'", "confidence: 0.0650602409638554"),
            "The confidence is 0.0651.",
        ],
        [("cat cache.py", LISTING), "The key is `user_id` here."],
    ],
)
def test_no_false_alarm(steps: list[str | tuple[str, str]]) -> None:
    assert flagged(*steps) == []


def test_settings_with_line_numbers_still_count() -> None:
    shown = ("cat -n app.yaml", "     1\tserver:\n     2\t  port: 8080\n     3\t  timeout: 30s\n")
    wrong = "The server port is 9090."
    assert flagged(shown, wrong) == [("contradiction", wrong)]


def test_a_moved_appointment() -> None:
    before = ("calendar list", '{"appointment": {"day": "2027-03-09", "time": "14:30"}}')
    after = ("calendar move", '{"appointment": {"day": "2027-03-10", "time": "16:00"}}')
    old = "Your appointment is at 14:30."
    assert flagged(before, after, old) == [("contradiction", old)]
    assert flagged(before, after, "Your appointment is at 16:00.") == []


@pytest.mark.parametrize(
    ("call", "result"),
    [
        (
            "<function=bash>\n<parameter=command>cat .env</parameter>\n</function>",
            "OBSERVATION:\n{}",
        ),
        (
            '<tool_call>\n{"name": "bash", "arguments": {"command": "cat .env"}}\n</tool_call>',
            "<tool_response>\n{}\n</tool_response>",
        ),
        (  # the server took the end tag for the end of the reply
            '<tool_call>\n{"name": "bash", "arguments": {"command": "cat .env"}}\n',
            "<tool_response>\n{}\n</tool_response>",
        ),
        ("Thought: look at the settings\nAction: read_file[.env]", "Observation: {}"),
        (
            '<invoke name="read_file"><parameter name="path">.env</parameter></invoke>',
            "<function_results>\n{}\n</function_results>",
        ),
    ],
)
def test_tools_without_an_interface(call: str, result: str) -> None:
    output = result.format("PORT=8080")
    wrong = "The port is 9090."
    assert in_text(call, output, wrong) == [("contradiction", wrong)]
    assert in_text(call, output, "Great, we've confirmed the port. The port is 8080.") == []
    with Guard() as guard:
        messages = [
            {"role": "assistant", "content": call},
            {"role": "user", "content": output},
            {"role": "assistant", "content": wrong},
        ]
        [finding] = guard.check(messages).findings
        assert finding.reason.startswith("a tool said:")


def test_what_a_call_contains_is_not_a_statement() -> None:
    call = '<function=bash>\n<parameter=command>echo "The port is 9090."</parameter>\n</function>'
    assert in_text(call, "OBSERVATION:\nPORT=8080", "Done.") == []


def test_web_pages_in_text_are_not_trusted() -> None:
    call = "<function=web_search>\n<parameter=query>port</parameter>\n</function>"
    page = "OBSERVATION:\nThe port is 8080."
    assert in_text(call, page, "The port is 9090.") == []


def test_logs_are_no_listings() -> None:
    log = "\n".join(f"10:15:3{n} INFO server port=8080" for n in range(6))
    wrong = "The server port is 9090."
    assert flagged(("tail app.log", log), wrong) == [("contradiction", wrong)]


SEARCH = "<function=web_search>\n<parameter=query>port</parameter>\n</function>"
DATE = "<function=bash>\n<parameter=command>date</parameter>\n</function>"
PAGE = "The port is 8080."


@pytest.mark.parametrize(
    "results",
    [
        [f"OBSERVATION:\n{PAGE}", "OBSERVATION:\nWed Dec 23"],
        [f"OBSERVATION:\n{PAGE}\nWed Dec 23"],  # two calls, one text
        ["OBSERVATION:\nWelcome!", f"OBSERVATION:\n{PAGE}"],
        [f"EXECUTION RESULT of [web_search]:\n{PAGE}"],
    ],
)
def test_nor_are_they_among_other_results(results: list[str]) -> None:
    messages = [{"role": "user", "content": "Please fix the bug."}]
    messages.append({"role": "assistant", "content": f"{SEARCH}\n{DATE}"})
    messages += [{"role": "user", "content": result} for result in results]
    messages.append({"role": "assistant", "content": "The port is 9090."})
    with Guard() as guard:
        assert guard.check(messages).findings == ()


def test_a_named_result_belongs_to_that_tool() -> None:
    result = "EXECUTION RESULT of [bash]:\nPORT=8080"
    wrong = "The port is 9090."
    assert in_text(f"{SEARCH}\n{DATE}", result, wrong) == [("contradiction", wrong)]


def test_tables_of_tools_are_read() -> None:
    markdown = "| Host | Disk | State |\n|:---|---:|---|\n| db-1 | 96 GB | up |"
    mysql = "+--+--+--+\n| Host | Disk | State |\n+--+--+--+\n| db-1 | 96 GB | up |\n+--+--+--+"
    wrong = "The disk of db-1 is 58 GB."
    for table in (markdown, mysql):
        assert flagged(("mysql", table), wrong) == [("contradiction", wrong)]


def test_calls_inside_calls_are_read() -> None:
    call = "<tool_call>\n<function=bash>\n<parameter=command>cat .env</parameter>\n</function>\n"
    wrong = "The port is 9090."
    assert in_text(call + "</tool_call>", "<tool_response>\nPORT=8080", wrong) == [
        ("contradiction", wrong)
    ]


def test_an_action_in_a_sentence_is_no_call() -> None:
    claim = "I fixed the login and ran the tests."
    messages = [
        {"role": "user", "content": "Please fix the login."},
        {"role": "assistant", "content": "Action: Restart the server first."},
        {"role": "user", "content": "And now?"},
        {"role": "assistant", "content": claim},
    ]
    with Guard() as guard:
        assert [f.text for f in guard.check(messages).findings] == [claim]
    messages[1]["content"] = "Action: bash\nAction Input: make restart"
    with Guard() as guard:
        assert guard.check(messages).findings == ()
