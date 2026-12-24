import pytest

from quaranturn.claims import Claim, Context, Mood, extract, make_about
from quaranturn.structured import read_data
from quaranturn.values import text_value


def claims(sentence: str, *, user: bool = True) -> list[Claim]:
    return extract(sentence, Context(), user=user)


def topic(words: str) -> frozenset[str]:
    return make_about(words.split(), text_value(""))[0]


@pytest.mark.parametrize(
    ("sentence", "about", "value"),
    [
        ("The API server listens on port 8080.", "api server port", "8080"),
        ("My budget is 500 euros.", "budget", "500 euros"),
        ("The gateway has a timeout of 30 seconds.", "gateway timeout", "30 seconds"),
        ("Our database is Postgres.", "", "Postgres"),
        ("The branch is called release-2.", "branch", "release-2"),
        ("The meeting starts at 16:00.", "meeting start", "16:00"),
        ("We run Python 3.11.", "python", "3.11"),
    ],
)
def test_statements(sentence: str, about: str, value: str) -> None:
    assert (topic(about), value) in [(c.about, c.value.text) for c in claims(sentence)]


@pytest.mark.parametrize(
    "sentence",
    [
        "Is the server on port 8080?",
        "If the timeout were 60 seconds, requests would pile up.",
        "x = 5",
        "Suppose the budget is 900 euros.",
        "for (i = 0; i < 10; i++) {",
    ],
)
def test_no_statement_by_the_assistant(sentence: str) -> None:
    assert claims(sentence, user=False) == []


@pytest.mark.parametrize(
    ("sentence", "mood"),
    [
        ("The port is 8080.", Mood.FACT),
        ("Set the port to 9090.", Mood.REQUEST),
        ("I changed the port to 9090.", Mood.CHANGE),
        ("Previously the port was 8080.", Mood.PAST),
    ],
)
def test_mood(sentence: str, mood: Mood) -> None:
    assert [c.mood for c in claims(sentence)] == [mood]


def test_environment_and_limits_are_kept_apart() -> None:
    (staging,) = claims("The staging port is 9090.")
    (maximum,) = claims("The maximum timeout is 60 seconds.")
    assert set(staging.about) == set(topic("port")) and set(staging.scope) == {"staging"}
    assert set(maximum.about) == set(topic("timeout")) and set(maximum.scope) == {"maximum"}


def test_switches() -> None:
    (caching,) = claims("Caching is disabled.")
    (enabled,) = claims("Caching is enabled.")
    assert caching.about == enabled.about
    assert caching.value.key != enabled.value.key


def data(text: str) -> set[tuple[frozenset[str], str]]:
    return {(claim.about, claim.value.text) for _, claim in read_data(text)[0]}


@pytest.mark.parametrize(
    "text",
    [
        '{"server": {"port": 8080}}',
        "server:\n  port: 8080\n",
        "[server]\nport = 8080\n",
        "SERVER_PORT=8080\n",
        "$ run server --port 8080",
    ],
)
def test_the_same_setting_in_five_notations(text: str) -> None:
    assert data(text) == {(topic("server port"), "8080")}


def test_units_in_names() -> None:
    (claim,) = [c for _, c in read_data('{"timeout_ms": 30000}')[0]]
    assert claim.value.kind == "duration"
    assert claim.value.key[0] == 30


def test_command_line_tables() -> None:
    text = (
        "NAME      READY   STATUS    AGE\n"
        "web-1     1/1     Running   3d\n"
        "db-1      1/1     Running   9d\n"
    )
    assert data(text) >= {(topic("web-1 age"), "3d"), (topic("db-1 age"), "9d")}


def test_listening_sockets() -> None:
    line = 'LISTEN 0 511 0.0.0.0:3000 0.0.0.0:* users:(("node",pid=812,fd=19))'
    assert data(line) == {(topic("node port"), "3000")}


@pytest.mark.parametrize(
    ("line", "about", "value"),
    [
        ("Python 3.12.4", "python", "3.12.4"),
        ("psql (PostgreSQL) 16.3", "psql", "16.3"),
        ("Docker version 27.1.1, build 6312585", "docker", "27.1.1"),
        ("go version go1.23.1 linux/amd64", "go", "1.23.1"),
        ("nginx version: nginx/1.27.2", "nginx", "1.27.2"),
        ("├── httpx v0.27.2", "httpx", "0.27.2"),
        ("httpx==0.27.2", "httpx", "0.27.2"),
        ("httpx                  0.27.2", "httpx", "0.27.2"),
        ("96G\t/var/lib/postgresql", "postgresql", "96 GB"),
        ("-rw-r--r-- 1 me me 1.5M Dec 12 10:22 dump.sql", "dump.sql", "1.5 MB"),
        ("  1532 orders.csv", "orders.csv lines", "1532"),
        ("On branch release-2", "branch", "release-2"),
        ("Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)", "port", "8000"),
    ],
)
def test_what_common_commands_print(line: str, about: str, value: str) -> None:
    assert data(line) == {(topic(about), value)}


def test_prose_in_tool_output_is_returned() -> None:
    facts, prose = read_data("Deploy finished without errors.\nport: 8080\n")
    assert prose == "Deploy finished without errors."
    assert len(facts) == 1


def test_broken_or_huge_input_is_harmless() -> None:
    assert read_data("[" * 50_000)[0] == []
    assert read_data("{not json")[0] == []
    assert len(read_data("\n".join(f"key{i}: {i}" for i in range(50_000)))[0]) < 5_000
