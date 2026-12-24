import pytest

from quaranturn.values import find_values, parse_value, same_value


def values(text: str) -> list[tuple[str, str]]:
    return [(m.value.kind, m.value.text) for m in find_values(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("listens on port 8080", [("number", "8080")]),
        ("a timeout of 30 seconds", [("duration", "30 seconds")]),
        ("costs €1,250.50 or $900", [("money", "€1,250.50"), ("money", "$900")]),
        ("on Friday 14 May at 10:09", [("date", "Friday 14 May"), ("time", "10:09")]),
        ("the disk has 58 GB free", [("size", "58 GB")]),
        ("up 12% since v1.4.2", [("percent", "12%"), ("version", "v1.4.2")]),
        ("bake at 180 °C", [("temperature", "180 °C")]),
        ("edit /etc/nginx/nginx.conf", [("path", "/etc/nginx/nginx.conf")]),
        (r"edit C:\Users\ada\app.toml now", [("path", r"C:\Users\ada\app.toml")]),
        ("we use Postgres here", [("name", "Postgres")]),
        ("see https://example.org/a?b=1.", [("url", "https://example.org/a?b=1")]),
        ("four of them", [("number", "four")]),
        ("nothing to see here", []),
    ],
)
def test_finding_values(text: str, expected: list[tuple[str, str]]) -> None:
    assert values(text) == expected


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("30 seconds", "30s"),
        ("30000 ms", "30 s"),
        ("1.5 hours", "90 minutes"),
        ("$1,200", "1200 dollars"),
        ("4 pm", "16:00"),
        ("14 May", "May 14th"),
        ("2026-05-14", "14 May 2026"),
        ("Postgres", "postgresql"),
        ("k8s", "Kubernetes"),
        ("v3.11", "3.11.4"),
        ("four", "4"),
        ("1 TB", "1000 GB"),
        ("8080", "8,080"),
        ("0.0650602409638554", "0.0651"),
        ("0.95", "0.9476"),
    ],
)
def test_equal_values_in_different_words(a: str, b: str) -> None:
    left, right = parse_value(a), parse_value(b)
    assert left and right
    assert same_value(left, right) is True
    assert same_value(right, left) is True


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("30 seconds", "30 minutes"),
        ("$1200", "$1300"),
        ("16:00", "14:30"),
        ("14 May", "15 May"),
        ("PostgreSQL", "MySQL"),
        ("3.11", "3.12"),
        ("8080", "9090"),
        ("8080", "8081"),
        ("2025", "2026"),
        ("1250 euros", "1255 euros"),
        ("58 GB", "96 GB"),
    ],
)
def test_values_that_exclude_each_other(a: str, b: str) -> None:
    left, right = parse_value(a), parse_value(b)
    assert left and right
    assert same_value(left, right) is False


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("30 seconds", "$30"),  # different kinds
        ("$20", "€20"),  # an exchange rate is needed
        ("PostgreSQL", "Redis"),  # a database and a cache live side by side
        ("Friday", "14 May"),  # may be the same day
    ],
)
def test_values_that_cannot_be_compared(a: str, b: str) -> None:
    left, right = parse_value(a), parse_value(b)
    assert left and right
    assert same_value(left, right) is None


def test_long_text_with_many_values_is_fast_enough_to_finish() -> None:
    text = " ".join(f"item{i} costs {i} dollars and takes {i} minutes." for i in range(20_000))
    assert len(find_values(text)) >= 40_000
