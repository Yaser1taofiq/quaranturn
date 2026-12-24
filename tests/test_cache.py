from concurrent.futures import ThreadPoolExecutor

import pytest

from quaranturn import cache


def test_a_text_is_read_once() -> None:
    read: list[tuple[str, int]] = []

    @cache.remember
    def length(text: str, extra: int = 0) -> int:
        read.append((text, extra))
        return len(text) + extra

    assert [length("abc"), length("abc"), length("abc", 1), length("abc", extra=1)] == [3, 3, 4, 4]
    assert read == [("abc", 0), ("abc", 1), ("abc", 1)]


def test_the_oldest_texts_are_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache, "MAX_CHARACTERS", 10_000)
    read: list[str] = []

    @cache.remember
    def first_letter(text: str) -> str:
        read.append(text[0])
        return text[0]

    a, b, c = (letter * 3000 for letter in "abc")
    for text in (a, b, a, c, a, b):
        first_letter(text)
    assert read == ["a", "b", "c", "b"]
    assert first_letter("d" * 20_000) == "d"  # too long to be kept, but no problem


def test_it_can_be_used_from_several_threads() -> None:
    double = cache.remember(lambda text: text * 2)
    texts = [str(n % 50) for n in range(2000)]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(double, texts)) == [text * 2 for text in texts]
