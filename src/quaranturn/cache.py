"""Remembers what was found in a text, so that a growing conversation is only read once."""

import threading
from collections import OrderedDict
from collections.abc import Callable
from functools import wraps
from typing import Concatenate, ParamSpec, TypeVar

MAX_CHARACTERS = 6_000_000
_OVERHEAD = 1000  # counted for every entry, so that short texts have a limit as well

P = ParamSpec("P")
R = TypeVar("R")


def remember(function: Callable[Concatenate[str, P], R]) -> Callable[Concatenate[str, P], R]:
    """Like `lru_cache`, but limited by the length of all texts instead of their number.

    The statements in a log file can take a hundred times as much memory as those in a chat message.
    """
    results: OrderedDict[tuple[object, ...], R] = OrderedDict()
    lock = threading.Lock()
    total = 0

    @wraps(function)
    def remembering(text: str, /, *args: P.args, **kwargs: P.kwargs) -> R:
        nonlocal total
        key = (text, *args, *kwargs.items())
        with lock:
            if key in results:
                results.move_to_end(key)
                return results[key]
        result = function(text, *args, **kwargs)
        with lock:
            if key not in results:
                results[key] = result
                total += len(text) + _OVERHEAD
            while total > MAX_CHARACTERS:
                (oldest, *_), _ = results.popitem(last=False)
                total -= len(str(oldest)) + _OVERHEAD
        return result

    return remembering
