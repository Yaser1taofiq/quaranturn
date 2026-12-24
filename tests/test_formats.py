import json
from typing import Any

import pytest

from quaranturn.formats import Edit, add_to_system, apply, read, read_reply
from quaranturn.types import Origin


def view(messages: list[dict[str, Any]]) -> list[tuple[Origin, tuple[str, ...], str]]:
    return [(m.origin, m.texts, m.source) for m in read({"messages": messages}).messages]


def test_openai_tool_results_belong_to_their_call() -> None:
    calls = [
        {"id": "a", "type": "function", "function": {"name": "disk", "arguments": '{"h": 1}'}},
        {"id": "b", "type": "function", "function": {"name": "disk", "arguments": '{"h": 2}'}},
    ]
    messages: list[dict[str, Any]] = [
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Space?"}, {"type": "image_url"}]},
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "b", "content": "2 GB"},
        {"role": "tool", "tool_call_id": "a", "content": "1 GB"},
    ]
    assert view(messages) == [
        (Origin.SYSTEM, ("Be brief.",), ""),
        (Origin.USER, ("Space?",), ""),
        (Origin.MODEL, (), ""),
        (Origin.EVIDENCE, ("2 GB",), 'disk {"h": 2}'),
        (Origin.EVIDENCE, ("1 GB",), 'disk {"h": 1}'),
    ]


def test_ollama_tool_results_come_in_order() -> None:
    calls = [{"function": {"name": n, "arguments": {"city": n}}} for n in ("one", "two")]
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "content": "11 degrees"},
        {"role": "tool", "content": "22 degrees"},
    ]
    assert [source for _, _, source in view(messages)] == [
        "",
        'one {"city": "one"}',
        'two {"city": "two"}',
    ]


def test_anthropic_blocks() -> None:
    body = {
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [
            {"role": "user", "content": "Space?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me look."},
                    {"type": "tool_use", "id": "t1", "name": "disk", "input": {"h": 1}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "1 GB"},
                    {"type": "text", "text": "And?"},
                ],
            },
        ],
    }
    conversation = read(body)
    assert [(m.origin, m.texts, m.source) for m in conversation.messages] == [
        (Origin.SYSTEM, ("Be brief.",), ""),
        (Origin.USER, ("Space?",), ""),
        (Origin.MODEL, ("Let me look.",), ""),
        (Origin.EVIDENCE, ("1 GB",), 'disk {"h": 1}'),
        (Origin.USER, ("And?",), ""),
    ]
    assert conversation.paths[3] == (("messages", 2, "content", 0, "content"),)


def test_responses_api() -> None:
    body = {
        "instructions": "Be brief.",
        "input": [
            {"role": "user", "content": "Space?"},
            {"type": "function_call", "call_id": "c", "name": "disk", "arguments": '{"h": 1}'},
            {"type": "function_call_output", "call_id": "c", "output": "1 GB"},
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Plenty."}],
            },
        ],
    }
    conversation = read(body)
    assert [(m.origin, m.texts, m.source) for m in conversation.messages] == [
        (Origin.SYSTEM, ("Be brief.",), ""),
        (Origin.USER, ("Space?",), ""),
        (Origin.MODEL, (), ""),
        (Origin.EVIDENCE, ("1 GB",), 'disk {"h": 1}'),
        (Origin.MODEL, ("Plenty.",), ""),
    ]
    changed = apply(body, [Edit(conversation.paths[4][0], 0, 6, "Little")])
    assert changed["input"][4]["content"][0]["text"] == "Little."
    assert add_to_system("/v1/responses", body, "X")["instructions"] == "Be brief.\n\nX"


def test_half_a_surrogate_pair_is_not_an_obstacle() -> None:
    body = json.loads('{"messages": [{"role": "user", "content": "cut off \\ud83e"}]}')
    assert read(body).messages[0].texts == ("cut off \ufffd",)


def test_odd_messages_are_skipped() -> None:
    odd: list[Any] = [
        1,
        {},
        {"role": "user"},
        {"role": "user", "content": 5},
        {"role": "alien", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": "?"},
        {"role": "user", "content": [None, {"type": "text"}, {"type": "text", "text": None}]},
    ]
    assert view(odd) == []


def test_edits_leave_the_original_alone() -> None:
    body = {"messages": [{"role": "assistant", "content": "one two three", "extra": {"k": [1]}}]}
    where = ("messages", 0, "content")
    changed = apply(body, [Edit(where, 0, 3, "1"), Edit(where, 8, 13, "3")])
    assert changed == {
        "messages": [{"role": "assistant", "content": "1 two 3", "extra": {"k": [1]}}]
    }
    assert body["messages"][0]["content"] == "one two three"


def test_there_is_only_ever_one_system_message() -> None:
    chat = "/v1/chat/completions"
    user = {"role": "user", "content": "hi"}
    added = add_to_system(chat, {"messages": [user]}, "X")
    assert added["messages"] == [{"role": "system", "content": "X"}, user]
    again = add_to_system(chat, added, "Y")
    assert again["messages"] == [{"role": "system", "content": "X\n\nY"}, user]
    assert add_to_system("/v1/messages", {"messages": [user]}, "X")["system"] == "X"


def lines(*events: dict[str, Any], prefix: str = "") -> bytes:
    return b"".join(f"{prefix}{json.dumps(e)}\n\n".encode() for e in events)


@pytest.mark.parametrize(
    "data",
    [
        lines({"choices": [{"message": {"content": "Hi there"}, "finish_reason": "stop"}]}),
        lines(
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"content": "Hi"}}]},
            {"choices": [{"delta": {"content": " there"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            prefix="data: ",
        ),
        lines({"choices": [{"delta": {"content": "Hi there"}}]}, prefix="data:")
        + b"data:[DONE]\n\n",
        lines(
            {"message": {"role": "assistant", "content": "Hi"}, "done": False},
            {"message": {"role": "assistant", "content": " there"}, "done": True},
        ),
        json.dumps({"choices": [{"message": {"content": "Hi there"}, "finish_reason": "stop"}]},
                   indent=2).encode(),
        lines({"type": "message", "content": [{"type": "text", "text": "Hi there"}]}),
        lines(
            {"type": "message_start", "message": {"content": []}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " there"}},
            {"type": "message_stop"},
            prefix="data: ",
        ),
        lines(
            {
                "object": "response",
                "output": [
                    {"type": "reasoning", "summary": []},
                    {"type": "message", "content": [{"type": "output_text", "text": "Hi there"}]},
                ],
            }
        ),
        lines(
            {"type": "response.created", "response": {"object": "response", "output": []}},
            {"type": "response.output_text.delta", "delta": "Hi"},
            {"type": "response.output_text.delta", "delta": " there"},
            {"type": "response.completed", "response": {"object": "response"}},
            prefix="data: ",
        ),
    ],
    ids=[
        "openai", "openai-stream", "only-done", "ollama-stream", "openai-indented",
        "anthropic", "anthropic-stream", "responses", "responses-stream",
    ],
)  # fmt: skip
def test_the_text_of_a_reply(data: bytes) -> None:
    assert read_reply(data) == "Hi there"


@pytest.mark.parametrize(
    "data",
    [
        b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\ndata: {"choi',
        b'{"error": {"message": "model not found"}}',
        b"<html>",
        b"[1, 2]",
        b"",
    ],
)
def test_incomplete_replies_are_ignored(data: bytes) -> None:
    assert read_reply(data) is None


def test_a_result_without_its_call_may_be_a_web_page() -> None:
    chat = [{"role": "tool", "tool_call_id": "gone", "content": "x"}]
    block = {"type": "tool_result", "tool_use_id": "gone", "content": "x"}
    output = {"type": "function_call_output", "call_id": "gone", "output": "x"}
    for body in (
        {"messages": chat},
        {"messages": [{"role": "user", "content": [block]}]},
        {"messages": None, "input": [output]},
    ):
        assert [m.origin for m in read(body).messages] == [Origin.OUTSIDE]
    assert read({"messages": [{"role": "tool", "content": "x"}]}).messages[0].origin == "evidence"
