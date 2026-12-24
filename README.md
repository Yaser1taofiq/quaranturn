# Quaranturn

Chat models read their own earlier replies as if they were true. Once a model has got a port, a date or a price wrong, it goes on using the wrong one, even if you gave it the right one at the start.

Quaranturn is a small proxy between your chat client and the model server. Before every request it compares what the model has said so far with what you and your tools have said. Where it finds a contradiction, it corrects the history, so that the model does not read its own mistake again.

In this chat the assistant mixed up the port, and nobody noticed:

> **User:** My API server runs on port 8080 and I want to put nginx in front of it.
>
> **Assistant:** Good idea. Nginx can terminate TLS and forward the requests. Your API server runs on port 9090. Do you want a complete config?
>
> **User:** Yes, just the location block with proxy_pass please.

Asked 50 times, Llama 3.2 3B answers with `proxy_pass http://localhost:9090;` 42 times. With Quaranturn in between, it is `proxy_pass http://localhost:8080;` every time.

The checks are plain rules that compare values. They need no second model and no GPU, take about 30 ms for a whole chat, and nothing leaves your machine.

## Install

You need Python 3.11 or newer on Linux, macOS or Windows, and [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io/):

```
uv tool install git+https://github.com/Yaser1taofiq/quaranturn
```

```
pipx install git+https://github.com/Yaser1taofiq/quaranturn
```

## Use

```
quaranturn serve
```

This listens on `http://127.0.0.1:8400` and forwards everything to Ollama on its usual port. For another server, say where it is:

```
quaranturn serve --upstream http://127.0.0.1:8080
```

Then point your client to Quaranturn instead of the model server:

| Client | Setting |
| --- | --- |
| OpenAI SDK, and most programs | base URL `http://127.0.0.1:8400/v1` |
| Ollama | `OLLAMA_HOST=127.0.0.1:8400` (PowerShell: `$env:OLLAMA_HOST = "127.0.0.1:8400"`) |
| Anthropic SDK | base URL `http://127.0.0.1:8400` |

It understands OpenAI's chat completions and responses, Ollama's chat and Anthropic's messages, with and without streaming. Everything else, such as model lists, downloads and embeddings, passes through unchanged. So does every conversation in which nothing was found, unless you have pinned a fact to it.

If you would rather watch first, start it with `--mode observe`. It then reports what it finds and changes nothing.

## What it finds

| | For example |
| --- | --- |
| **contradiction** | You said the budget is 500 euros, the assistant says 700. A tool returned 96 GB, the assistant writes 58 GB. |
| **derived** | A later reply that still uses the 700 euros. |
| **unconfirmed** | "As we agreed, the venue is booked", when nobody agreed to anything. |
| **undone** | "I ran the tests and they all pass", without a single tool call. |

You always win over the model, and what you said last wins over what you said before. Tool results count as evidence, but the output of tools that fetch web pages does not. If the model openly disagrees with you, or calculates something from what you said, it is left alone.

Only the wrong value is replaced if possible. If the rest of the sentence depends on it, the sentence is removed and a note takes its place, such as `[removed: wrong, the user says 500 euros]`.

Your client never sees any of this, so you can look it up:

```
$ quaranturn sessions
SESSION       LAST USED         TURNS  FINDINGS  MODEL
cdc8e8cb5fd0  2026-12-23 06:59  4      1         llama3.2:3b

$ quaranturn show cdc8
e81af4f16f  contradiction
    Your API server runs on port 9090.
    the user said: My API server runs on port 8080 and I want to put nginx in front of it.
```

`quaranturn release e81af4f16f` marks a finding as a false alarm, and the sentence stays in from then on. `quaranturn pin cdc8 "The API server runs on port 8080."` adds a fact that is shown to the model in every request of that session. It counts until you say something else in the chat.

## How well it works

Models do repeat what is wrong in the history. In 48 test conversations the assistant makes a mistake, and the last question can only be answered with the right value. Four small models gave the wrong one in 18 to 36% of their answers. With the mistake taken out by hand, it was 0 to 2%.

Quaranturn finds 10 of these 48 mistakes. In those conversations, this is the share of right answers:

| | Without Quaranturn | With Quaranturn |
| --- | --- | --- |
| LFM2.5 1.2B | 44% | 62% |
| Llama 3.2 3B | 42% | 73% |
| Qwen3 4B | 40% | 98% |
| Qwen3.5 9B | 68% | 96% |

Over all 48 conversations the gain is much smaller: from 48 to 52%, 54 to 60%, 55 to 67% and 70 to 75%. The rules were tuned on 12 of these conversations, and 5 of the 10 mistakes were found there. In a separate test set it found only 3 of 46 mistakes, and 3 of its 6 alarms were false.

So do not expect it to find everything. It is at its best when a value was stated as plainly as in the example above, and it misses most other mistakes. In return, it rarely gets in the way:

| Real conversations | Replies flagged | Changed numbers noticed |
| --- | --- | --- |
| 7,512 chats with GPT-3.5 and GPT-4 | 42 of 39,788 | 16% |
| 1,500 sessions of a coding agent | 41 of 48,274 | 6% |

For the last column, a number that the assistant repeats was changed in one of its replies.

False alarms do happen. I had a language model write conversations without a mistake that try to provoke them, with converted units, rounded numbers, two similar things side by side and so on. 12 of 113 got one. The [benchmark page](bench/README.md) has the details and says how to repeat all of this.

## Limits

- The rules for sentences are made for English. In other languages it only notices changed numbers, and not even those if the language has no spaces between words, such as Chinese or Japanese.
- It takes your word for everything. If you get something wrong and the model silently uses the right value, the model is the one that gets corrected.
- It compares, it does not think. A wrong sum, a wrong conclusion or a wrong fact about the world is not noticed unless somebody in the conversation has stated the right one.
- If you correct yourself in a few words ("sorry, 8123"), the model may use the new value, but it is not noticed when it goes on using the old one.
- If your client only sends the last part of a long chat, Quaranturn still knows the numbers from the rest, but not what was agreed there.
- It works on the history. The reply with the mistake still reaches you, the log tells you about it, and the next reply no longer builds on it.
- It does not protect against prompt injection.

## As a library

```python
from quaranturn import Guard

guard = Guard()
report = guard.check(messages)  # a list of chat messages

for finding in report.findings:
    print(finding.message, finding.verdict, finding.text, finding.reason)

reply = client.chat.completions.create(model="llama3.2:3b", messages=report.messages)
```

If your agent has a long-term memory, ask before it writes something down:

```python
decision = guard.check_memory_write("The staging database is on port 5433.", messages=messages)
if not decision:
    print("not saved:", decision.reason)
```

`Guard()` keeps what it has to remember about a chat in memory, `Guard.open("chats.db")` in a file.

There is also a command for saved conversations. `quaranturn check chat.json` lists what it finds and ends with exit code 1 if that is anything, and `--fix` prints the corrected version.

## More

- [How it works](docs/how-it-works.md)
- [Settings](docs/settings.md), and how to use it from another machine
- [Benchmarks](bench/README.md)
- [Related work](docs/related-work.md)
- [Contributing](CONTRIBUTING.md)

Licensed under [Apache 2.0](LICENSE).
