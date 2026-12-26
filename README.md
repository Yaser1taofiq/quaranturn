# Quaranturn

A small proxy that checks a chat model's replies against what you told it, and corrects mistakes in the chat history before the model builds on them.

![Terminal recording. A chat in which the user says that the API server runs on port 8080, and the assistant gets it wrong and says 9090. Sent straight to Ollama, the model answers with "proxy_pass http://localhost:9090;". Sent through Quaranturn, it answers with "proxy_pass http://localhost:8080;".](docs/demo.gif)

Chat models read their own earlier replies as if they were true. Once a model has got a port, a date or a price wrong, it often goes on using the wrong one, even if you gave it the right one at the start.

Quaranturn sits between your chat client and the model server. Before every request it compares what the model has said so far with what you and your tools have said. Where it finds a contradiction, it corrects the history, so that the model does not read its own mistake again.

In the recording, the user's server runs on port 8080, the assistant mixes it up with 9090, and nobody notices. Asked 50 times for the nginx config, Llama 3.2 3B answers with `proxy_pass http://localhost:9090;` 42 times. With Quaranturn in between, it is `proxy_pass http://localhost:8080;` every time. This is the kind of mistake it finds. It misses most others, see [How well it works](#how-well-it-works).

The checks are plain rules that compare values. They need no second model and no GPU, and nothing leaves your machine. A chat takes about 30 ms. A very long agent session takes a few seconds at first, and usually a second or less for every request after that.

## Install

You need Git, Python 3.11 or newer on Linux, macOS or Windows, and [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io/):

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
| Ollama | `OLLAMA_HOST=127.0.0.1:8400 ollama run llama3.2:3b` (PowerShell: `$env:OLLAMA_HOST = "127.0.0.1:8400"; ollama run llama3.2:3b`) |
| Anthropic SDK | base URL `http://127.0.0.1:8400` |
| Open WebUI and others in Docker | `http://host.docker.internal:8400`, on Linux see [Docker](docs/settings.md#docker) |

In Python, for example:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8400/v1", api_key="ollama")
```

It understands OpenAI's Chat Completions and Responses APIs, Ollama's chat API and Anthropic's Messages API, with and without streaming. Everything else, such as model lists, downloads and embeddings, passes through unchanged. So does every conversation in which nothing was found, unless you have pinned a fact to it.

If you would rather watch first, start it with `--mode observe`. It then reports what it finds and changes nothing.

To repeat the recording, download [examples/port.json](examples/port.json) and send it to both ports (in Windows PowerShell with `curl.exe` instead of `curl`):

```
ollama pull llama3.2:3b
curl -s http://127.0.0.1:11434/api/chat -d "@port.json"
curl -s http://127.0.0.1:8400/api/chat -d "@port.json"
```

## What it finds

| | For example |
| --- | --- |
| **contradiction** | You said the budget is 500 euros, the assistant says 700. A tool returned 96 GB, the assistant writes 58 GB. |
| **derived** | A later reply that still uses the 700 euros. |
| **unconfirmed** | "As we agreed, the venue is booked", when you never mentioned a venue. |
| **undone** | "I ran the tests and they all pass", after you asked for a bug fix, without a single tool call. |

What you say counts more than what the model says, and what you said last counts more than what you said before. Tool results count as evidence, but the output of tools that fetch web pages does not. The model is left alone if it openly disagrees with you, calculates something from what you said, or uses a value that it has suggested and you have not turned down.

If possible, only the wrong value is replaced. If the rest of the sentence depends on it, the sentence is removed and a note takes its place, such as `[removed: wrong, the user says 500 euros]`.

Your client does not show any of this. To look it up:

```
$ quaranturn sessions
SESSION       LAST USED         TURNS  FINDINGS  MODEL
cdc8e8cb5fd0  2026-12-23 06:59  4      1         llama3.2:3b

$ quaranturn show cdc8
e81af4f16f  contradiction
    Your API server runs on port 9090.
    the user said: My API server runs on port 8080 and I want to put nginx in front of it.
```

`quaranturn release e81af4f16f` marks a finding as a false alarm, and the sentence stays in from then on. `quaranturn pin cdc8 "The API server runs on port 8080."` adds a fact that is shown to the model in every request of that session. If you give another value in the chat later, that one counts. The model still gets to see the pinned one then, so remove it with `quaranturn unpin` and the id that `quaranturn show` prints.

For this it keeps a file on your machine, with the sentences in which you or a tool state a fact, and with what it found. Sessions that were not used for 30 days are deleted at the next start, and `quaranturn purge --all` deletes all of them. [Settings](docs/settings.md) says where the file is.

## How well it works

Models do repeat what is wrong in the history. In 48 test conversations, written by a language model, the assistant makes a mistake, and the last question can only be answered with the right value. Four small models gave the wrong one in 18 to 36% of their answers. With the mistake taken out by hand, it was 0 to 2%. I have not measured how often models make such mistakes on their own, nor how larger models behave.

Quaranturn finds 10 of these 48 mistakes. In those conversations, this is the share of right answers:

| | Without Quaranturn | With Quaranturn |
| --- | --- | --- |
| LFM2.5 1.2B | 44% | 62% |
| Llama 3.2 3B | 42% | 73% |
| Qwen3 4B | 40% | 98% |
| Qwen3.5 9B | 68% | 96% |

These are only 10 conversations (9 for Llama) with 5 answers each, so the numbers are rough. Over all 48 the gain is much smaller: from 48 to 52%, 54 to 60%, 55 to 67% and 70 to 75%. The rules were tuned on 12 of these conversations, and 5 of the 10 mistakes were found there. In a separate test set, also written by a language model, it found only 3 of 46 mistakes, and 3 of its 6 alarms were false.

So expect it to miss most mistakes. It is at its best when a value was stated as plainly as in the example above. In return, it rarely gets in the way:

| Real conversations | Replies flagged | Changed numbers noticed |
| --- | --- | --- |
| 7,512 chats with GPT-3.5 and GPT-4 | 42 of 39,788 | 16% |
| 1,500 sessions of a coding agent | 36 of 48,274 | 6% |

For the last column, I changed a number in one reply per conversation, where the assistant repeats one from the user or from a tool, and checked whether that was noticed. With another number from the same conversation in its place, it was noticed in only 9% and 2% of them.

When it does raise an alarm in a real chat, it is wrong more often than right. I had a language model read the 40 flagged replies from another 7,729 chats: 18 were mistakes, 15 of them claims to have tested some code. 22 were false alarms, mostly in stories, drafts and calculations. All 12 findings of the kind **unconfirmed** were false.

I also had it write 113 conversations that contain no mistake but try to provoke a false alarm, with converted units, rounded numbers, two similar things side by side and so on. 11 of them succeeded. The [benchmark page](bench/README.md) has the details and says how to repeat all of this.

## Questions

**What if I change my mind?** The model may use the new value from then on, however briefly you put it: "sorry, 9090" is enough. The same goes for a change that the model suggests, unless you turn it down. "No, leave it" is clear enough, other ways of saying no may not be, and silence counts as a yes. Older replies stay as they are, because they were right at the time.

**What about the prompt cache?** After a correction the model server has to read the prompt again from that sentence on. In the chats I measured, this was always part of the last reply, with a median length of about 900 characters. It normally happens once for each correction, because later requests are corrected in the same way. Only if you use the other value yourself later on, the old correction may be taken back, and the server reads again from that sentence on.

**Why not let another model check the replies?** I tried that. It finds more mistakes, but [most of its alarms were false](docs/how-it-works.md#why-there-is-no-second-model).

## Limits

- The rules for sentences are made for English. In other languages it only notices changed numbers, and not even those if the language has no spaces between words, such as Chinese or Japanese. There it also does not notice when you turn down a change that the model has suggested.
- It takes your word for everything. If you get something wrong and the model silently uses the right value, the model is the one that gets corrected.
- It only compares values. A wrong sum, a wrong conclusion or a wrong fact about the world is not noticed unless somebody in the conversation has stated the right one.
- If you change your mind in only a few words, such as "sorry, 9090", the model may use the new value, but it is often not noticed when it goes on using the old one. "I moved the port to 9090" is clear enough for both.
- If your client only sends the last part of a long chat, Quaranturn still knows the numbers from the rest, but not what was agreed there.
- It works on the history. The reply with the mistake still reaches you, the log tells you about it, and the next reply no longer builds on it.
- It does not protect against prompt injection.

## As a library

The commands above only install the command line tool. To import it, install it into the environment of your program:

```
pip install git+https://github.com/Yaser1taofiq/quaranturn
```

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

There is also a command for saved conversations. `quaranturn check chat.json` lists what it finds and exits with code 1 if there is anything. `--fix` prints the corrected version instead.

## More

- [How it works](docs/how-it-works.md)
- [Settings](docs/settings.md), and how to use it from another machine
- [Benchmarks](bench/README.md)
- [Related work](docs/related-work.md)
- [Contributing](CONTRIBUTING.md)

Licensed under [Apache 2.0](LICENSE).
