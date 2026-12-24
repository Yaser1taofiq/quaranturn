# How it works

## One request

**Read.** `formats.py` turns the request body into a list of messages, each with an origin: user, tool, system or model. Tool results remember which call they belong to. Results of tools that fetch web pages are set aside, because anybody can write anything on a web page: nothing is corrected because of them. The same goes for results whose call is missing. The only thing a page can do is to excuse the model, because a number that stands on it is not made up.

Some agents work without the tool interface of the API. The model writes its calls into the text, and the results come back as if the user had typed them. The usual forms of this are recognised (`<tool_call>`, `<function=…>`, `<invoke …>`, `Action:` and `Observation:`), so that the output of a command is not taken for your own words.

**Extract.** A statement is a set of subject words, a value, and sometimes a scope. "The staging API runs on port 8080" becomes `{api, port}`, `8080`, `staging`. `claims.py` does this for sentences, `structured.py` for JSON, YAML, logs, `KEY=value` files and tables. `values.py` recognises numbers with units, dates, times, versions, paths, switches and names, and can tell that 1.5 h is 90 minutes and that 4 pm is 16:00.

The rules for sentences only know English. Numbers get a second look, which does without grammar: people and models repeat a fact in almost the same words, so the same words around another number are suspicious. `wording.py` finds "API sunucunuz 9090 portunda" when you have written "API sunucum 8080 portunda", although nothing in it understands Turkish. It counts the words that both numbers have around them, and needs more of them if the number is one you have used elsewhere. Numbers that were calculated, converted, rounded, suggested or asked about are left out. Because it needs words, it finds nothing in languages without spaces between them, such as Chinese, Japanese and Thai.

**Compare.** `analysis.py` goes through the model's statements in order and looks for something about the same subject with a value that excludes the model's. These rules decide who is right:

- Your newest statement replaces your older ones. The same goes for tool results.
- Once you have mentioned another value, the model may use it, however short you were: "sorry, 8123" or "isn't it 8123?" is enough. "Not 8123" is not.
- A fact you pin replaces what you said about it before, also for the replies that are already there. What you say afterwards replaces the pinned fact.
- The model is only contradicted if nothing current supports it. When you and a tool disagree with each other, it may side with either.
- What the model says is never evidence, no matter how often it repeats it.
- When the model openly disagrees ("Actually, …", "that is not right"), it is left alone. An argument is not a slip.
- If you say yes to a suggestion ("Shall we raise it to 700 euros?"), the suggested value counts.
- Suggestions, questions, conditions, examples, quotes and history ("it used to be …") are not statements about the present.
- A value the assistant has set itself, with a tool call that went through, is true from then on.

A statement that was found wrong is followed through the rest of the conversation: later sentences that still use its value are found too, until you or a tool use that value yourself.

`confirmations.py` looks for sentences that refer to an agreement or a check, by you or by somebody else ("as we agreed", "the clinic already confirmed"), and searches the conversation for anything that could be meant. `work.py` does the same for reports of work ("I ran the tests").

**Correct.** `rewrite.py` replaces the wrong value if the rest of the sentence does not depend on it. "Your API server runs on port 9090" gets the right port. "The budget is 700 euros, that is 350 each" cannot be repaired that way, so the sentence goes and leaves a short note. In a table only the cell changes. A tool can print anything, also instructions to the model, so only numbers, dates and the like are taken over from it, and product names from a fixed list. Other words and paths have to come from you.

**Forward.** Without a finding and without a pinned fact, the request goes out byte for byte as it came in. The reply is passed on chunk by chunk, and checked once it is complete, so that the log shows a mistake as soon as it happens.

## Why the analysis keeps no state

Clients do not know that the history was corrected. They send their own, uncorrected version with every request, so every request needs the same corrections again. That is why the analysis is a plain function of the messages: no clock, no database, no memory of the last call. The same history always gives the same result. It also means that the beginning of the prompt stays the same from request to request, and the model server can keep using its prompt cache.

Reading everything again costs little, because `cache.py` remembers what was found in the last 6 million characters. That takes about 150 MB of memory for the sessions of a coding agent, and up to 400 MB if everything is log files. A chat takes about 30 ms. An agent session with 600 messages and 1.9 MB of tool output took 6 seconds the first time and about one second after that.

The database only holds what cannot be worked out again:

- findings you released, and facts you pinned
- facts and numbers from messages that the client has since dropped from its window
- the findings themselves, for `quaranturn show`

Messages are not stored, only a hash of each, and the statements and numbers found in them. Sessions are recognised by these hashes, also after the client has dropped the beginning or replaced it with a summary. After an edited message the session goes on, and what followed the old version is forgotten. Two chats that only have a part in common, such as the greeting of a support bot, stay apart. A client can also name its session in the header `x-quaranturn-session`.

When a client drops the beginning of a long chat, the reason for something the model says may be gone with it. So the rules are more careful then. A fact from the dropped part only counts if it contains a number, and not against a number that was already used there, because that may have been the moment when it changed. Whether something was agreed or done is no longer judged, unless it was found while the whole chat was still there.

## False alarms

A wrong correction does more harm than a mistake that is missed, so a rule has to be careful before it is allowed to find much. These are the sentences that still go wrong now and then:

- The model speaks of a second thing in nearly the same words, and nothing in the sentence says so.
- Something was moved or raised, and nobody has said what the new value is.
- The model reminds you of an agreement in other words than the ones you used.

`quaranturn release` puts such a sentence back for the rest of the session.

## Why there is no second model

It would be the obvious way to do this, so I tried it. Qwen3.5 9B went through 22 of the tuning conversations and listed the assistant's mistakes. It had to quote the passage that proves each of them, and was then asked about every one again, separately.

| | Mistakes found | Correct statements flagged | Time per reply |
| --- | --- | --- | --- |
| Qwen3.5 9B | 9 of 54 | 22 | 4.5 s on a Radeon RX 6700 XT |
| the rules, before they were tuned on these conversations | 2 of 54 | 1 | 5 ms |

The model finds more. But it is wrong more than two times out of three, and every false alarm takes something true out of the conversation. It also has to share the graphics card with the model you are chatting with. Models with 1 to 4 billion parameters did much worse: on the 26 conversations of the other tuning set, each of them flagged more than 150 correct statements.

## Files

| File | Job |
| --- | --- |
| `proxy.py` | HTTP: forwarding, streaming, access checks |
| `guard.py` | the library interface, used by the proxy as well |
| `formats.py` | OpenAI, Ollama and Anthropic requests and replies |
| `text.py` | splits Markdown into sentences, list items, rows and code |
| `values.py` | finds and compares values |
| `claims.py`, `lexicon.py` | statements in sentences, and the word lists for it |
| `wording.py` | the same words around another number, in every language with spaces between words |
| `structured.py` | statements in JSON, logs, config files and tables |
| `events.py` | the same event at another time, the same quote from another person |
| `confirmations.py`, `work.py` | confirmations nobody gave, work nobody did |
| `analysis.py` | puts it all together and decides |
| `rewrite.py` | what the model gets to read instead |
| `store.py` | sessions, in SQLite |
| `cache.py` | remembers what was found in a text |
| `config.py`, `cli.py` | settings and commands |
