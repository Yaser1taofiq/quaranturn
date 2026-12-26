# Changelog

## 0.2.0 - unreleased

Rewritten from scratch. Settings, commands, the library interface and the database are different from 0.1.

- Runs on Linux, macOS and Windows.
- Compares values instead of strings: units, dates, times, versions, names, switches. Reads them from sentences, tables, JSON, logs and config files.
- Notices changed numbers in every language that puts spaces between words.
- Also finds references to confirmations that nobody gave, reports of work that nobody did, and later replies that build on an earlier mistake.
- Corrects the wrong value if possible instead of removing the whole reply.
- Goes along when you change your mind, or when you do not turn down a change that the model has suggested.
- Supports the APIs of Ollama and Anthropic and OpenAI's responses in addition to chat completions. All other requests pass through.
- Recognises tool calls and results that an agent writes into plain text.
- Does not use the output of web tools as evidence. The setting `untrusted_tools` adds more tools to that list.
- Corrects by default. Use `--mode observe` to only watch.
- Refuses requests from websites and with foreign host names.
- Three dependencies instead of six, and no optional machine learning models.

## 0.1.0 - 2026-12-05

First version.
