# Contributing

## Reporting a false alarm or a miss

This is the most useful thing you can send. Save the conversation as a list of messages and run

```
quaranturn check chat.json
```

Then open an issue with the shortest version of the conversation that still shows the problem. Please replace names and other private details first.

## Working on the code

With [uv](https://docs.astral.sh/uv/):

```
uv sync
uv run pytest
uv run ruff format
uv run ruff check
uv run mypy
```

Or with pip 25.1 or newer, in a virtual environment: `pip install -e . --group dev`, and then the same commands without `uv run`.

The tests start a real proxy and a fake model server on free ports. They need no network and no model.

## Changing what is found

Every rule trades mistakes that are found against correct statements that are removed. The second kind does more harm, so a rule that causes false alarms does not go in, even if it finds a lot.

These two commands list what is missed and what is flagged wrongly:

```
uv run python bench/detect.py --tuning -v
uv run python bench/detect.py bench/data/clean-tuning.json -v
```

Use these conversations for your work, and leave `test.json` and `clean-test.json` alone. Their only purpose is to tell how the rules do on conversations that they were not written for, so look at the totals, but not at the sentences.

New rules need a test with a sentence they are for, and one with a similar sentence that is fine.
