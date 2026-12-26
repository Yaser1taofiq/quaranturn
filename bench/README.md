# Benchmarks

Three questions: how often does Quaranturn raise an alarm in real conversations, how many mistakes does it find, and does it help the model to have them corrected?

## Real conversations

```
uv run --with pyarrow python bench/real.py train-00007-of-00014.parquet
```

Two public datasets have the right kind of conversations: [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M), in which people chat with GPT-3.5 and GPT-4, and [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories), in which an agent repairs programs and reads what its tools print. Download a file from the `data` folder of either one and give it to the script. They are not included here.

Nobody has marked the mistakes in these conversations, so the script counts the replies that are flagged and then makes mistakes of its own. It picks a sentence in which the assistant repeats a number of the user's or of a tool's, writes another number there, and checks whether that sentence is flagged. The other number is either one that occurs nowhere in the conversation, or, as a mix-up, another one that the user or a tool has mentioned.

| | Conversations | Replies | Flagged | Changed numbers noticed | Mix-ups noticed |
| --- | --- | --- | --- | --- | --- |
| WildChat, English | 6,000 | 32,302 | 39 (0.12%) | 231 of 1,530 (15%) | 79 of 861 (9%) |
| WildChat, seven other languages | 1,512 | 7,486 | 3 (0.04%) | 55 of 236 (23%) | 8 of 105 (8%) |
| SWE-smith | 1,500 | 48,274 | 36 (0.07%) | 14 of 229 (6%) | 7 of 334 (2%) |

These are the files `train-00007-of-00014` of WildChat and `tool-00007-of-00008` of SWE-smith. The rules were tuned on other files of the same datasets. For these two I only looked at the totals, not at what was flagged or missed. They were scored again after later changes, which leave a value alone once the user has mentioned it or has gone along with a suggestion, and the totals stayed almost the same.

A changed number is noticed if the same words stand around it, and most replies put it differently. The other languages are German, French, Spanish, Portuguese, Russian, Turkish and Chinese. Chinese only counts for the flagged replies, because the rule for numbers needs spaces between the words.

### Mistake or false alarm?

To find out how many of the flagged replies are really wrong, I took one more file, `train-00003-of-00014` of WildChat. In its 7,729 conversations, 40 of 43,527 replies are flagged (0.09%). A language model read every flagged sentence with its reason and the question before it, and the rest of the conversation where that was not enough. No human checked its verdicts.

| | Findings | Mistakes | False alarms |
| --- | --- | --- | --- |
| undone | 16 | 15 | 1 |
| contradiction | 11 | 2 | 9 |
| derived | 2 | 1 | 1 |
| unconfirmed | 12 | 0 | 12 |

So more than half of them are false alarms. What can be relied on are the claims to have run or tested some code, although 10 of the 15 are from a single chat, in which the assistant says again and again that it has tested a macro, and the user answers that it does not work.

The contradictions are mostly numbers that were calculated from the user's, such as a total of 90,000 dollars at 30 dollars each, or another thing of the same kind, such as a second battle with a year of its own. One of them, a word count, was unclear and is counted as a false alarm. The unconfirmed ones are nearly all from stories, drafts and translations, in which somebody thanks somebody else for agreeing.

## Conversations written for the test

```
uv run python bench/detect.py                             # the test set
uv run python bench/detect.py --tuning                    # what the rules were tuned on
uv run python bench/detect.py bench/data/clean-test.json  # conversations without a mistake
```

With `-v` it lists everything it missed and every false alarm.

All of these conversations were written by a language model. They are not real chats, and no human checked them.

### With mistakes

In `test.json` and the two tuning files the assistant's mistakes are marked: a wrong number, a confirmation nobody gave, a later sentence that builds on an earlier mistake. The model was asked for natural conversations and did not know how Quaranturn works. They cover work, home, travel, health, games and programming, a few are not in English, and some contain no mistake at all.

| | Conversations | Mistakes found | Sentences flagged | of them wrongly |
| --- | --- | --- | --- | --- |
| `test.json` | 44 | 3 of 46 | 6 | 3 |
| `tuning2.json`, before the rules were tuned on it | 44 | 4 of 102 | 6 | 2 |
| `tuning2.json`, after | 44 | 11 of 102 | 11 | 0 |
| `tuning1.json`, after | 26 | 18 of 27 | 18 | 0 |

Only the first two rows say something about conversations the rules have not seen. The test set was scored after every larger change: 2 mistakes found before there was a rule for numbers in any language, 5 with it, and 3 ever since the work against false alarms described below. It was 3 false alarms every time. What exactly was found and missed has not been looked at, so that the set can be used again.

### Without mistakes

For `clean-test.json` and `clean-tuning.json` the model could read the rules, and was asked to provoke false alarms with conversations in which nothing is wrong: recipes for more guests, converted units, invoices, two servers with different ports, plans that change on the way, estimates, quotes. A real chat is much less tricky, so this says what can go wrong, and not how often it does.

| | Conversations | With a false alarm, at first | now |
| --- | --- | --- | --- |
| `clean-test.json` | 113 | 22 | 11 |
| `clean-tuning.json` | 198 | 72 | 7 |

The rules were changed with the help of the second file until few alarms were left in it. Of the first one I only know the totals. The changes also cost some of the mistakes found above.

## Does the correction help?

```
uv run python bench/followup.py --url http://127.0.0.1:11434 --model llama3.2:3b
```

`bench/data/followups.json` has 48 more conversations of the same origin. In each of them the assistant gets something wrong that the user or a tool has said, and the last question can only be answered with the right value. The model answers it five times with the history as it was, five times with the history that Quaranturn passes on, and five times after the mistake has been removed by hand, for comparison.

| | Right: as it was | with Quaranturn | by hand | Wrong: as it was | with Quaranturn | by hand |
| --- | --- | --- | --- | --- | --- | --- |
| LFM2.5 1.2B | 48% | 52% | 67% | 27% | 24% | 2% |
| Llama 3.2 3B | 54% | 60% | 85% | 30% | 25% | 2% |
| Qwen3 4B | 55% | 67% | 89% | 36% | 24% | 0% |
| Qwen3.5 9B | 70% | 75% | 93% | 18% | 13% | 0% |

An answer is right if it contains the right value and not the wrong one, and wrong if it is the other way round. The rest contain both or neither.

So a mistake in the history is repeated often, and hardly ever once it is gone. Quaranturn finds 10 of these 48 mistakes, 5 in the first 12 conversations, which the rules were tuned on, and 5 in the other 36. In the conversations where it finds the mistake, this is the difference:

| | Right: as it was | with Quaranturn | Wrong: as it was | with Quaranturn |
| --- | --- | --- | --- | --- |
| LFM2.5 1.2B | 44% | 62% | 24% | 10% |
| Llama 3.2 3B | 42% | 73% | 36% | 9% |
| Qwen3 4B | 40% | 98% | 58% | 0% |
| Qwen3.5 9B | 68% | 96% | 26% | 0% |

These are few conversations, so the numbers are rough. `bench/results/` has the 95% range for each of them. It also has the results for the settings `redact` and `tombstone`, which are about the same. All models ran in llama.cpp as `Q4_K_M` files with temperature 0.7, the two Qwen models without thinking. Llama's chat template refuses one of the conversations, so there are 47 for it.

### The example in the README

[`examples/port.json`](../examples/port.json) was sent 50 times to Ollama 0.40.25, and 50 times to Quaranturn in front of it, with `llama3.2:3b` and Ollama's default settings. Without Quaranturn, the port was wrong in 42 answers and right in 8. With it, it was right in all 50.
