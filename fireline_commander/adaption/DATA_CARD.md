# Data card: field messages made with Adaption

**What it is.** 7,600 short wildfire messages, like ones a guard or villager might send, made in two rounds. Each has four known facts: place, how long ago, what was seen, and how sure the speaker was.

| Round | Messages | Accepted | Rejected |
|---|---|---|---|
| 1, simple | 2,000 | 1,698 | 302 |
| 2, harder | 5,600 | 5,086 | 514 |
| Both | 7,600 | 6,784 | 816 |

The model in the app is trained on 5,992 accepted messages: all 1,698 from round 1 and 4,294 from round 2.

**Why we made it.** The organisers supplied no field messages. Real ones are private and hard to get.

## First round: simple messages

**How it was made.**
1. Our code picked the facts at random and wrote them down first.
2. Adaption wrote a realistic message from those facts, in one of ten voices (panicked, tired with typos, some Hindi or Tamil words, and so on).
3. Our code read every message back and compared it with the facts.

The facts never came from Adaption, so it could not change an answer.

**Result.** 1,698 accepted, 302 rejected. Reasons: how sure the speaker was (244), place (30), what was seen (27), time (1).
Adaption's own quality score rose from 6.0 to 8.2 out of 10 (grade C to B), measured by Adaption on 100 of the rows. Estimated cost: 20 credits.

**What we learned from pilots.** Our first two designs asked Adaption to rewrite finished messages. It changed facts, and sometimes reversed the meaning. We then gave it only facts to write from. That worked.

**Did it help?** This table is for the first round only, with the reading rules of that time. The rules have changed since, so it does not describe the app today. It shows the share of messages with all four facts read correctly. The accepted messages were split: 1,358 to train the scored model and 340 kept back. The first version of the app's model was then trained on all 1,698.

| Reader | 340 Adaption messages kept back | 30 messages not written by Adaption |
|---|---|---|
| Simple rules | 74% | 53% |
| Model trained on our own wording | 80% | 63% |
| Model trained on Adaption wording | 98% | 77% |

The first column is easier for the last model, because it learned from the same writer. The second column is the fairer test, but it is small, and our AI assistant wrote those messages, not field staff. We also fixed some reading rules after seeing which of them failed.

## Second round: harder messages

**Why.** The first set was too easy. Every message was a real sighting, said plainly. Real messages also say that a fire is out, that there was no fire, that only smoke is seen, or talk about something else (a drill, a festival, a question). The first model read many of these as live fires, and some live fires as "out".

**How.** The same method: our code fixes the facts, Adaption only writes the words, our code checks every row. New in this round: six kinds of message (live fire, fire not finished, smoke only, no fire there, fire finished, not a report), side remarks, times in words, very short messages, and English, Hindi, Tamil, and Hindi and Tamil in English letters. The last two runs added 42 more kinds of situation, because cross-validation on the training rows showed that more situations raise the score. They did: from 67% to 74% on training situations kept out in turn.

**Result.** 5,600 rows asked for, 5,086 accepted, 514 rejected (sighting changed 214, certainty changed 107, time changed 88, side fact missing 80, place changed 16, repeat 4, not a plain message 3, wrong script 2). Of the accepted rows, 4,294 are for training, 666 are kept back for testing, 26 were left out because they were too close to a test message, and 100 in Kannada and Malayalam are not used because our code can check only their place and script. Cost of this round: 59 credits.

The rows kept back use situations and side remarks that no training row uses. Common times such as "just now" are in both.

**Adaption features we tried (100 rows each).** A stricter style guide, rewriting of our prompt, and reasoning before writing. Differences in accepted rows (96 to 99 of 100) were too small to mean anything, so we kept only the style guide. In this test, prompt rewriting changed "15 minutes" to 45 in one row, and reasoning changed one map cell. Our checker caught both. Asking for "own words" worked: copied wording fell from 58% to 3%, but more rows were rejected (12% against 4%).
Adaption also translated 144 accepted rows back to English, and our code read them again: 137 matched. Hindi, Tamil and Kannada matched fully, Tamil in English letters matched 18 of 24.

**Did it help?**

| Reader | 666 hard rows kept back, all facts right | Live fires read as none or out | Non-reports read as fire | Outside test | Attack test: right / sent to a person / wrong |
|---|---|---|---|---|---|
| First model, first rules | 25% | 152/286 | 74/141 | 23 of 30 | 251 / 44 / 145 |
| New model, first rules | 46% | 38/286 | 116/141 | 22 of 30 | 280 / 44 / 116 |
| New model with two extra parts, first rules | 70% | 39/286 | 17/141 | 22 of 30 | 238 / 128 / 74 |
| First model, new rules | 59% | 6/286 | 58/141 | 30 of 30 | 440 / 0 / 0 |
| New model, new rules | 64% | 6/286 | 58/141 | 30 of 30 | 440 / 0 / 0 |
| New model with two extra parts, new rules | 73% | 0/286 | 14/141 | 30 of 30 | 324 / 108 / 8 |

- The new rules were written by hand after seeing the attack messages and the outside test, so those two columns are not fair for the last three lines.
- With the new rules, the new model changes one thing: how sure the speaker is (84% to 94% right on the kept-back rows). It adds nothing on the attack test, which the rules already pass.
- The two extra parts ("is this a report at all?" and "is the time clear?") catch far more non-reports, but they also send clear messages to a person. We do not switch them on.
- With the first rules, the new model alone does slightly worse on the small outside test, and reads more non-reports as fire. It needs the new rules, or the two extra parts.
- A separate AI tester wrote 151 more messages, which we kept out of the fixing. The original reader got 76 right (50%) and the final one 129 (85%). The final rules with the first model got 130, so this gain came from the rules, not from the second round.
- We knew the kinds of attack before we chose the situations, so the attack test is not a blind test of the new model either.

**Limits.** Invented messages, not real reports. Hindi and Tamil use is light and has not been checked by native speakers. In the first round, most dropped messages (243 of 302) came from facts where the speaker was sure, usually because the message did not say so in words our checker knew. So that round has fewer "sure" messages than we planned. No personal data. Never used in the Blackout forecasts.

The hard rows kept back come from the same writer as the training rows, so real messages will score lower. An AI assistant, not a native speaker, read 260 accepted hard rows: none was plainly wrong, 4 or 5 were debatable. The checker finds known words, so it can miss a wrong meaning that uses the right words. Badaga is not offered by Adaption.

**Files.** `full_upload.csv` (facts sent), `full_adapted.csv` (what came back), `checked_messages.csv` (with accept or reject reasons), `full_evaluation.json` (Adaption's scores). Second round: `hard/` (facts, uploads, replies and scores for each run), `hard_checked.csv` (every row with its accept or reject reason), `hard_round_trip.csv` (translations), `credit_log.csv` (estimates and starts). The scores with the first rules are in `reports/adaption_hard.json`. The code is `fireline/adaption_hard.py`, `fireline/adaption_hard_run.py` and `fireline/adaption_round_trip.py`.
