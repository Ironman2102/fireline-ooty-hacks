# Data card: field messages made with Adaption

**What it is.** 2,000 short wildfire messages, like ones a guard or villager might send. Each has four known facts: place, how long ago, what was seen, and how sure the speaker was.

**Why we made it.** The organisers supplied no field messages. Real ones are private and hard to get.

**How it was made.**
1. Our code picked the facts at random and wrote them down first.
2. Adaption wrote a realistic message from those facts, in one of ten voices (panicked, tired with typos, some Hindi or Tamil words, and so on).
3. Our code read every message back and compared it with the facts.

The facts never came from Adaption, so it could not change an answer.

**Result.** 1,698 accepted, 302 rejected. Reasons: how sure the speaker was (244), place (30), what was seen (27), time (1).
Adaption's own quality score rose from 6.0 to 8.2 out of 10 (grade C to B). Estimated cost: 20 credits.

**What we learned from pilots.** Our first two designs asked Adaption to rewrite finished messages. It changed facts, and sometimes reversed the meaning. We then gave it only facts to write from. That worked.

**Did it help?** Share of messages with all four facts read correctly:

| Reader | 340 Adaption messages kept back | 30 messages not written by Adaption |
|---|---|---|
| Simple rules | 74% | 53% |
| Model trained on our own wording | 80% | 63% |
| Model trained on Adaption wording | 98% | 77% |

The first column is easier for the last model, because it learned from the same writer. The second column is the fairer test, but it is small, and our AI assistant wrote those messages, not field staff. We also fixed some reading rules after seeing which of them failed.

**Limits.** Invented messages, not real reports. Hindi and Tamil use is light and has not been checked by native speakers. Messages our checker could not read were dropped, so the set is slightly too clean. No personal data. Never used in the Blackout forecasts.

**Files.** `full_upload.csv` (facts sent), `full_adapted.csv` (what came back), `checked_messages.csv` (with accept or reject reasons), `full_evaluation.json` (Adaption's scores).
