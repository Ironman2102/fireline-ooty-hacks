# Fireline

Team 245, Ooty Hacks 2026, Mission 1 (The Fireline) and bonus mission (The Blackout).

Fireline finds a wildfire it cannot fully see, says which sensor is wrong, and refuses crew orders that look unsafe in its tests.

## How to run

1. Extract the whole zip. Do not start anything from inside it.
2. Install 64-bit Python 3.12, 3.13 or 3.14 from python.org. Tick "Add python.exe to PATH".
3. Open a command window in this folder and run `python -m pip install -r requirements.txt`. This needs internet once; the download is a few hundred MB.
4. Double-click `run_fireline.bat`, or run `python -m fireline.server`. The page opens at http://127.0.0.1:8245. If it does not, type the address that the window shows.

If something is missing, the window says what it is and what to do. If the port is in use, the next free one is taken; you can also choose one with `--port 9000`. To use a certain Python, set `PY` to its full path before you start the .bat file.

### How to use it, and how long each part takes

Slow parts have not crashed. Fireline is trying each order on many imagined fires. The page counts the seconds while it works. Keep the page and the black window open.

| What you do | Time |
|---|---|
| Install the packages (once, needs internet) | Several minutes; it depends on your connection |
| Start Fireline and wait for the page | 5 to 8 seconds here; the first start can take a minute |
| **Blackout** page: the hidden fire, the sensors and the crew orders | Straight away (saved results) |
| **Compare** and **Proof** pages | Straight away (saved results) |
| **Field reports**: type a message such as `fire near C1144, 20 min back` | About a second |
| **Simulate** with "Trained rule" | 1 to 3 seconds |
| **Simulate** with "Our planner", one fire, crews leave at once | About 35 seconds |
| **Simulate** with "Our planner", late crews or two fires | Several minutes |
| **Simulate**, "What would stop this fire?" | More than a minute; a few minutes for hard settings |

Measured on a laptop with an NVIDIA RTX 4060. Without an NVIDIA GPU, simulations are slower. One simulation runs at a time, so a second one waits for the first.

**Short on time?** Open the Blackout page first, then run Simulate with "Trained rule".

An NVIDIA GPU is not needed, but simulations are faster with one: see the second line of `requirements.txt`. On a busy laptop with the GPU switched off, the page opened in 5 seconds and the trained rule answered in under a second. Our planner took half a minute for one fire and 5 minutes for a hard case with two fires. The saved results on the page do not need any of this.

**Rebuild the results:** `run_all.bat` (not the neural networks, their exam or the Adaption messages, which are saved here). This takes well over an hour with a GPU and much longer without one. It replaces the saved results, and it needs the `datasets` folder next to this one. **Run the tests:** `python -m pytest tests`.

After the installation, everything runs without internet, except the Adaption step, which also needs a key. Its results are already saved here.

**Read next:** `adaption/DATA_CARD.md` (how we used Adaption), `reports/feature_register.csv` (every feature we found, and whether we built it).

## Main results

All fires are synthetic. Every strategy meets the same fires with the same luck.


| Situation | No action | Nearest fire | Simple threat rule | Trained rule | Our planner | Fires our planner put out |
|---|---|---|---|---|---|---|
| As supplied | 3,149 | 1,024 | 222 | 38 | **26** | 12 of 12 |
| Wind reverses | 3,323 | 1,022 | 56 | 33 | **29** | 8 of 8 |
| Crews leave 1 hour late | 3,111 | 2,058 | 2,023 | 565 | **236** | 8 of 8 |
| Two fires | 3,413 | 1,882 | 712 | 266 | **220** | 8 of 8 |
| Treatment works 70% of the time | 3,111 | 1,763 | 1,448 | **326** | 395 | 7 of 8 |
| New random starts, 30 min late | 2,338 | 954 | 643 | 147 | **142** | 23 of 24 |
| Two fires, 1 hour late, wind reverses, treatment works 70% | 3,335 | 2,848 | 3,204 | 2,631 | **2,355** | 0 of 8 |

Average hectares burned; lower is better. The simple threat rule loses less than nearest fire in six of the seven situations.

These results were saved before our last fix to the planner. With the fix, we ran 22 of the 76 fires again with three strategies each (66 runs, from all seven situations). All 66 came out identical. We did not run the other 54 fires again.

**Time and effort.** Averages over all 76 fires. A fire not put out counts as 720 minutes, the full length of the test.

| Strategy | Fires put out | Minutes to put out | Distance, km | Trips |
|---|---|---|---|---|
| Nearest fire | 27 | 511 | 50 | 50 |
| Simple threat rule | 49 | 362 | 51 | 30 |
| Trained rule | 63 | 277 | 39 | 23 |
| **Our planner** | **66** | **243** | **37** | **17** |

**Crew safety.** Before any order is given, it is tested on imagined fires with the wind as it is and turned 90, 180 and 270 degrees. If fire is on the road while the crew passes, or at the work spot before it can finish and leave, in 10% or more of them, the order is refused and a way round is tried. Afterwards, a separate check replays every order on the true fire:

| Strategy | Orders where fire met the crew |
|---|---|
| Nearest fire | 147 of 3,818 (3.9%) |
| Simple threat rule | 996 of 2,245 (44.4%) |
| Trained rule | 577 of 1,749 (33.0%) |
| **Our planner** | 10 of 1,324 (0.8%) |

Later we made 24 extreme fires to break the planner. Before our last fix, fire met the crew in 16 of its 562 orders (2.8%), and in 10 of 51 in the worst one, where embers, flare-ups and a wind reversal came together. For the simple threat rule it was 438 of 853. After the fix, on the same fires, it was 7 of 567, and 1 of 56 in the worst one. Each fire was run once. Over four runs of the worst fire it was 10 of 229, against 18 of 214 before the fix. By our strict rule a case passes only if fire meets no crew at all, so the number of passed cases did not change.

- Safety has a price. An earlier version of our planner had no such check. It burned less (143 instead of 236 hectares when crews leave an hour late), but in a separate check fire reached the work spot in 12 of 60 orders. The results of that check are not saved here. We chose the safer one.
- "Refused at 10%" is not "zero risk". The table shows what still went wrong.

**The hardest case seems to be mostly a limit of crews and time.** This is the last row of the first table. We tested what would help with the trained rule, because it is faster than our planner. When crews leave an hour late, it stops 1 of 64 fires with 6 crews, 38 with 12 and 64 with 18. Waiting in better places before the fire also helps: with no delay, stopped fires rise from 71 to 141 of 192. When crews leave an hour late, they only rise from 3 to 13.

**We attacked our own project 1,000 times.** We wrote 1,000 hard cases, ran them, fixed the causes, and ran the same cases again:

| Area | Cases | Handled well before | After the fixes |
|---|---|---|---|
| Field messages | 440 | 250 | 440 |
| Dashboard requests | 220 | 167 | 219 |
| Extreme fires in the simulator | 140 | 140 | 140 |
| Sensor data files | 120 | 91 | 119 |
| Finding the hidden fire | 56 | 20 | 53 |
| Crew planner | 24 | 16 | 16 |

The fixes were made with these cases in view, so the last column is not a fair test. For the message reader we also kept 151 new messages, written by a separate AI tester, out of the fixing. The original reader got 76 right and read 12 live fires as clear or burnt. The final one gets 129 right (85%) and reads none that way. In 723 further new messages, 2 live fires were read as clear or burnt on the first try; we fixed both causes, but others may exist. It is weakest on questions, drills and other messages that are not reports.

**Learning from Adaption messages.** Adaption wrote 7,600 messages in two rounds, from facts we fixed first. Our code rejected 816 of them (302 and 514). The app's model is trained on accepted messages from both rounds. The second round is harder: fires that are out, smoke only, false alarms, drills and questions. We kept 666 of its messages back for testing:

| Reading rules | Model from round 1 | Model from both rounds |
|---|---|---|
| First rules | 25% | **46%** |
| Final rules, used in the app | 59% | **64%** |

The numbers are the share of messages with every fact right. With the final rules, the new model mainly helps to read how sure the speaker is. On the 151 messages above, the gain from 50% to 85% came from the rules, not from the new model.

**Finding the hidden fire.** On CAL01, error is 20 to 48% lower than a forecast without heat sensors, on average over the five checkpoints. The gain is smallest early on. On 12 invented fires, before the trained correction was added, it was lower on 11 or 12 of them, depending on the question. All 10 sensor faults were found while they were running: 20 of 20 checks, counted once a fault had run for an hour. They were also found in all 20 checks made after they had ended. There was no false accusation in 197.

**Tests built to make it fail.** We invented 108 fires of 18 kinds: one ordinary kind and 17 kinds of trouble, such as silent regions, sensors that lie together, stuck sensors, lost and very late packets, wrong wind, flying embers, a hidden second fire, and a wrong starting place. They were used only for this exam. Four small neural networks, trained on 1,300 other invented fires, correct the simulation.

| Question | Simulation alone | With trained correction | Less error |
|---|---|---|---|
| Burning now | 0.0361 | **0.0321** | 11% |
| Reached by now | 0.0383 | **0.0289** | 25% |
| Newly reached, 30 min | 0.0273 | **0.0250** | 9% |
| Newly reached, 60 min | 0.0453 | **0.0378** | 17% |

- Overall error fell 15.9% (95% range 12.5 to 19.7%). Forecasts worse than a flat guess fell from 106 to 18 of 2,160.
- Five kinds of trouble were never shown in training. Error still fell 6 to 20% on them.
- On CAL01, whose answers were not used to train the network, the gain is small: 1 to 5%. The first two checkpoints were mostly level or slightly worse; the last three were better.
- Still worse than a flat guess most often on fires far slower (6 of 120 forecasts) or faster (4 of 120) than expected.

## How it works

| Step | File | Method |
|---|---|---|
| Clean data | `fireline/preprocess.py` | Units, duplicates and gaps repaired. Broken readings are flagged and kept as evidence |
| Learn spread | `fireline/ignition.py` | Logistic model of cell-to-cell ignition from 12,000 organiser transitions; whole fires held out for testing |
| Simulate | `fireline/engine.py` | Stochastic fire, on the GPU if there is one: slope, fuel, moisture, wind, burnout. Humidity and temperature change the spread in The Blackout only |
| New-fire risk | `fireline/risk.py` | Dryness compared with what is normal for each place; Nilgiris satellite fires and weather |
| Sensor on trial | `fireline/faults.py` | Each source is judged against a belief built from the other three |
| Hidden fire | `fireline/belief.py` | Look-ahead particle ensemble with regional weights. Late packets are scored at the step they were measured |
| Trained correction | `fireline/corrector.py` | Four small U-Nets nudge five linked chances per cell, so the answers always agree with each other. Trained only on invented fires |
| Invented fires | `fireline/synth.py`, `fireline/hard_tests.py` | 18 kinds of fire (17 with trouble) in the organisers' file format; examples in `datasets/18_blackout_synthetic` |
| Units | `fireline/ops.py` | Travel, capacity, cooldown; orders tested on imagined futures; route and work-spot safety check with detours |
| Learned dispatch | `fireline/train_rule.py` | Five numbers of a dispatch rule, learned on separate practice fires |
| What would win | `fireline/limits.py`, `fireline/standby.py` | Tests more crews, earlier starts and better waiting points |
| Stress test | `fireline/stress.py` | Invented fires with known answers and sensors broken at random |
| Orders in the dark | `fireline/command.py` | Same idea over many possible fires, with a wind-turn safety gate and decision-critical cells |
| Field reports | `fireline/reports_text.py`, `fireline/adaption_run.py`, `fireline/message_model.py` | Adaption writes realistic messages from our facts; every one is checked; a small offline model learns to read them |
| Harder field messages | `fireline/adaption_hard.py`, `fireline/adaption_hard_run.py`, `fireline/adaption_round_trip.py` | Second Adaption round: facts and checks, sending with a credit limit, and a check by translating back to English |
| Dashboard | `fireline/server.py`, `web/` | Local web page, Python standard library server |

## Claims and evidence

| Claim | Evidence | Command |
|---|---|---|
| Later packets cannot affect a forecast | `tests/test_belief.py::test_future_packets_cannot_change_answer`, `tests/test_corrector.py::test_correction_cannot_see_packets_that_have_not_arrived` | `python -m pytest tests` |
| Units obey speed, capacity and cooldown | `tests/test_ops.py::test_units_obey_limits` | `python -m pytest tests` |
| Unsafe orders are refused, and a way round is found | `tests/test_ops.py`; column `orders_into_fire` in `reports/compare_*.csv` | `python -m pytest tests` |
| The planner cannot see future wind | `tests/test_ops.py::test_planner_cannot_see_true_wind` | `python -m pytest tests` |
| Spread model scores on unseen fires | `reports/ignition_model.json` | `python -m fireline.ignition` |
| Blackout error on CAL01 | `reports/blackout_cal01_scores.csv` | `python -m fireline.blackout` |
| Strategy comparison | `reports/compare_*.csv` | `python -m fireline.compare CASE` |
| Method works on other fires | `reports/stress.json` | `python -m fireline.stress 12` |
| Trained correction on the exam fires | `reports/hard_tests.json`, `reports/corrector_cal01.csv` | `python -m fireline.hard_tests` (make the exam files first, see `corrector.py`) |
| What would win the hardest case | `reports/limits.json`, `reports/standby.json` | `python -m fireline.limits`, `python -m fireline.standby` |
| Message reader, three-way comparison (first round, rules of that time) | `reports/field_reports.json` | `python -m fireline.message_model full` (see the note below) |
| Second Adaption round: 5,600 rows checked, 514 rejected, scores with the first rules | `reports/adaption_hard.json`, `adaption/hard_checked.csv` | `python -m fireline.adaption_hard big1a big1b short1 p1_blue1 p1_blue2 p1_rephrase p1_reasoning more1 more2` (see the note below) |
| The message checker rejects changed facts | `tests/test_adaption_hard.py` | `python -m pytest tests/test_adaption_hard.py` |
| Tests written from our 1,000 attacks | `tests/test_attacks_*.py` | `python -m pytest tests` |
| New-fire risk on an unseen season and country | `reports/ignition_risk.json` | `python -m fireline.risk` |

Note on the two message commands: they use today's rules, so they give higher scores than the saved files. They also replace the saved report and models. After the first one, copy `models/messages_adaption_v2.joblib` over `models/messages.joblib`, as `run_all.bat` does. The scores with the final rules are in `adaption/DATA_CARD.md`.

Blind forecasts: `outputs/blind_predictions.csv`, 40,960 rows, four probabilities each: burning now, reached by now, newly reached within 30 and within 60 minutes. Each is the mean of six independent runs, each corrected by the trained network. The dashboard shows these same numbers at the five checkpoints.

## Video

`web/film.mp4` is drawn in code from the results saved on 23 December (`demo/film`). Results changed after that are not in the film. The voice is synthetic (Kokoro, Apache 2.0 licence). The music and sounds are our own, made with NumPy.

The voice says two things too strongly. It says an order is refused "if fire could catch the crew"; the real rule is in 10% or more of the imagined fires, so some risk remains. It says more crews or an earlier start would win; they raise the chances, as the table in the film shows. A person approves each order by default, but the dashboard can also approve safe orders automatically.

## Assumptions

- Row number increases to the north. CAL01 supports this: next-30-minute ranking falls from 0.82 to 0.60 at step 30 with the map flipped.
- `capacity_cells` is cells treated per deployment. Cooldown starts when work ends. Work takes 1 minute per cell of capacity. The brief defines none of these.
- A cell burns for 4 to 7 steps, measured on CAL01.
- Blind forecasts assume nobody is fighting the fire.

## Limits

- CAL01 is one fire and our settings were chosen on it, so its scores are optimistic. Blind accuracy is unknown.
- The exam fires come from the same generator as the training fires, with different random numbers, and each exam forecast used one run, not six. Real gains on BLIND01 and BLIND02 are more likely to be near the small CAL01 gain than near 16%.
- First teaching the network on 9,336 real satellite fires (Next Day Wildfire Spread) made no clear difference. Two of the four networks still start from it.
- Maps wound back in time ("known now"), and the crew orders, use the simulation without the trained correction.
- The older 12-fire stress test does not use the trained correction. Its fires use our own spread equation plus deliberate errors. They test the method, not the equation. That test used one run per forecast, not six.
- Stand-by points were chosen with our own fire-risk map, and the 24 random test starts were drawn from the same map. Real gains would be smaller if that map is wrong.
- No message test uses real field messages. Adaption or an AI assistant wrote all of them, and the tests are small. On the 666 hard messages kept back, the app still gets at least one fact wrong in about one of three, and it reads 58 of 141 messages that are not reports as fire. A person must check.
- In the first Adaption round, most rejected messages (243 of 302) came from facts where the speaker was sure, usually because the message did not say so in words our checker knew. So that round has fewer "sure" messages than we planned.
- Correcting faulty sensors explains the data well but improves the forecast only slightly.
- When two fires, a late start, a wind reversal and failing treatment are combined, the planner put out none of the 8 fires. It still lost less ground than the simple rule on all 8.
- The safety check uses our own simulator. If real fire moves in ways the simulator does not know, an order that passes can still be unsafe.
- We also changed how the fire spreads in ways the planner does not know, with crews an hour late. Over the first 8 such fires it lost 906 hectares on average, the trained rule 907 and the simple threat rule 1,880. So there it was no better than the trained rule. With 6 more fires the averages over all 14 were 627, 734 and 1,552. These runs are not saved here.
- We added message rules after seeing which test messages failed, such as "half an hour ago". Those messages can no longer count as an unseen test.
- In the strategy tests above, the planner sees the true current fire. Under Blackout it gives first-wave advice, and its effect there is not measured against a true fire.
- New-fire risk ranks days and places. Its percentages are not calibrated for this grid. It was trained on 40 fire cases.
- Flying embers and flare-ups are optional switches under Simulate, off by default. Their rates are our assumption, because the data has no evidence for them. Crown fire is not modelled.
- Synthetic benchmark only. Not for use on real fires.

## Sources and disclosure

- Organisers' Mission 1 and Blackout datasets.
- Next Day Wildfire Spread (real satellite fire maps), used only as a starting point for two of the four correcting networks.
- NASA FIRMS MODIS detections, Open-Meteo weather, UCI Algerian Forest Fires (new-fire risk only).
- Adaption (Adaptive Data) wrote the field messages from our facts. It was not used for any forecast.
- Libraries: PyTorch, scikit-learn, LightGBM, SciPy, pandas, NumPy.
- Methods adapted from published work: detection likelihood from fire arrival time (Haley et al. 2018), look-ahead particle filters (Ju, Heng and Jacob 2021), local particle filters (Farchi and Bocquet 2018), equilibrium moisture (Van Wagner and Pickett). No simulator source code was copied.
- Film voice: Kokoro (Apache 2.0).
- Built with AI assistance (Claude Code).
