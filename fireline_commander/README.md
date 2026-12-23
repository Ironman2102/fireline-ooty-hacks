# Fireline

Team 245, Ooty Hacks 2026, Mission 1 (The Fireline) and bonus mission (The Blackout).

Fireline finds a wildfire it cannot fully see, says which sensor is wrong, and sends crews only where they can get back out.

**Start:** double-click `run_fireline.bat`. **Rebuild every result:** `run_all.bat`. Both run without internet once Python and `requirements.txt` are installed.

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
| All of these together | 3,335 | 2,848 | 3,204 | 2,631 | **2,355** | 0 of 8 |

Average hectares burned; lower is better.

**Crew safety.** Before any order is given, it is tested on imagined fires with the wind as it is and turned 90, 180 and 270 degrees. If fire is on the road while the crew passes, or at the work spot before it can finish and leave, in 10% or more of them, the order is refused and a way round is tried. Afterwards, a separate check replays every order on the true fire:

| Strategy | Orders where fire met the crew |
|---|---|
| Nearest fire | 147 of 3,818 (3.9%) |
| Simple threat rule | 996 of 2,245 (44.4%) |
| Trained rule | 577 of 1,749 (33.0%) |
| **Our planner** | 10 of 1,324 (0.8%) |

- Safety has a price. An earlier version of our planner had no such check. It burned less (143 instead of 236 hectares when crews leave an hour late), but in that case fire reached the work spot in 12 of the 60 orders we checked. We chose the safer one.
- "Refused at 10%" is not "zero risk". The table shows what still went wrong.

**The hardest case is mostly a physical limit.** When crews leave an hour late, the fire grows faster than six crews can treat it. The trained rule then stops 1 of 64 fires with 6 crews, 38 with 12 and 64 with 18. Waiting in better places before the fire also helps: with no delay, stopped fires rise from 71 to 141 of 192.

**Finding the hidden fire.** On CAL01, error is 20 to 48% lower than a forecast without sensors. On 12 invented fires, before the trained correction was added, it was lower on 11 or 12 of them, depending on the question. A running sensor fault was found in 40 of 40 checks, with no false accusation in 197.

**Tests built to make it fail.** We invented 108 fires with 18 kinds of trouble: silent regions, sensors that lie together, stuck sensors, lost and very late packets, wrong wind, flying embers, a hidden second fire, a wrong starting place and more. They were used only for this exam. A small neural network, trained on 1,300 other invented fires, corrects the simulation.

| Question | Simulation alone | With trained correction | Less error |
|---|---|---|---|
| Burning now | 0.0361 | **0.0321** | 11% |
| Reached by now | 0.0383 | **0.0289** | 25% |
| Newly reached, 30 min | 0.0273 | **0.0250** | 9% |
| Newly reached, 60 min | 0.0453 | **0.0378** | 17% |

- Overall error fell 15.9% (95% range 12.5 to 19.7%). Forecasts worse than a flat guess fell from 106 to 18 of 2,160.
- Five kinds of trouble were never shown in training. Error still fell 6 to 20% on them.
- On CAL01, whose answers were not used to train the network, the gain is small: 1 to 5%. The first two checkpoints were mostly level or slightly worse; the last three were better.
- Still weakest on: fires far slower or faster than expected.

## How it works

| Step | File | Method |
|---|---|---|
| Clean data | `fireline/preprocess.py` | Units, duplicates and gaps repaired. Broken readings are flagged and kept as evidence |
| Learn spread | `fireline/ignition.py` | Logistic model of cell-to-cell ignition from 12,000 organiser transitions; whole fires held out for testing |
| Simulate | `fireline/engine.py` | Stochastic fire on the GPU: slope, fuel, moisture, wind, humidity and temperature, burnout |
| New-fire risk | `fireline/risk.py` | Dryness compared with what is normal for each place; Nilgiris satellite fires and weather |
| Sensor on trial | `fireline/faults.py` | Each source is judged against a belief built from the other three |
| Hidden fire | `fireline/belief.py` | Look-ahead particle ensemble with regional weights. Late packets are scored at the step they were measured |
| Trained correction | `fireline/corrector.py` | Four small U-Nets nudge five linked chances per cell, so the answers always agree with each other. Trained only on invented fires |
| Invented fires | `fireline/synth.py`, `fireline/hard_tests.py` | 18 kinds of trouble in the organisers' file format; examples in `datasets/18_blackout_synthetic` |
| Units | `fireline/ops.py` | Travel, capacity, cooldown; orders tested on imagined futures; route and work-spot safety check with detours |
| Learned dispatch | `fireline/train_rule.py` | Five numbers of a dispatch rule, learned on separate practice fires |
| What would win | `fireline/limits.py`, `fireline/standby.py` | Tests more crews, earlier starts and better waiting points |
| Stress test | `fireline/stress.py` | Invented fires with known answers and sensors broken at random |
| Orders in the dark | `fireline/command.py` | Same idea over many possible fires, with a wind-turn safety gate and decision-critical cells |
| Field reports | `fireline/reports_text.py`, `adaption_run.py`, `message_model.py` | Adaption writes realistic messages from our facts; every one is checked; a small offline model learns to read them |
| Dashboard | `fireline/server.py`, `web/` | Local web page, Python standard library server |

## Claims and evidence

| Claim | Evidence | Command |
|---|---|---|
| Later packets cannot affect a forecast | `tests/test_belief.py::test_future_packets_cannot_change_answer` | `pytest tests` |
| Units obey speed, capacity and cooldown | `tests/test_ops.py::test_units_obey_limits` | `pytest tests` |
| Unsafe orders are refused, and a way round is found | `tests/test_ops.py`; column `orders_into_fire` in `reports/compare_*.csv` | `pytest tests` |
| The planner cannot see future wind | `tests/test_ops.py::test_planner_cannot_see_true_wind` | `pytest tests` |
| Spread model scores on unseen fires | `reports/ignition_model.json` | `python -m fireline.ignition` |
| Blackout error on CAL01 | `reports/blackout_cal01_scores.csv` | `python -m fireline.blackout` |
| Strategy comparison | `reports/compare_*.csv` | `python -m fireline.compare CASE` |
| Method works on other fires | `reports/stress.json` | `python -m fireline.stress 12` |
| Trained correction on the exam fires | `reports/hard_tests.json`, `reports/corrector_cal01.csv` | `python -m fireline.hard_tests` (make the exam files first, see `corrector.py`) |
| What would win the hardest case | `reports/limits.json`, `reports/standby.json` | `python -m fireline.limits`, `python -m fireline.standby` |
| Message reader, three-way comparison | `reports/field_reports.json` | `python -m fireline.message_model full` |
| New-fire risk on an unseen season and country | `reports/ignition_risk.json` | `python -m fireline.risk` |

Blind forecasts: `outputs/blind_predictions.csv`, 40,960 rows, four probabilities each: burning now, reached by now, newly reached within 30 and within 60 minutes. Each is the mean of six independent runs, each corrected by the trained network. The dashboard shows these same numbers at the five checkpoints.

## Video

`web/film.mp4` is drawn in code from the saved results (`demo/film`), so the pictures and the numbers cannot disagree. The voice is synthetic (Kokoro, Apache 2.0 licence). The music and sounds are our own, made with NumPy.

## Assumptions

- Row number increases to the north. CAL01 supports this: next-30-minute ranking falls from 0.82 to 0.60 at step 30 with the map flipped.
- `capacity_cells` is cells treated per deployment. Cooldown starts when work ends. Work takes 1 minute per cell of capacity. The brief defines none of these.
- A cell burns for 4 to 7 steps, measured on CAL01.
- Blind forecasts assume nobody is fighting the fire.

## Limits

- CAL01 is one fire and our settings were chosen on it, so its scores are optimistic. Blind accuracy is unknown.
- The exam fires come from the same generator as the training fires, with different random numbers. Real gains on BLIND01 and BLIND02 are more likely to be near the small CAL01 gain than near 16%.
- First teaching the network on 9,336 real satellite fires (Next Day Wildfire Spread) made no clear difference. Two of the four networks still start from it.
- Maps wound back in time ("known now"), and the crew orders, use the simulation without the trained correction.
- The older 12-fire stress test does not use the trained correction. Its fires use our own spread equation plus deliberate errors. They test the method, not the equation. That test used one run per forecast, not six.
- Stand-by points were chosen with our own fire-risk map, and the 24 random test starts were drawn from the same map. Real gains would be smaller if that map is wrong.
- The message reader was tested on 30 messages that Adaption did not write. Our AI assistant wrote them, not real field staff. The test is small. Rejected messages were often ones with typos our checker could not read, so the training set is slightly too clean.
- Correcting faulty sensors explains the data well but improves the forecast only slightly.
- When two fires, a late start, a wind reversal and failing treatment are combined, the planner put out none of the 8 fires. It still lost less ground than the simple rule on all 8.
- The safety check uses our own simulator. If real fire moves in ways the simulator does not know, an order that passes can still be unsafe.
- We added message rules after seeing which test messages failed, such as "half an hour ago". Those messages can no longer count as an unseen test.
- In those tests the planner sees the true current fire. Under Blackout it gives first-wave advice, and its effect there is not measured against a true fire.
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
