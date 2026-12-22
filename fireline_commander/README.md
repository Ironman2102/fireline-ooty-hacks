# Fireline

Team 245, Ooty Hacks 2026, Mission 1 (The Fireline) and bonus mission (The Blackout).

Fireline finds a wildfire it cannot fully see, says which sensor is wrong, and sends crews only where they can get back out.

**Start:** double-click `run_fireline.bat`. **Rebuild every result:** `run_all.bat`. Both run without internet once Python and `requirements.txt` are installed.

**Read next:** `adaption/DATA_CARD.md` (how we used Adaption), `reports/feature_register.csv` (every feature we found, and whether we built it).

## Main results

All fires are synthetic. Every strategy meets the same fires with the same luck.

| Situation | No action | Nearest fire | Simple threat rule | Trained rule | Our planner | Fires our planner put out |
|---|---|---|---|---|---|---|
| As supplied | 3,149 | 889 | 66 | 38 | **24** | 12 of 12 |
| Wind reverses | 3,323 | 1,192 | 60 | 29 | **26** | 8 of 8 |
| Crews leave 1 hour late | 3,111 | 2,072 | 2,047 | 443 | **143** | 8 of 8 |
| Two fires | 3,413 | 1,870 | 720 | 212 | **73** | 8 of 8 |
| Treatment works 70% of the time | 3,111 | 1,799 | 1,543 | 309 | **32** | 8 of 8 |
| All of these together | 3,335 | 3,061 | 3,224 | 2,740 | **2,511** | 1 of 8 |

Average hectares burned; lower is better.

**The hardest case is mostly a physical limit.** When crews leave an hour late, the fire grows faster than six crews can treat it. The trained rule then stops 0 of 64 fires with 6 crews, 36 with 12 and 64 with 18. Waiting in better places before the fire also helps: with no delay, stopped fires rise from 71 to 137 of 192.

**Finding the hidden fire.** On CAL01, error is 19 to 45% lower than a forecast without sensors. On 12 invented fires it was lower on 11 or 12 of them, depending on the question. A running sensor fault was found in 40 of 40 checks, with no false accusation in 197.

## How it works

| Step | File | Method |
|---|---|---|
| Clean data | `fireline/preprocess.py` | Units, duplicates and gaps repaired. Broken readings are flagged and kept as evidence |
| Learn spread | `fireline/ignition.py` | Logistic model of cell-to-cell ignition from 12,000 organiser transitions; whole fires held out for testing |
| Simulate | `fireline/engine.py` | Stochastic fire on the GPU: slope, fuel, moisture, wind, humidity and temperature, burnout |
| New-fire risk | `fireline/risk.py` | Dryness compared with what is normal for each place; Nilgiris satellite fires and weather |
| Sensor on trial | `fireline/faults.py` | Each source is judged against a belief built from the other three |
| Hidden fire | `fireline/belief.py` | Look-ahead particle ensemble with regional weights. Late packets are scored at the step they were measured |
| Units | `fireline/ops.py` | Travel, capacity, cooldown; orders tested on imagined futures with two follow-up rules |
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
| The planner cannot see future wind | `tests/test_ops.py::test_planner_cannot_see_true_wind` | `pytest tests` |
| Spread model scores on unseen fires | `reports/ignition_model.json` | `python -m fireline.ignition` |
| Blackout error on CAL01 | `reports/blackout_cal01_scores.csv` | `python -m fireline.blackout` |
| Strategy comparison | `reports/compare_*.csv` | `python -m fireline.compare CASE` |
| Method works on other fires | `reports/stress.json` | `python -m fireline.stress 12` |
| What would win the hardest case | `reports/limits.json`, `reports/standby.json` | `python -m fireline.limits`, `python -m fireline.standby` |
| Message reader, three-way comparison | `reports/field_reports.json` | `python -m fireline.message_model full` |
| New-fire risk on an unseen season and country | `reports/ignition_risk.json` | `python -m fireline.risk` |

Blind forecasts: `outputs/blind_predictions.csv`, 40,960 rows, four probabilities each: burning now, reached by now, newly reached within 30 and within 60 minutes. Each is the mean of six independent runs. The dashboard shows these same numbers at the five checkpoints.

## Assumptions

- Row number increases to the north. CAL01 supports this: next-30-minute ranking falls from 0.82 to 0.60 at step 30 with the map flipped.
- `capacity_cells` is cells treated per deployment. Cooldown starts when work ends. Work takes 1 minute per cell of capacity. The brief defines none of these.
- A cell burns for 4 to 7 steps, measured on CAL01.
- Blind forecasts assume nobody is fighting the fire.

## Limits

- CAL01 is one fire and our settings were chosen on it, so its scores are optimistic. Blind accuracy is unknown.
- The invented fires use our own spread equation plus deliberate errors. They test the method, not the equation. That test used one run per forecast, not six.
- Stand-by points were chosen with our own fire-risk map, and the 24 random test starts were drawn from the same map. Real gains would be smaller if that map is wrong.
- The message reader was tested on 30 messages that Adaption did not write. Our AI assistant wrote them, not real field staff. The test is small. Rejected messages were often ones with typos our checker could not read, so the training set is slightly too clean.
- Correcting faulty sensors explains the data well but improves the forecast only slightly.
- When two fires, a late start, a wind reversal and failing treatment are combined, the planner put out 1 fire in 8.
- In those tests the planner sees the true current fire. Under Blackout it gives first-wave advice, and its effect there is not measured against a true fire.
- New-fire risk ranks days and places. Its percentages are not calibrated for this grid. It was trained on 40 fire cases.
- Flying embers and flare-ups are optional switches under Simulate, off by default. Their rates are our assumption, because the data has no evidence for them. Crown fire is not modelled.
- Synthetic benchmark only. Not for use on real fires.

## Sources and disclosure

- Organisers' Mission 1 and Blackout datasets.
- NASA FIRMS MODIS detections, Open-Meteo weather, UCI Algerian Forest Fires (new-fire risk only).
- Adaption (Adaptive Data) wrote the field messages from our facts. It was not used for any forecast.
- Libraries: PyTorch, scikit-learn, LightGBM, SciPy, pandas, NumPy.
- Methods adapted from published work: detection likelihood from fire arrival time (Haley et al. 2018), look-ahead particle filters (Ju, Heng and Jacob 2021), local particle filters (Farchi and Bocquet 2018), equilibrium moisture (Van Wagner and Pickett). No simulator source code was copied.
- Built with AI assistance (Claude Code).
