# Datasets: Mission 1, The Fireline (Team 245)

Collected 19 Dec 2026, before any model was built. Row counts are raw, before cleaning.
Only folders 02 (the four India files), 04, 17 and 18 are in this repository, because only they are used by the code. The other rows list what we collected and looked at. The download scripts are not included.
The organisers' own data is in `fireline_commander/data/raw`.

| Folder | What it is | Rows | Useful for | Watch out for |
|---|---|---|---|---|
| 01_tamilnadu_fire_alerts | Tamil Nadu forest fire alerts by range and beat | 4,471 (219 Nilgiris) | Local ignition risk | Latin-1 encoding; degrees/minutes/seconds; two empty columns |
| 02_nasa_firms | NASA MODIS fire detections: India 2021-24; Turkey, Greece, Portugal 2023 | 345,246 India + 13,375 other (537 near the Nilgiris) | Ignition risk, testing in other countries | Includes crop burning and industry; filter on `type` and `confidence` |
| 03_uci_portugal | Weather + burned area | 517 | Fire size | Small; many zero-area fires |
| 04_uci_algeria | Weather + fire / no fire | about 244 | Ignition risk | Two regions stacked in one file |
| 05_wildfire_sim_maps | Canopy, density and slope of real US fire sites | 6 maps | Simulator terrain | Maps, not fire outcomes |
| 06_california_farsite_1217_fires | Simulated fires: ignition point and burned area | 1,217 fires | Testing spread | Simulated, not observed |
| 07_california_weather_fire | Daily weather | 14,976 | Weather patterns | No fire label in this version |
| 08_ignitions_kanari | Recent fires worldwide | 10,000 | Ignition, intensity | Detection based |
| 09_text_fire_qa | Conditions -> fire risk level | 1,002 | Adaption text model | In Chinese |
| 10_text_disaster_messages | Labelled disaster messages | 23,675 | Reading ground reports | Licence not stated |
| 11_text_emergency_response | Scenario -> recommended actions | 100 | Adaption text model | Very small |
| 12_supply_dispatch | Supply allocation example | 7 | Idea only | Too small to train on |
| 13_california_incidents | CAL FIRE incidents | 3,933 | Fire size, containment | Missing dates |
| 14_fire_unit_dispatch_sf | Fire unit dispatch and arrival times | 15,000 | Unit travel and busy times | City fires, not forest |
| 15_us_wildfire_containment | US wildfires of 10+ acres with containment time | 12,000 | Containment time | Crew size known for only 2,165 |
| 16_firefighting_fleet_planning | Drone fleet + fire zones -> mission plan | 25,000 | Coordination, Adaption text model | 24,068 plans are rule-generated |
| 17_nilgiris_weather | Daily weather, Dec-Jun 2021-24, 18 points | 14,202 | Joining to 01 and 02 | Modelled weather, coarse grid |
| 18_blackout_synthetic | 18 invented fires, one ordinary and 17 with a kind of trouble, in the organisers' Blackout format, with answers | 18 fires | Trying the Blackout model on hard cases | Invented by our own generator (`fireline/synth.py`) |

A large set, Next Day Wildfire Spread, is also not included because of its size. It has real fire maps on 64 x 64 grids
(terrain, wind, weather, vegetation, fire today -> fire tomorrow). Cells are 1 km and steps are 1 day,
while the mission uses 100 m and 10 minutes.

Not used: FORFIRE 2026 (confidential); WiDS 2026 (needs your own Kaggle login, no sharing).
Always keep a test portion aside that the model never sees.
