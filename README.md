# Fireline

Team 245, Ooty Hacks 2026. Mission 1 (The Fireline) and the bonus mission (The Blackout).

Fireline finds a wildfire it cannot fully see, says which sensor is wrong, and refuses crew orders that look unsafe in its tests.

[![Watch the film](fireline_commander/web/film.jpg)](fireline_commander/web/film.mp4)

- **Film (2 minutes):** [`fireline_commander/web/film.mp4`](fireline_commander/web/film.mp4)
- **Slides:** [`fireline_commander/demo/slides.pdf`](fireline_commander/demo/slides.pdf)
- **Methods, results and limits:** [`fireline_commander/README.md`](fireline_commander/README.md)
- **Blind forecasts for The Blackout:** [`fireline_commander/outputs/blind_predictions.csv`](fireline_commander/outputs/blind_predictions.csv)
- **How we used Adaption (7,600 messages in two rounds, 816 rejected):** [`fireline_commander/adaption/DATA_CARD.md`](fireline_commander/adaption/DATA_CARD.md)
- **Every feature we studied, and what we built:** [`fireline_commander/reports/feature_register.csv`](fireline_commander/reports/feature_register.csv)

## Run it

Needs 64-bit Python 3.12, 3.13 or 3.14. An NVIDIA GPU makes simulations much faster.

```
cd fireline_commander
python -m pip install -r requirements.txt
python -m fireline.server
```

The dashboard opens in your browser. After installation it needs no internet.
On Windows you can double-click `run_fireline.bat`. `run_all.bat` rebuilds the results, which takes well over an hour. It does not repeat the neural networks, their exam or the Adaption messages; those are saved here.

## How to use it, and how long each part takes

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

Synthetic benchmark only. Not for use on real fires. Built with AI assistance (Claude Code).
