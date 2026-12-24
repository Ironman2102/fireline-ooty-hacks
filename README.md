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

Synthetic benchmark only. Not for use on real fires. Built with AI assistance (Claude Code).
