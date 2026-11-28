# MatchLens 🏏 — Sports Match Summarizer (Prototype 02)

Detects **sixes, fours, wickets, fifties and centuries** in a cricket clip by analysing
the **commentary** *and* the **crowd's reaction**, then builds a timestamped match report.

## Quick start (Windows)
Double-click **run_windows.bat**  — or run manually:

```bash
py -m venv venv
venv\Scripts\activate
py -m pip install -r requirements.txt
py -m pip install -r requirements-whisper.txt   # recommended
py -m streamlit run app.py
```
First Whisper run downloads a ~150 MB model once (needs internet). Google engine also needs internet.

## Why sixes were being missed in the old version (all fixed)
| Cause | Fix |
|---|---|
| A "guard" list blocked real sixes: *"gone for six"*, *"gone a long way"* | Guards removed; replaced with precise context rules |
| Google returns digits ("6 runs") but the regex only knew the word "six" | Digit/word normalisation (6, 4, 50, 100, sixer, sixes) |
| Few phrases | 40+ rules: maximum, into the stands, over the ropes, out of the ground, clears the boundary... |
| 20-second chunks, one event per chunk | Sentence-level parsing, many events per chunk, precise timestamps |
| Speech-only: one misheard word = missed six | **Crowd-roar detector** + fusion; unmatched roars flagged as "Big Moment" |
| Google STT struggles with crowd noise | Whisper (offline) + speech-enhancing audio filter + cricket vocabulary prompt |
| Scoreboard talk caused false hits | "India 186 for 4", "need six runs", "four wickets", "not out", "wicketkeeper"... ignored |

## New features
- Confidence score per moment; ✓ "crowd confirmed" badge when commentary and roar agree
- Loudness timeline with event markers
- **Moment player**: jump straight to any detected moment in the video
- Live sidebar filters (confidence, crowd sensitivity) — no re-analysis needed
- Downloads: text report + CSV
- "Test the detector" box: paste commentary lines and see detection instantly (no video needed)

## Tips for best results
1. Use clips with live commentary audio (not music-only highlight reels).
2. Pick **Whisper** in the sidebar; try `small.en` for more accuracy.
3. If something is missed, lower *Minimum confidence* or *Crowd sensitivity*.

## Run the tests
```bash
py tests/test_core.py
```

## Honest limitations
Audio-only analysis. It does not look at video frames, read the scoreboard, or track the ball,
so it cannot *verify* an event visually. Quiet commentary, music overlays, or non-English
commentary reduce accuracy. Crowd-only moments are unverified hints. No tool reaches 100% accuracy;
the confidence score and review list exist so you can judge each moment yourself.
Future work: CNN/LSTM frame analysis, scoreboard OCR, neural summarisation.
