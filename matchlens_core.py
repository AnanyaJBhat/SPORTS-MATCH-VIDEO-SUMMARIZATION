"""
MatchLens core engine (no Streamlit imports, so it can be unit-tested).

Pipeline
  1. extract_audio()        FFmpeg -> raw 16 kHz mono WAV (+ speech-enhanced WAV)
  2. transcribe_*()         Whisper (offline) or Google (online) -> timed segments
  3. find_events()          robust commentary parser (digits, synonyms, guards)
  4. detect_crowd_peaks()   crowd-roar / excitement detector from audio energy
  5. fuse()                 commentary + crowd evidence -> confidence-scored events
  6. build_summary()        narrative match summary
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

EVENT_ORDER = ["Six", "Four", "Wicket", "Fifty", "Century"]
CROWD_LABEL = "Big Moment"

# --------------------------------------------------------------------------
# 1. Text normalisation
# --------------------------------------------------------------------------
_NUM = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)"

# "India 186 for 4", "one hundred and eighty for four" -> scoreboard talk, not events
_SCORELINE = re.compile(
    r"\b\d{1,3}\s*(?:for|/|-)\s*\d{1,2}\b"
    r"|\b(?:\w+ty|hundred)(?:[- ]\w+){0,2}\s+for\s+" + _NUM + r"\b"
)
# "need six runs", "four wickets", "six overs left" -> not an event
_NEEDS = re.compile(
    r"\b(?:need|needs|needed|require|requires|required)\s+(?:\w+\s+){0,3}"
    r"(?:six|four|fifty|hundred)\b"
)
_COUNTS = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:wickets?|overs|balls?|down|men|fielders?|slips?|catchers?|years?|matches|games|innings|hundred|"
    r"more|to win|to go|runs? (?:needed|required|to win|to get))\b"
)


def normalize(text: str) -> str:
    """Lower-case and repair typical speech-to-text quirks."""
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"wicket[\s-]?keeper\w*", " keeper ", t)        # not a dismissal
    t = _SCORELINE.sub(" ", t)
    t = re.sub(r"\bsix(?:er|ers)\b", "six", t)                  # "sixer"
    t = re.sub(r"\bsixes\b", "six", t)
    t = re.sub(r"\bfours\b", "four", t)
    # Google returns digits: "6 runs", "for 4", "50", "100"
    t = re.sub(r"(?<![\d.,])6(?![\d.,]|\s*th\b)", " six ", t)
    t = re.sub(r"(?<![\d.,])4(?![\d.,]|\s*th\b)", " four ", t)
    t = re.sub(r"(?<![\d.,])50(?![\d.,])", " fifty ", t)
    t = re.sub(r"(?<![\d.,])100(?![\d.,])", " hundred ", t)
    t = _NEEDS.sub(" ", t)
    t = _COUNTS.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


# --------------------------------------------------------------------------
# 2. Event rules  (label, regex, weight)
# --------------------------------------------------------------------------
def _r(p):
    return re.compile(p)


RULES = [
    # ---------------- SIX ----------------
    ("Six", _r(r"\bsix\b"), 0.92),
    ("Six", _r(r"\bmaximum\b"), 0.85),
    ("Six", _r(r"\b(?:into|in|over|onto) the (?:stands|crowd|stand|upper tier|second tier|roof|rooftop)\b"), 0.85),
    ("Six", _r(r"\b(?:over|clears?|cleared|clearing|sails? over|soars? over|clean over) (?:the )?(?:ropes?|boundary|fence|boundary rope|long[- ]?on|long[- ]?off|cow corner|midwicket|mid[- ]wicket)\b"), 0.82),
    ("Six", _r(r"\bout of the (?:ground|park|stadium)\b"), 0.85),
    ("Six", _r(r"\bgone (?:a )?(?:long|very long) way\b"), 0.75),
    ("Six", _r(r"\bgone all the way\b"), 0.75),
    ("Six", _r(r"\b(?:flat|straight|huge|massive|monster|colossal|mighty|towering) (?:hit|six|blow|shot)\b"), 0.65),
    ("Six", _r(r"\b(?:launched|launches|smoked|smashed|dispatched|hammered|slog(?:ged|s)?|heaved|lofted|slammed) (?:it )?(?:\w+ ){0,3}(?:over|into) "), 0.62),
    ("Six", _r(r"\bup and over\b"), 0.6),
    ("Six", _r(r"\b(?:fans|spectators|crowd) (?:catch|catches|caught) (?:it|that)\b"), 0.8),
    ("Six", _r(r"\bsomeone in the (?:stands|crowd) (?:will|has|is)\b"), 0.8),
    ("Six", _r(r"\bhelicopter shot\b"), 0.5),
    # ---------------- FOUR ----------------
    ("Four", _r(r"\bfour\b"), 0.85),
    ("Four", _r(r"\bboundary\b"), 0.66),
    ("Four", _r(r"\b(?:to|through|past|beats?) the (?:ropes?|fence)\b"), 0.66),
    ("Four", _r(r"\b(?:races|raced|racing|speeds|sped|rushes|rushed) (?:away )?(?:to|for|through|past)\b"), 0.55),
    ("Four", _r(r"\b(?:pierces|finds|splits|threads) the (?:gap|field|fielders?|ring)\b"), 0.58),
    ("Four", _r(r"\b(?:cracked|crashed|punched|driven|pulled|cut|flicked|glanced|swept|slapped|whipped)\b.{0,30}\b(?:boundary|ropes?|fence)\b"), 0.72),
    ("Four", _r(r"\b(?:no need to run|didn't need to run|won't need to run)\b"), 0.7),
    # ---------------- WICKET ----------------
    ("Wicket", _r(r"\bwickets?\b"), 0.82),
    ("Wicket", _r(r"\b(?:clean )?bowled\b"), 0.85),
    ("Wicket", _r(r"\bcaught\b"), 0.82),
    ("Wicket", _r(r"\b(?:lbw|leg before(?: wicket)?)\b"), 0.9),
    ("Wicket", _r(r"\bstumped\b|\bstumping\b"), 0.9),
    ("Wicket", _r(r"\brun[- ]?out\b"), 0.9),
    ("Wicket", _r(r"\bdismiss(?:ed|al)\b"), 0.85),
    ("Wicket", _r(r"\b(?:is|he's|he is|that's|thats|given|goes|and|he is given|looks|looking) out\b"), 0.78),
    ("Wicket", _r(r"\b(?:edged|edge) and (?:taken|caught|gone)\b|\btaken (?:at|by|behind|in the) \w+"), 0.8),
    ("Wicket", _r(r"\b(?:howzat|how's that|how is that|big appeal|huge appeal)\b"), 0.55),
    ("Wicket", _r(r"\bwalks? back\b|\bthe finger goes up\b|\bumpire raises (?:the|his) finger\b"), 0.7),
    ("Wicket", _r(r"\bcatch(?:es)?\b"), 0.6),
    ("Wicket", _r(r"\btimber\b|\bcleaned (?:him )?up\b|\brattled the stumps\b"), 0.85),
    # ---------------- FIFTY ----------------
    ("Fifty", _r(r"\bfifty\b"), 0.82),
    ("Fifty", _r(r"\bhalf[- ]?century\b"), 0.9),
    ("Fifty", _r(r"\b(?:raises|raising) (?:his|the) bat\b"), 0.58),
    # ---------------- CENTURY ----------------
    ("Century", _r(r"\bcentury\b"), 0.82),
    ("Century", _r(r"\bhundred\b"), 0.68),
    ("Century", _r(r"\b(?:three figures|a ton|his ton|brings up (?:a|his) ton|ton up)\b"), 0.78),
    ("Century", _r(r"\bdouble (?:century|hundred)\b"), 0.9),
]

# Phrases that cancel a label inside one sentence.
NEGATIONS = {
    "Wicket": _r(r"\bbetween the wickets\b|\bpartnership\b|\bwicket stand\b|\bnot out\b|\bdropped\b|\bno[- ]ball\b|\bmisses? the stumps\b|\bjust (?:missed|over) the stumps\b|\bfielding\b|\bpitch\b|\bsurface\b"),
    "Century": _r(r"\bhundred (?:percent|per cent)\b|\bcentury (?:stand|partnership)\b|\b(?:hundred|century) (?:and|for)\b.*\bfor\b"),
    "Four": _r(r"\bfour[- ]?ball\b|\bno[- ]ball\b"),
}


def _split_sentences(text: str):
    """Yield (sentence, start_char_offset)."""
    pos = 0
    for part in re.split(r"(?<=[.!?])\s+", text):
        if part.strip():
            yield part, text.find(part, pos)
            pos = text.find(part, pos) + len(part)


def _analyse(raw: str):
    """Return {label: (confidence, fraction_of_sentence_where_keyword_sits)}."""
    norm = normalize(raw)
    if not norm:
        return {}
    best = {}
    for label, rx, w in RULES:
        m = rx.search(norm)
        if m:
            score = min(0.98, w + (0.04 if len(rx.findall(norm)) > 1 else 0.0))
            if score > best.get(label, (0, 0))[0]:
                best[label] = (score, m.start() / max(len(norm), 1))
    for label, rx in NEGATIONS.items():
        if label in best and rx.search(norm):
            if label == "Wicket" and best[label][0] >= 0.88:
                best[label] = (best[label][0] - 0.1, best[label][1])
            else:
                best.pop(label, None)
    # Six beats a weak four ("over the boundary" is a six, not a four)
    if "Six" in best and "Four" in best and best["Four"][0] < 0.8:
        best.pop("Four")
    # keep only the stronger milestone if both words appear
    if "Century" in best and "Fifty" in best:
        best.pop("Fifty" if best["Century"][0] >= best["Fifty"][0] else "Century")
    return best


def analyse_sentence(raw: str):
    """Return {label: confidence} for one sentence."""
    return {k: v[0] for k, v in _analyse(raw).items()}


def find_events(segments, min_conf: float = 0.55, dedupe_window: float = 6.0):
    """segments: [{'start','end','text'}] -> list of commentary events."""
    events = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start, end = float(seg["start"]), float(seg.get("end", seg["start"] + 10))
        span = max(end - start, 0.1)
        for sentence, offset in _split_sentences(text):
            for label, (conf, frac) in _analyse(sentence).items():
                if conf < min_conf:
                    continue
                pos = (offset + frac * len(sentence)) / max(len(text), 1)
                events.append({
                    "time": start + span * min(max(pos, 0.0), 1.0),
                    "event": label,
                    "commentary": sentence.strip(),
                    "confidence": round(conf, 2),
                    "source": "commentary",
                    "crowd_z": None,
                })
    return dedupe(events, dedupe_window)


def dedupe(events, window: float = 5.0):
    """Merge the same event type seen repeatedly (overlapping chunks)."""
    out = []
    for e in sorted(events, key=lambda x: x["time"]):
        merged = False
        for o in reversed(out):
            if e["time"] - o["time"] > window:
                break
            if o["event"] == e["event"]:
                if e["confidence"] > o["confidence"]:
                    o.update(commentary=e["commentary"], confidence=e["confidence"])
                merged = True
                break
        if not merged:
            out.append(dict(e))
    return out


# --------------------------------------------------------------------------
# 3. Audio: extraction + crowd-roar detection
# --------------------------------------------------------------------------
def extract_audio(ffmpeg: str, video_path: str, raw_wav: str, speech_wav: str):
    """Create a raw mono 16 kHz WAV and a speech-enhanced WAV. Returns (ok, error)."""
    base = [ffmpeg, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000"]
    p = subprocess.run(base + ["-acodec", "pcm_s16le", raw_wav], capture_output=True, text=True)
    if p.returncode != 0:
        return False, (p.stderr or "")[-600:]
    af = "highpass=f=120,lowpass=f=4500,dynaudnorm=f=150:g=15"
    p2 = subprocess.run(base + ["-af", af, "-acodec", "pcm_s16le", speech_wav], capture_output=True, text=True)
    if p2.returncode != 0:                       # fall back to raw audio
        subprocess.run(base + ["-acodec", "pcm_s16le", speech_wav], capture_output=True, text=True)
    return True, ""


def read_wav(path: str):
    with wave.open(path, "rb") as wf:
        rate = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return data, rate


def loudness_db(samples: np.ndarray, rate: int, win: float = 0.5):
    n = max(int(rate * win), 1)
    k = len(samples) // n
    if k == 0:
        return np.array([]), win
    x = samples[: k * n].astype(np.float64) / 32768.0
    rms = np.sqrt(np.mean(x.reshape(k, n) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-6), win


def detect_crowd_peaks(db: np.ndarray, win: float = 0.5, sensitivity: float = 2.0, min_gap: float = 7.0):
    """
    Find sudden, sustained loudness surges (crowd roars / commentator shouts).
    Returns list of {'time' (onset), 'peak_time', 'z'} sorted by time.
    """
    if len(db) < 8:
        return []
    med = float(np.median(db))
    mad = max(float(np.median(np.abs(db - med))) * 1.4826, 1.5)
    smooth = np.convolve(db, np.ones(3) / 3, mode="same")
    z = (smooth - med) / mad

    cand = [i for i in range(1, len(z) - 1) if z[i] >= sensitivity and z[i] >= z[i - 1] and z[i] >= z[i + 1]]
    cand.sort(key=lambda i: z[i], reverse=True)
    gap = max(int(min_gap / win), 1)
    chosen = []
    for i in cand:
        if any(abs(i - j) < gap for j in chosen):
            continue
        # must be sustained (a roar), not a single click: ~1.5 s above 60% of the threshold
        seg = z[max(i - 1, 0): i + 3]
        if float(np.mean(seg)) < sensitivity * 0.6:
            continue
        chosen.append(i)
    peaks = []
    for i in sorted(chosen):
        j = i
        while j > 0 and z[j - 1] > sensitivity * 0.5 and (i - j) * win < 4:
            j -= 1
        peaks.append({"time": j * win, "peak_time": i * win, "z": float(z[i])})
    return peaks


# --------------------------------------------------------------------------
# 4. Fusion
# --------------------------------------------------------------------------
def fuse(events, peaks, segments, include_crowd_only: bool = True, before: float = 6.0, after: float = 6.0):
    fused = [dict(e) for e in events]
    used = set()
    for e in fused:
        best, best_d = None, None
        for idx, p in enumerate(peaks):
            d = p["time"] - e["time"]
            if -after <= d <= before or -before <= d <= after:
                if best is None or abs(d) < best_d:
                    best, best_d = idx, abs(d)
        if best is not None:
            used.add(best)
            e["source"] = "commentary+crowd"
            e["crowd_z"] = round(peaks[best]["z"], 1)
            e["confidence"] = round(min(0.99, e["confidence"] + 0.15), 2)
    if include_crowd_only:
        for idx, p in enumerate(peaks):
            if idx in used:
                continue
            near = [s["text"] for s in segments
                    if s.get("text") and s["end"] >= p["time"] - 3 and s["start"] <= p["time"] + 8]
            fused.append({
                "time": p["time"],
                "event": CROWD_LABEL,
                "commentary": (" ".join(near)[:260] if near else "No clear commentary recognised here."),
                "confidence": round(min(0.8, 0.4 + 0.07 * p["z"]), 2),
                "source": "crowd",
                "crowd_z": round(p["z"], 1),
            })
    return sorted(fused, key=lambda x: x["time"])


# --------------------------------------------------------------------------
# 5. Transcription back-ends
# --------------------------------------------------------------------------
CRICKET_PROMPT = ("Cricket commentary. Six! Four! Wicket! Bowled, caught, LBW, run out, stumped. "
                  "Over the ropes, into the stands, boundary, maximum, half century, century, "
                  "cover drive, pull shot, yorker, bouncer, no ball, free hit.")


def whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def load_whisper(model_name: str = "base.en"):
    from faster_whisper import WhisperModel
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe_whisper(model, wav_path: str, duration: float, progress_cb=None):
    segments, _ = model.transcribe(
        wav_path, language="en", beam_size=5, vad_filter=False,
        condition_on_previous_text=False, initial_prompt=CRICKET_PROMPT,
    )
    out = []
    for s in segments:
        out.append({"start": float(s.start), "end": float(s.end), "text": s.text.strip()})
        if progress_cb:
            progress_cb(min(s.end / max(duration, 1.0), 1.0))
    return out


def transcribe_google(wav_path: str, language: str = "en-IN", chunk: float = 12.0,
                      overlap: float = 2.0, progress_cb=None, workers: int = 3):
    import speech_recognition as sr
    data, rate = read_wav(wav_path)
    step = int((chunk - overlap) * rate)
    size = int(chunk * rate)
    jobs = []
    for start in range(0, len(data), max(step, 1)):
        piece = data[start: start + size]
        if len(piece) < rate:                      # < 1 s tail
            break
        if int(np.max(np.abs(piece))) < 150:       # digital silence
            continue
        jobs.append((start / rate, piece))
        if start + size >= len(data):
            break

    def work(job):
        t0, piece = job
        rec = sr.Recognizer()
        audio = sr.AudioData(piece.tobytes(), rate, 2)
        last = None
        for _ in range(3):
            try:
                return {"start": t0, "end": t0 + len(piece) / rate, "text": rec.recognize_google(audio, language=language)}
            except sr.UnknownValueError:
                return {"start": t0, "end": t0 + len(piece) / rate, "text": ""}
            except sr.RequestError as exc:
                last = exc
        raise RuntimeError("Online speech recognition could not be reached. Check your internet connection.") from last

    results, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, j) for j in jobs]
        for f in as_completed(futures):
            results.append(f.result())
            done += 1
            if progress_cb:
                progress_cb(done / max(len(futures), 1))
    return sorted((r for r in results if r["text"]), key=lambda r: r["start"])


# --------------------------------------------------------------------------
# 6. Summary
# --------------------------------------------------------------------------
def stamp(seconds: float) -> str:
    m, s = divmod(int(max(seconds, 0)), 60)
    return f"{m:02d}:{s:02d}"


def build_summary(events, duration: float):
    from collections import Counter
    real = [e for e in events if e["event"] != CROWD_LABEL]
    crowd = [e for e in events if e["event"] == CROWD_LABEL]
    counts = Counter(e["event"] for e in real)
    if not events:
        return ("No key moments were detected. Try a clip with clearer commentary, "
                "or raise the crowd-sensitivity slider in the sidebar.")
    PLURAL = {"Six": ("six", "sixes"), "Four": ("four", "fours"), "Wicket": ("wicket", "wickets"),
              "Fifty": ("fifty", "fifties"), "Century": ("century", "centuries")}
    parts = []
    if real:
        bits = [f"{counts[k]} {PLURAL[k][0] if counts[k] == 1 else PLURAL[k][1]}" for k in EVENT_ORDER if counts.get(k)]
        parts.append(f"In this {stamp(duration)} clip, MatchLens identified " + ", ".join(bits) + ".")
        top = max(real, key=lambda e: (e["event"] in ("Six", "Wicket", "Century"), e["confidence"]))
        parts.append(f"The standout moment is a {top['event'].lower()} at {stamp(top['time'])}"
                     + (", confirmed by a crowd reaction." if top["source"] == "commentary+crowd" else "."))
    if crowd:
        n = len(crowd)
        parts.append(f"{n} additional crowd-driven moment{'s' if n != 1 else ''} "
                     f"(loud reaction{'s' if n != 1 else ''} with no clear commentary match) "
                     f"{'are' if n != 1 else 'is'} flagged for manual review.")
    return " ".join(parts)
