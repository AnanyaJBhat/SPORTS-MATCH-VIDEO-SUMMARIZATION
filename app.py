import base64
import html
import io
import os
import shutil
import tempfile
from collections import Counter

import imageio_ffmpeg
import numpy as np
import pandas as pd
import streamlit as st

import matchlens_core as mc

st.set_page_config(page_title="MatchLens | Sports Intelligence", page_icon="🏏",
                   layout="wide", initial_sidebar_state="expanded")

STYLE = {
    "Six": ("🚀", "#f6c66b"),
    "Four": ("🏏", "#4de1d2"),
    "Wicket": ("🎯", "#ff6b81"),
    "Fifty": ("⭐", "#b69cff"),
    "Century": ("💯", "#7ee787"),
    mc.CROWD_LABEL: ("📣", "#8fa8bd"),
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --line:rgba(148,180,210,.16); --muted:#91a6bb; --cyan:#4de1d2; --gold:#f6c66b; }
.stApp { background: radial-gradient(ellipse at 10% 0%, #142b42 0%, #07111f 42%, #050c16 100%); color:#eef6ff; font-family:'DM Sans',sans-serif; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1240px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#f4f8ff !important; }
p, label, .stMarkdown { color:#d7e3ef; }
[data-testid="stSidebar"] { background:#091625; border-right:1px solid var(--line); }
[data-testid="stFileUploader"] { background:rgba(13,27,44,.78); border:1px dashed rgba(77,225,210,.45); border-radius:16px; padding:14px; }
.stButton>button { width:100%; background:linear-gradient(100deg,#27bfb7,#4de1d2); color:#06202a; border:0; border-radius:11px; font-weight:800; min-height:3rem; box-shadow:0 8px 24px rgba(39,191,183,.18); }
.stButton>button:hover { background:linear-gradient(100deg,#54e6d9,#9bf4e9); color:#06202a; border:0; }
.stDownloadButton>button { width:100%; background:#14283b; color:#eaf6ff; border:1px solid var(--line); border-radius:10px; }
div[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(17,39,59,.95),rgba(10,25,40,.95)); border:1px solid var(--line); padding:17px 18px; border-radius:15px; }
div[data-testid="stMetricLabel"] { color:#91a6bb; }
div[data-testid="stMetricValue"] { color:#f5fbff; font-family:'Space Grotesk',sans-serif; }
hr { border-color:var(--line); }
.hero { background:linear-gradient(115deg,rgba(18,49,69,.96),rgba(12,28,47,.92)); border:1px solid rgba(77,225,210,.25); border-radius:22px; padding:27px 30px; margin-bottom:22px; box-shadow:0 18px 50px rgba(0,0,0,.18); }
.eyebrow { color:var(--cyan); letter-spacing:2.2px; font-size:11px; font-weight:800; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:36px; line-height:1.12; font-weight:700; color:#f5fbff; margin:9px 0 8px; }
.hero-sub { color:#a9bfd2; font-size:15px; max-width:720px; }
.pill { display:inline-block; padding:6px 11px; border-radius:99px; background:rgba(77,225,210,.11); color:#73eee1; border:1px solid rgba(77,225,210,.24); font-size:11px; font-weight:700; margin-right:6px; }
.section-label { color:#8fa8bd; font-size:11px; letter-spacing:1.8px; font-weight:800; text-transform:uppercase; margin:10px 0 12px; }
.panel { background:rgba(13,27,44,.88); border:1px solid var(--line); border-radius:17px; padding:19px; }
.step { display:flex; gap:12px; align-items:flex-start; margin:12px 0; }
.step-num { background:rgba(77,225,210,.12); color:#63e8dc; border:1px solid rgba(77,225,210,.25); width:27px; height:27px; min-width:27px; border-radius:9px; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:12px; }
.step-text { color:#c7d7e5; font-size:13px; padding-top:3px; }
.event { background:rgba(18,39,58,.85); border:1px solid var(--line); border-left-width:4px; border-radius:12px; padding:12px 14px; margin:8px 0; }
.event-time { color:var(--gold); font-family:'Space Grotesk',sans-serif; font-weight:700; }
.event-type { font-weight:800; font-size:12px; text-transform:uppercase; letter-spacing:1px; }
.badge { display:inline-block; padding:2px 8px; border-radius:99px; font-size:10px; font-weight:700; margin-left:8px; letter-spacing:.4px; }
.b-ok { background:rgba(126,231,135,.14); color:#7ee787; border:1px solid rgba(126,231,135,.3); }
.b-text { background:rgba(77,225,210,.10); color:#73eee1; border:1px solid rgba(77,225,210,.25); }
.b-crowd { background:rgba(143,168,189,.14); color:#b8cadb; border:1px solid rgba(143,168,189,.3); }
.confbar { height:4px; border-radius:4px; background:rgba(148,180,210,.15); margin-top:9px; overflow:hidden; }
.confbar>div { height:100%; border-radius:4px; }
.small-muted { color:#91a6bb; font-size:12px; }
[data-testid="stAlert"] { border-radius:12px; }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_whisper(name):
    return mc.load_whisper(name)


def run_pipeline(uploaded, engine, language, whisper_model):
    tmp = tempfile.mkdtemp(prefix="matchlens_")
    try:
        ext = os.path.splitext(uploaded.name)[1] or ".mp4"
        vpath = os.path.join(tmp, "input" + ext)
        raw, speech = os.path.join(tmp, "raw.wav"), os.path.join(tmp, "speech.wav")
        with open(vpath, "wb") as f:
            f.write(uploaded.getbuffer())

        bar = st.progress(0.0, text="Extracting audio…")
        ok, err = mc.extract_audio(imageio_ffmpeg.get_ffmpeg_exe(), vpath, raw, speech)
        if not ok:
            if "does not contain any stream" in err or "Output file #0 does not contain" in err:
                st.error("This video has no audio track, so commentary and crowd analysis are impossible.")
            else:
                st.error("Audio extraction failed. Please try another video file (MP4 works best).")
            return None

        data, rate = mc.read_wav(raw)
        duration = len(data) / rate
        if duration < 3:
            st.error("The clip is too short to analyse.")
            return None
        db, win = mc.loudness_db(data, rate)

        bar.progress(0.08, text="Listening to the commentary…")

        def cb(frac):
            bar.progress(min(0.08 + 0.9 * frac, 0.98), text=f"Transcribing commentary… {int(frac * 100)}%")

        if engine == "whisper":
            with st.spinner("Loading Whisper model (the first run downloads it, one-time)…"):
                model = get_whisper(whisper_model)
            segments = mc.transcribe_whisper(model, speech, duration, cb)
        else:
            segments = mc.transcribe_google(speech, language=language, progress_cb=cb)
        bar.progress(1.0, text="Analysis complete")
        return {"duration": duration, "segments": segments, "db": db, "win": win, "engine": engine}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def timeline_svg(db, win, events, duration):
    """Loudness timeline with event markers, returned as an <img> data-URI (theme-safe)."""
    W, H, PAD_T, PAD_B, PAD_L = 1000, 210, 34, 30, 14
    sm = np.convolve(db, np.ones(3) / 3, mode="same")
    lo, hi = float(np.percentile(sm, 2)), float(np.max(sm))
    span = max(hi - lo, 1e-6)
    n = len(sm)
    step = max(n // 500, 1)
    pts = []
    for i in range(0, n, step):
        x = PAD_L + (i * win / max(duration, 1)) * (W - 2 * PAD_L)
        y = PAD_T + (1 - (sm[i] - lo) / span) * (H - PAD_T - PAD_B)
        pts.append((x, min(max(y, PAD_T), H - PAD_B)))
    base = H - PAD_B
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"{pts[0][0]:.1f},{base} {line} {pts[-1][0]:.1f},{base}"
    tick = 10 if duration <= 90 else 15 if duration <= 180 else 30 if duration <= 480 else 60
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Arial, sans-serif">',
           '<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4de1d2" stop-opacity=".55"/>'
           '<stop offset="1" stop-color="#4de1d2" stop-opacity=".03"/></linearGradient></defs>',
           f'<rect width="{W}" height="{H}" rx="14" fill="#0d1b2c"/>',
           f'<polygon points="{area}" fill="url(#g)"/>',
           f'<polyline points="{line}" fill="none" stroke="#4de1d2" stroke-width="1.6"/>']
    t = 0
    while t <= duration:
        x = PAD_L + t / max(duration, 1) * (W - 2 * PAD_L)
        out.append(f'<line x1="{x:.1f}" y1="{base}" x2="{x:.1f}" y2="{base + 5}" stroke="#5d7389"/>')
        out.append(f'<text x="{x:.1f}" y="{H - 10}" fill="#8fa8bd" font-size="11" text-anchor="middle">{mc.stamp(t)}</text>')
        t += tick
    for e in events:
        color = STYLE.get(e["event"], ("", "#fff"))[1]
        x = PAD_L + e["time"] / max(duration, 1) * (W - 2 * PAD_L)
        dash = ' stroke-dasharray="4 4"' if e["event"] == mc.CROWD_LABEL else ""
        out.append(f'<line x1="{x:.1f}" y1="{PAD_T - 6}" x2="{x:.1f}" y2="{base}" stroke="{color}" stroke-width="2"{dash} opacity=".9"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{PAD_T - 10}" r="6" fill="{color}"/>')
    out.append(f'<text x="{PAD_L}" y="16" fill="#8fa8bd" font-size="11">CROWD &amp; COMMENTARY LOUDNESS · markers = detected moments</text>')
    out.append("</svg>")
    b64 = base64.b64encode("".join(out).encode()).decode()
    return f'<img style="width:100%;border-radius:14px" src="data:image/svg+xml;base64,{b64}"/>'


def event_card(e):
    emoji, color = STYLE.get(e["event"], ("•", "#fff"))
    badge = {"commentary+crowd": '<span class="badge b-ok">✓ CROWD CONFIRMED</span>',
             "commentary": '<span class="badge b-text">COMMENTARY</span>',
             "crowd": '<span class="badge b-crowd">CROWD ONLY · REVIEW</span>'}[e["source"]]
    pct = int(e["confidence"] * 100)
    quote = html.escape(e["commentary"]) if e["commentary"] else "—"
    return (f'<div class="event" style="border-left-color:{color}">'
            f'<div style="display:flex;justify-content:space-between;gap:10px;align-items:center">'
            f'<span><span class="event-type" style="color:{color}">{emoji} {html.escape(e["event"])}</span>{badge}</span>'
            f'<span class="event-time">{mc.stamp(e["time"])}</span></div>'
            f'<div style="margin-top:7px;color:#d7e3ef">{quote}</div>'
            f'<div class="confbar"><div style="width:{pct}%;background:{color}"></div></div>'
            f'<div class="small-muted" style="margin-top:4px">confidence {pct}%</div></div>')


# ----------------------------------------------------------------------------
# sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏏 MATCHLENS")
    st.markdown("<span class='pill'>PROTOTYPE 02</span>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**⚙️ DETECTION SETTINGS**")
    has_whisper = mc.whisper_available()
    options = (["Whisper · offline, most accurate"] if has_whisper else []) + ["Google · online, quick"]
    engine_label = st.radio("Speech engine", options, help="Whisper understands noisy cricket commentary far better.")
    engine = "whisper" if engine_label.startswith("Whisper") else "google"
    if not has_whisper:
        st.caption("Tip: run `pip install faster-whisper` for much better six detection.")
    whisper_model = "base.en"
    language = "en-IN"
    if engine == "whisper":
        whisper_model = st.selectbox("Whisper model", ["base.en", "small.en", "tiny.en"],
                                     help="small.en is more accurate but slower; tiny.en is fastest.")
    else:
        language = st.selectbox("Commentary accent", ["en-IN", "en-GB", "en-US", "en-AU", "en-ZA"])
    st.markdown("**Live filters** (no re-analysis needed)")
    min_conf = st.slider("Minimum confidence", 0.40, 0.95, 0.55, 0.05,
                         help="Lower = catches more, including uncertain moments.")
    use_crowd = st.toggle("Use crowd-roar detection", value=True,
                          help="Finds sixes/wickets from the crowd's reaction even when speech recognition fails.")
    sens = st.slider("Crowd sensitivity", 1.2, 4.0, 2.0, 0.1,
                     help="Lower = more sensitive (more crowd moments).", disabled=not use_crowd)
    crowd_only = st.toggle("Show crowd-only moments", value=True, disabled=not use_crowd)
    st.markdown("---")
    st.markdown("**PIPELINE**")
    for n, label in enumerate(["Video upload", "Audio extraction", "Commentary transcription",
                               "Crowd-roar analysis", "Event fusion", "Summary report"], 1):
        st.markdown(f"<div class='step'><div class='step-num'>{n}</div><div class='step-text'>{label}</div></div>",
                    unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div class='small-muted'>Audio-based analysis: commentary + crowd. Does not inspect video frames.</div>",
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# hero + upload
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">AI-ASSISTED SPORTS ANALYTICS · CRICKET</div>
  <div class="hero-title">Every match has a story.<br>Find the moments that matter.</div>
  <div class="hero-sub">MatchLens listens to the commentator <b>and</b> the crowd to detect sixes, fours, wickets and milestones, then builds a timestamped match report you can jump straight into.</div>
  <div style="margin-top:17px"><span class="pill">COMMENTARY AI</span><span class="pill">CROWD-ROAR DETECTION</span><span class="pill">KEY MOMENTS</span></div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown("<div class='section-label'>01 / Upload match footage</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose a cricket video", type=["mp4", "mov", "mkv", "avi", "webm", "m4v"],
                                label_visibility="collapsed")
    if uploaded:
        st.video(uploaded)
        st.markdown(f"<div class='small-muted'>Selected file · {html.escape(uploaded.name)} · {uploaded.size / 1024 / 1024:.1f} MB</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<div class='panel'><div style='font-size:34px'>🎥</div><h3 style='margin:8px 0'>Drop your match clip here</h3>"
                    "<div class='small-muted'>MP4, MOV, MKV, AVI or WEBM · Works best with live commentary audio</div></div>",
                    unsafe_allow_html=True)
with right:
    st.markdown("<div class='section-label'>02 / What happens next?</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <div class="step"><div class="step-num">1</div><div class="step-text"><b>Extract & clean audio</b><br><span class="small-muted">Isolate and boost the commentary</span></div></div>
      <div class="step"><div class="step-num">2</div><div class="step-text"><b>Transcribe</b><br><span class="small-muted">Cricket-aware speech recognition</span></div></div>
      <div class="step"><div class="step-num">3</div><div class="step-text"><b>Listen to the crowd</b><br><span class="small-muted">Detect roars that signal big moments</span></div></div>
      <div class="step"><div class="step-num">4</div><div class="step-text"><b>Fuse & report</b><br><span class="small-muted">Confidence-scored, timestamped highlights</span></div></div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
st.markdown("<div class='section-label' style='margin-top:25px'>03 / Match intelligence</div>", unsafe_allow_html=True)

if uploaded:
    file_key = f"{uploaded.name}:{uploaded.size}"
    if st.button("⚡ ANALYSE MATCH & GENERATE SUMMARY"):
        try:
            res = run_pipeline(uploaded, engine, language, whisper_model)
        except Exception as exc:  # friendly error, never a stack trace
            res = None
            st.error(f"Analysis stopped: {exc}")
        if res:
            res["key"] = file_key
            st.session_state["result"] = res

    res = st.session_state.get("result")
    if res and res.get("key") == file_key:
        duration, segments = res["duration"], res["segments"]

        # Everything below is recomputed instantly when sidebar filters change.
        text_events = mc.find_events(segments, min_conf=min_conf,
                                     dedupe_window=3.0 if res["engine"] == "whisper" else 7.0)
        peaks = mc.detect_crowd_peaks(res["db"], res["win"], sensitivity=sens) if use_crowd else []
        events = mc.fuse(text_events, peaks, segments, include_crowd_only=use_crowd and crowd_only)
        if use_crowd:
            events = [e for e in events if e["source"] != "crowd" or e["confidence"] >= min_conf - 0.15]
        summary = mc.build_summary(events, duration)
        counts = Counter(e["event"] for e in events)

        st.markdown("### 📊 Analysis overview")
        cols = st.columns(5)
        cols[0].metric("Key moments", len(events))
        cols[1].metric("Sixes", counts.get("Six", 0))
        cols[2].metric("Fours", counts.get("Four", 0))
        cols[3].metric("Wickets", counts.get("Wicket", 0))
        cols[4].metric("Milestones", counts.get("Fifty", 0) + counts.get("Century", 0))

        st.markdown("### ✨ Generated match summary")
        st.markdown(f"<div class='panel' style='border-left:3px solid #4de1d2'><div class='eyebrow'>AUTOMATED REPORT</div>"
                    f"<div style='font-size:17px;line-height:1.7;color:#edf7ff;margin-top:9px'>{html.escape(summary)}</div></div>",
                    unsafe_allow_html=True)

        st.markdown("### 📈 Match timeline")
        st.markdown(timeline_svg(res["db"], res["win"], events, duration), unsafe_allow_html=True)
        legend = "".join(f"<span class='pill' style='color:{c};border-color:{c}55;background:{c}18'>{em} {name}</span>"
                         for name, (em, c) in STYLE.items())
        st.markdown(f"<div style='margin-top:8px'>{legend}</div>", unsafe_allow_html=True)

        st.markdown("### 🏆 Key moments")
        if events:
            kinds = [k for k in STYLE if counts.get(k)]
            shown = st.multiselect("Filter by type", kinds, default=kinds)
            visible = [e for e in events if e["event"] in shown]

            st.markdown("**▶ Moment player**")
            labels = [f"{mc.stamp(e['time'])} · {e['event']} ({int(e['confidence'] * 100)}%)" for e in visible]
            if visible:
                pick = st.selectbox("Jump to a moment", range(len(visible)), format_func=lambda i: labels[i])
                st.video(uploaded, start_time=max(int(visible[pick]["time"]) - 3, 0))
                st.caption("Playback starts 3 seconds before the detected moment.")
            for e in visible:
                st.markdown(event_card(e), unsafe_allow_html=True)
        else:
            st.warning("No key moments found. Lower the minimum confidence or raise crowd sensitivity in the sidebar, "
                       "or try a clip with clearer commentary.")
            visible = []

        with st.expander("View recognised commentary"):
            if segments:
                for s in segments:
                    st.write(f"**[{mc.stamp(s['start'])}]** {s['text']}")
            else:
                st.write("No speech was recognised in this clip.")

        report = ["MATCHLENS — SPORTS MATCH SUMMARY", "", "SUMMARY", summary, "", "KEY MOMENTS"]
        report += [f"[{mc.stamp(e['time'])}] {e['event']} ({int(e['confidence'] * 100)}%, {e['source']}): {e['commentary']}"
                   for e in events]
        report += ["", "RECOGNISED COMMENTARY"] + [f"[{mc.stamp(s['start'])}] {s['text']}" for s in segments]
        csv = pd.DataFrame([{"time": mc.stamp(e["time"]), "seconds": round(e["time"], 1), "event": e["event"],
                             "confidence": e["confidence"], "source": e["source"], "commentary": e["commentary"]}
                            for e in events]).to_csv(index=False)
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Download match report (.txt)", "\n".join(report), file_name="matchlens_report.txt")
        d2.download_button("⬇ Download moments (.csv)", csv, file_name="matchlens_moments.csv")
        st.caption("Results come from speech recognition, keyword rules and crowd-noise analysis. "
                   "They can contain errors; 'crowd only' moments are unverified. Video frames are not analysed.")
else:
    st.markdown("<div class='panel'><div style='font-size:24px'>📈</div><b>Waiting for match footage</b>"
                "<div class='small-muted'>Upload a video above to unlock the analysis dashboard.</div></div>",
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# detector playground
# ----------------------------------------------------------------------------
with st.expander("🧪 Test the detector on commentary text (no video needed)"):
    sample = ("And that's gone for six!\nHe's launched it into the stands\nCracked away to the boundary\n"
              "Bowled him! What a delivery\nIndia need six runs to win\nThat's a wicketkeeper's catch")
    txt = st.text_area("One commentary line per row", sample, height=150)
    rows = []
    for line in txt.splitlines():
        if line.strip():
            found = mc.analyse_sentence(line)
            rows.append({"commentary": line, "detected": ", ".join(f"{k} ({int(v * 100)}%)" for k, v in found.items()) or "—"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)

st.markdown("---")
st.markdown("<div style='display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap'>"
            "<span class='small-muted'>MATCHLENS · Academic prototype</span>"
            "<span class='small-muted'>Commentary + crowd-audio analysis · Not full video understanding</span></div>",
            unsafe_allow_html=True)
