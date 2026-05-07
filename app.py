import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import librosa
import soundfile as sf
import io
import uuid
import os
from datetime import datetime

matplotlib.use("Agg")

from audio_utils import (
    preprocess_audio, save_audio, generate_demo_audio,
    check_minimum_duration, SAMPLE_RATE,
)
from features import (
    extract_sustained_vowel_features, extract_ddk_full_features,
    get_feature_groups,
)
from storage import (
    save_features, log_session, load_master_log,
    load_features_file, export_session_csv,
)

st.set_page_config(
    page_title="Arc Voice Vitals",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#E5E5EA", "axes.labelcolor": "#6E6E73",
    "text.color": "#1D1D1F", "xtick.color": "#6E6E73", "ytick.color": "#6E6E73",
    "grid.color": "#F2F2F7", "grid.alpha": 1.0, "font.family": "sans-serif",
    "axes.spines.top": False, "axes.spines.right": False,
})

# ── Session state init ────────────────────────────────────────────────────────
for k, v in {
    "patient_name": "",
    "clinician_name": "",
    "session_id": "",
    "session_active": False,
    "test_step": 0,
    "preview_sid": f"ARC-{datetime.now().strftime('%Y%m%d_%H%M%S')}-{str(uuid.uuid4())[:8].upper()}",
    "recorded_wav_bytes": None,
    "recording_test_key": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: -apple-system, 'SF Pro Display', 'Inter', system-ui, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}
.stApp { background: #F5F5F7 !important; }
.block-container { padding: 2rem 2.5rem 4rem 2.5rem !important; max-width: 1100px !important; }
#MainMenu, footer, header { visibility: hidden !important; }
[data-testid="stDecoration"] { display: none !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E5E5EA !important;
}
[data-testid="stSidebar"] * { color: #1D1D1F !important; }
[data-testid="stSidebar"] .stRadio > div { gap: 0 !important; }
[data-testid="stSidebar"] .stRadio label {
    font-size: 0.9rem !important; font-weight: 500 !important;
    padding: 0.65rem 0.9rem !important; border-radius: 10px !important;
    margin: 2px 0 !important; color: #1D1D1F !important;
    transition: background 0.15s !important;
}
[data-testid="stSidebar"] .stRadio label:hover { background: #F5F5F7 !important; }


/* Always show sidebar collapse/expand toggle */
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    background: #FFFFFF !important;
    border: 1px solid #E5E5EA !important;
    border-radius: 0 8px 8px 0 !important;
    box-shadow: 2px 0 8px rgba(0,0,0,0.06) !important;
    color: #1D1D1F !important;
}
[data-testid="collapsedControl"]:hover {
    background: #F5F5F7 !important;
}
            
                        
/* ── Buttons ── */
.stButton > button {
    background: #007AFF !important; color: #FFFFFF !important;
    border: none !important; border-radius: 12px !important;
    font-weight: 600 !important; font-size: 0.92rem !important;
    padding: 0.7rem 1.6rem !important; letter-spacing: -0.01em !important;
    transition: opacity 0.15s, transform 0.1s !important;
    box-shadow: 0 1px 3px rgba(0,122,255,0.25) !important;
}
.stButton > button:hover { opacity: 0.88 !important; }
.stButton > button:active { transform: scale(0.98) !important; }
.stButton > button[disabled] {
    background: #E5E5EA !important; color: #AEAEB2 !important;
    box-shadow: none !important; cursor: not-allowed !important;
}
.ghost-btn button {
    background: #FFFFFF !important; color: #007AFF !important;
    border: 1.5px solid #007AFF !important; box-shadow: none !important;
}
.ghost-btn button:hover { background: #F0F6FF !important; opacity: 1 !important; }
.danger-btn button {
    background: #FF3B30 !important;
    box-shadow: 0 1px 3px rgba(255,59,48,0.25) !important;
}
.secondary-btn button {
    background: #F5F5F7 !important; color: #1D1D1F !important;
    box-shadow: none !important; border: 1px solid #E5E5EA !important;
}
.secondary-btn button:hover { background: #EBEBED !important; opacity: 1 !important; }

/* ── Inputs ── */
.stTextInput input {
    background: #FFFFFF !important; border: 1.5px solid #E5E5EA !important;
    border-radius: 12px !important; color: #1D1D1F !important;
    font-size: 0.95rem !important; padding: 0.65rem 1rem !important;
    transition: border-color 0.15s !important;
}
.stTextInput input:focus { border-color: #007AFF !important; box-shadow: 0 0 0 3px rgba(0,122,255,0.12) !important; }
.stTextInput label { color: #6E6E73 !important; font-size: 0.78rem !important; font-weight: 600 !important; letter-spacing: 0.04em !important; text-transform: uppercase !important; }

.stSelectbox > div > div { background: #FFFFFF !important; border: 1.5px solid #E5E5EA !important; border-radius: 12px !important; }
.stSelectbox label { color: #6E6E73 !important; font-size: 0.78rem !important; font-weight: 600 !important; letter-spacing: 0.04em !important; text-transform: uppercase !important; }

/* ── Audio input widget ── */
[data-testid="stAudioInput"] {
    background: #F5F5F7 !important;
    border: 2px dashed #C7C7CC !important;
    border-radius: 16px !important;
    padding: 0.5rem !important;
    transition: border-color 0.2s !important;
}
[data-testid="stAudioInput"]:focus-within { border-color: #007AFF !important; }
[data-testid="stAudioInput"] label { display: none !important; }

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: #FFFFFF !important; border: 1px solid #E5E5EA !important;
    border-radius: 16px !important; padding: 1rem 1.2rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important;
}
[data-testid="stMetric"] label { color: #6E6E73 !important; font-size: 0.7rem !important; font-weight: 600 !important; letter-spacing: 0.05em !important; text-transform: uppercase !important; }
[data-testid="stMetricValue"] { color: #1D1D1F !important; font-size: 1.35rem !important; font-weight: 600 !important; }

/* ── Expanders ── */
.streamlit-expanderHeader { background: #FFFFFF !important; border: 1px solid #E5E5EA !important; border-radius: 12px !important; color: #1D1D1F !important; font-weight: 600 !important; }
div[data-testid="stExpander"] { background: #FFFFFF !important; border: 1px solid #E5E5EA !important; border-radius: 16px !important; box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important; overflow: hidden !important; }

/* ── Alerts ── */
.stSuccess { background: #F0FFF4 !important; border: 1px solid #34C759 !important; border-radius: 12px !important; }
.stWarning { background: #FFFBF0 !important; border: 1px solid #FF9500 !important; border-radius: 12px !important; }
.stError   { background: #FFF5F5 !important; border: 1px solid #FF3B30 !important; border-radius: 12px !important; }
.stInfo    { background: #F0F6FF !important; border: 1px solid #007AFF !important; border-radius: 12px !important; }

/* ── Progress bar ── */
.stProgress > div > div { background: #007AFF !important; border-radius: 99px !important; }
.stProgress > div { background: #E5E5EA !important; border-radius: 99px !important; }

hr { border: none !important; border-top: 1px solid #E5E5EA !important; margin: 2rem 0 !important; }

/* ── Arc design tokens ── */
.arc-sidebar-brand { padding: 1.5rem 0 1.2rem 0; border-bottom: 1px solid #E5E5EA; margin-bottom: 1rem; }
.arc-sidebar-brand-name { font-size: 1rem; font-weight: 700; color: #1D1D1F; letter-spacing: -0.02em; }
.arc-sidebar-brand-sub  { font-size: 0.68rem; font-weight: 600; color: #AEAEB2; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 2px; }
.arc-sidebar-brand-org  { font-size: 0.7rem; color: #C7C7CC; margin-top: 2px; }

.arc-session-pill { background: #F0FFF4; border: 1px solid #34C759; border-radius: 12px; padding: 0.75rem 1rem; margin-top: 1rem; }
.arc-session-pill-dot  { font-size: 0.65rem; font-weight: 700; color: #34C759; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.3rem; }
.arc-session-pill-name { font-size: 0.88rem; font-weight: 600; color: #1D1D1F; }
.arc-session-pill-sub  { font-size: 0.75rem; color: #6E6E73; margin-top: 1px; }

.arc-sidebar-disclaimer { position: fixed; bottom: 1rem; left: 0; width: 260px; font-size: 0.65rem; color: #AEAEB2; text-align: center; padding: 0 1rem; line-height: 1.5; }

.arc-page-header { display: flex; align-items: center; justify-content: space-between; padding-bottom: 1.5rem; border-bottom: 1px solid #E5E5EA; margin-bottom: 2rem; }
.arc-page-title    { font-size: 1.6rem; font-weight: 700; color: #1D1D1F; letter-spacing: -0.03em; }
.arc-page-subtitle { font-size: 0.82rem; color: #6E6E73; font-weight: 500; margin-top: 2px; }

.arc-card { background: #FFFFFF; border: 1px solid #E5E5EA; border-radius: 20px; padding: 2rem; margin-bottom: 1.5rem; box-shadow: 0 2px 8px rgba(0,0,0,0.04); }
.arc-card-title { font-size: 1.15rem; font-weight: 700; color: #1D1D1F; letter-spacing: -0.02em; margin-bottom: 0.3rem; }
.arc-card-sub   { font-size: 0.83rem; color: #6E6E73; margin-bottom: 1.5rem; line-height: 1.6; }

.arc-sid-inline { display: inline-flex; align-items: center; gap: 0.6rem; background: #F5F5F7; border: 1px solid #E5E5EA; border-radius: 8px; padding: 0.45rem 0.8rem; margin: 0.8rem 0 1.4rem 0; }
.arc-sid-label  { font-size: 0.63rem; font-weight: 700; color: #AEAEB2; text-transform: uppercase; letter-spacing: 0.1em; }
.arc-sid-value  { font-size: 0.82rem; font-weight: 600; color: #007AFF; font-family: 'SF Mono', 'Menlo', monospace; }

.arc-info-strip { display: flex; gap: 0; background: #FFFFFF; border: 1px solid #E5E5EA; border-radius: 16px; margin-bottom: 2rem; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,0.04); }
.arc-info-chip  { padding: 0.9rem 1.4rem; border-right: 1px solid #E5E5EA; flex: 1; }
.arc-info-chip:last-child { border-right: none; }
.arc-info-chip-label  { font-size: 0.62rem; font-weight: 700; color: #AEAEB2; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.25rem; }
.arc-info-chip-value  { font-size: 0.88rem; font-weight: 600; color: #1D1D1F; }
.arc-info-chip-accent { font-size: 0.8rem; font-weight: 600; color: #007AFF; font-family: monospace; }
.arc-live-badge { padding: 0.9rem 1.4rem; display: flex; align-items: center; }
.arc-live-dot   { width: 7px; height: 7px; border-radius: 50%; background: #34C759; display: inline-block; margin-right: 6px; box-shadow: 0 0 0 2px rgba(52,199,89,0.25); animation: pulse 2s infinite; }
@keyframes pulse { 0%,100%{box-shadow:0 0 0 2px rgba(52,199,89,0.25)} 50%{box-shadow:0 0 0 4px rgba(52,199,89,0.1)} }
.arc-live-text  { font-size: 0.7rem; font-weight: 700; color: #34C759; letter-spacing: 0.06em; }

.arc-progress-track { width: 100%; height: 3px; background: #E5E5EA; border-radius: 99px; margin-bottom: 0.5rem; }
.arc-progress-fill  { height: 3px; background: #007AFF; border-radius: 99px; transition: width 0.4s ease; }
.arc-progress-label { font-size: 0.75rem; color: #6E6E73; margin-bottom: 2.5rem; }

.arc-test-tag { font-size: 0.67rem; font-weight: 700; letter-spacing: 0.2em; color: #007AFF; text-transform: uppercase; text-align: center; margin-bottom: 0.6rem; }
.arc-prompt-display {
    font-size: 6.5rem; font-weight: 300; color: #1D1D1F; letter-spacing: 0.04em;
    text-align: center; margin: 0.3rem 0 1.2rem 0; line-height: 1;
    font-family: -apple-system, 'SF Pro Display', Georgia, serif;
}
.arc-prompt-instruction { font-size: 0.85rem; color: #6E6E73; line-height: 1.8; text-align: center; max-width: 520px; margin: 0 auto 2rem auto; }

.arc-recorder-card {
    background: #FFFFFF; border: 1px solid #E5E5EA; border-radius: 20px;
    padding: 1.8rem 2rem 1.5rem 2rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    max-width: 480px; margin: 0 auto;
}
.arc-recorder-header { font-size: 0.65rem; font-weight: 700; color: #AEAEB2; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 0.4rem; text-align: center; }
.arc-recorder-hint   { font-size: 0.75rem; color: #6E6E73; text-align: center; margin-top: 0.8rem; line-height: 1.5; }

.arc-ready-pill { display: inline-flex; align-items: center; gap: 0.4rem; background: #F0FFF4; border: 1px solid #34C759; border-radius: 8px; padding: 0.3rem 0.8rem; font-size: 0.72rem; font-weight: 600; color: #1D1D1F; margin-top: 0.8rem; }
.arc-ready-dot  { width: 6px; height: 6px; border-radius: 50%; background: #34C759; }

.arc-action-row { display: flex; gap: 0.75rem; justify-content: center; flex-wrap: wrap; margin-top: 1.5rem; }

.arc-section-hdr { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.14em; color: #AEAEB2; text-transform: uppercase; padding-bottom: 0.6rem; border-bottom: 1px solid #E5E5EA; margin: 2.5rem 0 1.2rem 0; }

.arc-stat-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
.arc-stat-card { flex: 1; background: #FFFFFF; border: 1px solid #E5E5EA; border-radius: 16px; padding: 1rem 1.2rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
.arc-stat-label { font-size: 0.63rem; font-weight: 700; color: #AEAEB2; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.3rem; }
.arc-stat-value { font-size: 1.5rem; font-weight: 700; color: #1D1D1F; letter-spacing: -0.02em; }

.arc-label { font-size: 0.67rem; font-weight: 700; color: #AEAEB2; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.6rem; }

.arc-disclaimer { margin-top: 2rem; padding: 0.8rem 1.1rem; background: #FFFBF0; border: 1px solid #FFE5B4; border-radius: 12px; font-size: 0.75rem; color: #6E6E73; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="arc-sidebar-brand">
        <div class="arc-sidebar-brand-name">Arc AI Labs</div>
        <div class="arc-sidebar-brand-sub">Voice Vitals</div>
        <div class="arc-sidebar-brand-org">Arc AI Labs Private Limited</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("", ["🩺  Session & Test", "📋  Patient History"], label_visibility="collapsed")

    if st.session_state.session_active:
        st.markdown(f"""
        <div class="arc-session-pill">
            <div class="arc-session-pill-dot">● Active Session</div>
            <div class="arc-session-pill-name">{st.session_state.patient_name}</div>
            <div class="arc-session-pill-sub">{st.session_state.clinician_name}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="arc-sidebar-disclaimer">
        ⚠ Research use only.<br>Not for clinical diagnosis.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER — decode audio from st.audio_input bytes
# ══════════════════════════════════════════════════════════════════════════════
def wav_bytes_to_numpy(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Read WAV bytes → (float32 mono ndarray, sample_rate)."""
    audio_data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=1)
    return audio_data, sr


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE — shared by both tests
# ══════════════════════════════════════════════════════════════════════════════
def run_pipeline(audio_data: np.ndarray, audio_sr: int, test_key: str, step: int):
    audio_p, sr_out, quality = preprocess_audio(audio_data, audio_sr)

    if not check_minimum_duration(audio_p, sr_out, 1.0):
        st.error("Recording too short — minimum 1 second required. Please record again.")
        return

    if quality["rms"] < 0.001:
        st.warning("Audio level very low — check your microphone gain.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Duration", f"{quality['duration_sec']:.2f}s")
    c2.metric("Sample Rate", f"{quality['sample_rate']:,} Hz")
    c3.metric("RMS Level", f"{quality['rms']:.4f}")
    c4.metric("Level", f"{quality['snr_estimate_db']:.1f} dBFS")

    st.markdown("<div class='arc-section-hdr'>Waveform & Spectrogram</div>", unsafe_allow_html=True)

    pw, ps = st.columns(2)
    with pw:
        fig, ax = plt.subplots(figsize=(6, 2.4))
        t = np.linspace(0, len(audio_p) / sr_out, len(audio_p))
        ax.plot(t, audio_p, color="#007AFF", linewidth=0.7, alpha=0.85)
        ax.fill_between(t, audio_p, alpha=0.1, color="#007AFF")
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Amplitude", fontsize=8)
        ax.set_title("Waveform", fontsize=9, fontweight="600", color="#1D1D1F")
        ax.set_xlim(0, t[-1])
        ax.grid(True, alpha=0.5, linewidth=0.5)
        fig.patch.set_facecolor("#FFFFFF")
        plt.tight_layout(pad=1.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with ps:
        fig2, ax2 = plt.subplots(figsize=(6, 2.4))
        D = librosa.amplitude_to_db(
            np.abs(librosa.stft(audio_p, n_fft=1024, hop_length=256)), ref=np.max
        )
        img = ax2.imshow(
            D, aspect="auto", origin="lower",
            extent=[0, len(audio_p) / sr_out, 0, sr_out / 2000],
            cmap="Blues", vmin=-80, vmax=0,
        )
        ax2.set_xlabel("Time (s)", fontsize=8)
        ax2.set_ylabel("Freq (kHz)", fontsize=8)
        ax2.set_title("Spectrogram", fontsize=9, fontweight="600", color="#1D1D1F")
        plt.colorbar(img, ax=ax2, label="dB", pad=0.02)
        fig2.patch.set_facecolor("#FFFFFF")
        plt.tight_layout(pad=1.2)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    st.markdown("<div class='arc-section-hdr'>Acoustic Features</div>", unsafe_allow_html=True)
    prog = st.progress(0, text="Analysing audio…")
    features = None

    try:
        prog.progress(20, text="Running feature pipeline…")
        if test_key == "sustained_vowel":
            features = extract_sustained_vowel_features(audio_p, sr_out)
        else:
            features = extract_ddk_full_features(audio_p, sr_out)

        prog.progress(75, text="Saving results…")
        afp = save_audio(audio_p, sr_out, st.session_state.session_id, test_key)
        ffp = save_features(features, st.session_state.session_id, test_key)
        log_session(
            st.session_state.session_id, st.session_state.patient_name,
            st.session_state.clinician_name, test_key, afp, ffp, quality["duration_sec"],
        )
        prog.progress(100)
        prog.empty()

    except Exception as e:
        prog.empty()
        st.error(f"Feature extraction error: {e}")
        st.exception(e)

    if features:
        groups = get_feature_groups(test_key)
        for gname, keys in groups.items():
            avail = [k for k in keys if k in features]
            if not avail:
                continue
            expanded = gname in [
                "Fundamental Frequency (F0)", "DDK Metrics",
                "Voice Quality", "Perturbation",
            ]
            with st.expander(f"**{gname}** — {len(avail)} features", expanded=expanded):
                rows = []
                for k in avail:
                    v = features.get(k, float("nan"))
                    if isinstance(v, float) and v != v:
                        dv = "N/A"
                    elif isinstance(v, float):
                        dv = f"{v:.4f}" if abs(v) < 10000 else f"{v:,.1f}"
                    else:
                        dv = str(v)
                    rows.append({"Feature": k, "Value": dv})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("<div class='arc-section-hdr'>Export</div>", unsafe_allow_html=True)
        e1, e2 = st.columns(2)
        with e1:
            csv = export_session_csv(
                st.session_state.session_id, st.session_state.patient_name,
                st.session_state.clinician_name, test_key, features,
            )
            st.download_button(
                "⬇ Download Feature CSV", data=csv,
                file_name=f"{st.session_state.session_id}_{test_key}.csv",
                mime="text/csv", use_container_width=True,
            )
        with e2:
            buf = io.BytesIO()
            sf.write(buf, audio_p, sr_out, format="WAV")
            buf.seek(0)
            st.download_button(
                "⬇ Download Audio WAV", data=buf,
                file_name=f"{st.session_state.session_id}_{test_key}.wav",
                mime="audio/wav", use_container_width=True,
            )

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        _, nx, _ = st.columns([2, 2, 2])
        with nx:
            nlabel = "Continue to DDK Test →" if step == 0 else "✓ Complete Session"
            if st.button(nlabel, use_container_width=True, key=f"next_{step}"):
                st.session_state.recorded_wav_bytes = None
                st.session_state.recording_test_key = None
                if step == 0:
                    st.session_state.test_step = 1
                    st.rerun()
                else:
                    st.session_state.test_step = 0
                    st.session_state.session_active = False
                    st.balloons()
                    st.rerun()

    st.markdown("""
    <div class="arc-disclaimer">
        <strong style="color:#1D1D1F;">Research use only.</strong>
        This tool measures acoustic features only. It does not provide medical advice,
        diagnosis, or clinical interpretation.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — SESSION & TEST
# ══════════════════════════════════════════════════════════════════════════════
if "Session" in page:

    # ── Registration ─────────────────────────────────────────────────────────
    if not st.session_state.session_active:

        st.markdown("""
        <div class="arc-page-header">
            <div>
                <div class="arc-page-title">New Session</div>
                <div class="arc-page-subtitle">Arc Speech · Voice Vitals</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        _, center, _ = st.columns([1, 2, 1])
        with center:
            # ── Form card ──
            st.markdown('<div class="arc-card">', unsafe_allow_html=True)
            st.markdown('<div class="arc-card-title">Patient Details</div>', unsafe_allow_html=True)
            st.markdown('<div class="arc-card-sub">Enter the information below to begin the voice assessment.</div>', unsafe_allow_html=True)

            pname = st.text_input("Patient Name", placeholder="Full name")
            cname = st.text_input("Clinician Name", placeholder="Full name")

            st.markdown(f"""
            <div class="arc-sid-inline">
                <span class="arc-sid-label">Session ID</span>
                <span class="arc-sid-value">{st.session_state.preview_sid}</span>
            </div>
            """, unsafe_allow_html=True)

            b1, b2 = st.columns([1, 2])
            with b1:
                st.markdown('<div class="secondary-btn">', unsafe_allow_html=True)
                if st.button("↻ New ID", use_container_width=True):
                    st.session_state.preview_sid = (
                        f"ARC-{datetime.now().strftime('%Y%m%d_%H%M%S')}-"
                        f"{str(uuid.uuid4())[:8].upper()}"
                    )
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
            with b2:
                if st.button("Start Session →", use_container_width=True):
                    if not pname.strip():
                        st.error("Patient name is required.")
                    elif not cname.strip():
                        st.error("Clinician name is required.")
                    else:
                        st.session_state.patient_name = pname.strip()
                        st.session_state.clinician_name = cname.strip()
                        st.session_state.session_id = st.session_state.preview_sid
                        st.session_state.session_active = True
                        st.session_state.test_step = 0
                        st.session_state.recorded_wav_bytes = None
                        st.session_state.recording_test_key = None
                        st.session_state.preview_sid = (
                            f"ARC-{datetime.now().strftime('%Y%m%d_%H%M%S')}-"
                            f"{str(uuid.uuid4())[:8].upper()}"
                        )
                        st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

            # ── Workflow steps ──
            st.markdown("""
            <div style="margin-top:1.5rem;">
                <div class="arc-label">How it works</div>
                <div style="background:#FFFFFF;border:1px solid #E5E5EA;border-radius:16px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,0.04);">
                    <div style="display:flex;align-items:flex-start;gap:0.75rem;padding:1rem 1.2rem;border-bottom:1px solid #F2F2F7;">
                        <div style="width:24px;height:24px;border-radius:50%;background:#007AFF;color:#fff;font-size:0.68rem;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">1</div>
                        <div><div style="font-size:0.88rem;font-weight:600;color:#1D1D1F;">Enter patient details</div><div style="font-size:0.78rem;color:#6E6E73;margin-top:2px;">Session ID is auto-generated</div></div>
                    </div>
                    <div style="display:flex;align-items:flex-start;gap:0.75rem;padding:1rem 1.2rem;border-bottom:1px solid #F2F2F7;">
                        <div style="width:24px;height:24px;border-radius:50%;background:#E5E5EA;color:#AEAEB2;font-size:0.68rem;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">2</div>
                        <div><div style="font-size:0.88rem;font-weight:600;color:#6E6E73;">Sustained Vowel</div><div style="font-size:0.78rem;color:#AEAEB2;margin-top:2px;">Record "aaah" for 3–5 seconds</div></div>
                    </div>
                    <div style="display:flex;align-items:flex-start;gap:0.75rem;padding:1rem 1.2rem;">
                        <div style="width:24px;height:24px;border-radius:50%;background:#E5E5EA;color:#AEAEB2;font-size:0.68rem;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px;">3</div>
                        <div><div style="font-size:0.88rem;font-weight:600;color:#6E6E73;">DDK Repetition</div><div style="font-size:0.78rem;color:#AEAEB2;margin-top:2px;">Repeat "pa-ta-ka" rapidly for 5–7 seconds</div></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Test UI ───────────────────────────────────────────────────────────────
    else:
        TEST_CONFIG = {
            0: {
                "key": "sustained_vowel",
                "label": "Sustained Vowel",
                "prompt": "aaah",
                "instruction": (
                    "Ask the patient to take a normal breath and sustain the vowel "
                    "at a comfortable pitch and loudness for 3–5 seconds as steadily as possible."
                ),
            },
            1: {
                "key": "ddk",
                "label": "DDK Repetition",
                "prompt": "pa·ta·ka",
                "instruction": (
                    "Ask the patient to repeat pa-ta-ka as quickly and clearly as possible "
                    "for 5–7 seconds. Avoid coaching the rate."
                ),
            },
        }

        step = st.session_state.test_step
        cfg = TEST_CONFIG[min(step, 1)]
        test_key = cfg["key"]
        pct = int((step / 2) * 100)

        # Page header
        st.markdown("""
        <div class="arc-page-header">
            <div>
                <div class="arc-page-title">Arc Speech</div>
                <div class="arc-page-subtitle">Voice Vitals Test</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Patient info strip
        st.markdown(f"""
        <div class="arc-info-strip">
            <div class="arc-info-chip">
                <div class="arc-info-chip-label">Patient</div>
                <div class="arc-info-chip-value">{st.session_state.patient_name}</div>
            </div>
            <div class="arc-info-chip">
                <div class="arc-info-chip-label">Clinician</div>
                <div class="arc-info-chip-value">{st.session_state.clinician_name}</div>
            </div>
            <div class="arc-info-chip" style="flex:2;">
                <div class="arc-info-chip-label">Session ID</div>
                <div class="arc-info-chip-accent">{st.session_state.session_id}</div>
            </div>
            <div class="arc-live-badge">
                <span class="arc-live-dot"></span>
                <span class="arc-live-text">LIVE</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Progress
        st.markdown(f"""
        <div class="arc-progress-track">
            <div class="arc-progress-fill" style="width:{pct}%"></div>
        </div>
        <div class="arc-progress-label">Test {step + 1} of 2 — {cfg['label']}</div>
        """, unsafe_allow_html=True)

        # Giant prompt
        st.markdown(f"""
        <div class="arc-test-tag">{cfg['label'].upper()}</div>
        <div class="arc-prompt-display">{cfg['prompt']}</div>
        <div class="arc-prompt-instruction">{cfg['instruction']}</div>
        """, unsafe_allow_html=True)

        # ── RECORDER ─────────────────────────────────────────────────────────
        # st.audio_input is the official, stable Streamlit microphone widget
        # (available since Streamlit 1.31 — already in requirements.txt >=1.32).
        # It renders a native browser record/stop/playback bar, returns an
        # UploadedFile (WAV bytes) when a recording is ready, else None.
        # No iframes, no postMessage, no external packages required.
        _, mid, _ = st.columns([1, 2, 1])
        with mid:
            st.markdown('<div class="arc-recorder-card">', unsafe_allow_html=True)
            st.markdown('<div class="arc-recorder-header">Microphone</div>', unsafe_allow_html=True)

            audio_file = st.audio_input(
                label="record",
                key=f"audio_input_{test_key}_{step}",
                label_visibility="collapsed",
            )

            # Capture recording into session state the moment it arrives
            if audio_file is not None:
                wav_bytes = audio_file.read()
                if len(wav_bytes) > 1000:                    # sanity check — not empty
                    st.session_state.recorded_wav_bytes = wav_bytes
                    st.session_state.recording_test_key = test_key
                    st.markdown("""
                    <div style="text-align:center;margin-top:0.5rem;">
                        <span class="arc-ready-pill">
                            <span class="arc-ready-dot"></span> Recording ready
                        </span>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("""
            <div class="arc-recorder-hint">
                Press the microphone icon to record.<br>
                Press stop when done, then click <strong>Process Recording</strong>.
            </div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

        # ── Action buttons ────────────────────────────────────────────────────
        has_recording = (
            st.session_state.recorded_wav_bytes is not None
            and st.session_state.recording_test_key == test_key
        )

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.markdown('<div class="secondary-btn">', unsafe_allow_html=True)
            use_demo = st.button("🔬 Demo Audio", use_container_width=True, key=f"demo_{step}")
            st.markdown('</div>', unsafe_allow_html=True)
        with a2:
            process_btn = st.button(
                "⚡ Process Recording", use_container_width=True,
                key=f"proc_{step}", disabled=not has_recording,
            )
        with a3:
            st.markdown('<div class="secondary-btn">', unsafe_allow_html=True)
            skip_btn = st.button(
                "Skip →" if step == 0 else "Finish",
                use_container_width=True, key=f"skip_{step}",
            )
            st.markdown('</div>', unsafe_allow_html=True)
        with a4:
            st.markdown('<div class="danger-btn">', unsafe_allow_html=True)
            end_btn = st.button("End Session", use_container_width=True, key=f"end_{step}")
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Button handlers ───────────────────────────────────────────────────
        if end_btn:
            for k in ("session_active", "patient_name", "clinician_name",
                      "session_id", "recorded_wav_bytes", "recording_test_key"):
                st.session_state[k] = False if k == "session_active" else ""
            st.session_state["test_step"] = 0
            st.session_state["recorded_wav_bytes"] = None
            st.session_state["recording_test_key"] = None
            st.rerun()

        if skip_btn:
            st.session_state.recorded_wav_bytes = None
            st.session_state.recording_test_key = None
            if step == 0:
                st.session_state.test_step = 1
                st.rerun()
            else:
                st.session_state.test_step = 0
                st.session_state.session_active = False
                st.balloons()
                st.rerun()

        # ── Load audio ────────────────────────────────────────────────────────
        audio_data = None
        audio_sr = SAMPLE_RATE

        if use_demo:
            with st.spinner("Generating synthetic demo signal…"):
                audio_data, audio_sr = generate_demo_audio(test_key, duration=4.0)
            st.session_state.recorded_wav_bytes = None
            st.session_state.recording_test_key = None
            st.info("Demo audio loaded — synthetic signal, not real patient data.")

        elif process_btn and has_recording:
            try:
                audio_data, audio_sr = wav_bytes_to_numpy(st.session_state.recorded_wav_bytes)
                st.success(f"Recording loaded — {len(audio_data) / audio_sr:.2f}s at {audio_sr:,} Hz")
            except Exception as e:
                st.error(f"Could not decode recording: {e}")

        # ── Run pipeline ──────────────────────────────────────────────────────
        if audio_data is not None:
            run_pipeline(audio_data, audio_sr, test_key, step)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PATIENT HISTORY
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("""
    <div class="arc-page-header">
        <div>
            <div class="arc-page-title">Patient History</div>
            <div class="arc-page-subtitle">Arc Speech · All Sessions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    df_log = load_master_log()

    if df_log.empty:
        _, center, _ = st.columns([1, 2, 1])
        with center:
            st.markdown("""
            <div style="text-align:center;padding:4rem 2rem;background:#FFFFFF;border:1px solid #E5E5EA;
                        border-radius:20px;margin:2rem 0;box-shadow:0 2px 8px rgba(0,0,0,0.04);">
                <div style="font-size:3rem;margin-bottom:1rem;">📂</div>
                <div style="font-size:1.1rem;font-weight:700;color:#1D1D1F;margin-bottom:0.5rem;">No Sessions Yet</div>
                <div style="color:#6E6E73;font-size:0.88rem;line-height:1.6;">
                    Complete a patient session to see results here.
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        tc = df_log["test_type"].value_counts()
        st.markdown(f"""
        <div class="arc-stat-row">
            <div class="arc-stat-card">
                <div class="arc-stat-label">Total Sessions</div>
                <div class="arc-stat-value">{len(df_log)}</div>
            </div>
            <div class="arc-stat-card">
                <div class="arc-stat-label">Unique Patients</div>
                <div class="arc-stat-value">{df_log['patient_name'].nunique()}</div>
            </div>
            <div class="arc-stat-card">
                <div class="arc-stat-label">Clinicians</div>
                <div class="arc-stat-value">{df_log['clinician_name'].nunique()}</div>
            </div>
            <div class="arc-stat-card">
                <div class="arc-stat-label">Most Common Test</div>
                <div class="arc-stat-value" style="font-size:1rem;">
                    {tc.index[0].replace('_',' ').title() if len(tc) else '—'}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Filters
        st.markdown('<div class="arc-card" style="padding:1.2rem 1.5rem;margin-bottom:1rem;">', unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        with f1:
            pf = st.selectbox("Patient", ["All"] + sorted(df_log["patient_name"].dropna().unique().tolist()))
        with f2:
            tf = st.selectbox("Test Type", ["All"] + sorted(df_log["test_type"].dropna().unique().tolist()))
        with f3:
            cf = st.selectbox("Clinician", ["All"] + sorted(df_log["clinician_name"].dropna().unique().tolist()))
        st.markdown('</div>', unsafe_allow_html=True)

        fdf = df_log.copy()
        if pf != "All": fdf = fdf[fdf["patient_name"] == pf]
        if tf != "All": fdf = fdf[fdf["test_type"] == tf]
        if cf != "All": fdf = fdf[fdf["clinician_name"] == cf]

        st.markdown(
            f"<div style='font-size:0.78rem;color:#6E6E73;margin-bottom:0.8rem;'>"
            f"{len(fdf)} session{'s' if len(fdf) != 1 else ''}</div>",
            unsafe_allow_html=True,
        )

        disp = fdf[["session_id", "patient_name", "clinician_name",
                     "timestamp", "test_type", "duration_sec"]].copy()
        if "timestamp" in disp.columns:
            disp["timestamp"] = disp["timestamp"].apply(
                lambda x: str(x)[:19] if pd.notna(x) else "—"
            )
        if "test_type" in disp.columns:
            disp["test_type"] = disp["test_type"].apply(
                lambda x: x.replace("_", " ").title() if isinstance(x, str) else x
            )
        if "duration_sec" in disp.columns:
            disp["duration_sec"] = disp["duration_sec"].apply(
                lambda x: f"{x:.2f}s" if pd.notna(x) else "—"
            )
        disp.columns = ["Session ID", "Patient", "Clinician", "Timestamp", "Test", "Duration"]
        st.dataframe(disp, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇ Download Session Log", data=fdf.to_csv(index=False),
            file_name=f"arc_sessions_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

        st.markdown("<div class='arc-section-hdr'>Session Detail</div>", unsafe_allow_html=True)

        if len(fdf) > 0:
            opts = {
                (f"{r['patient_name']}  ·  "
                 f"{str(r['test_type']).replace('_',' ').title()}  ·  "
                 f"{str(r['timestamp'])[:19]}"): i
                for i, r in fdf.iterrows()
            }
            sel = st.selectbox("Select a session to inspect", list(opts.keys()))
            if sel:
                row = fdf.loc[opts[sel]]
                ffp = row.get("features_file", "")
                if ffp and isinstance(ffp, str) and os.path.exists(str(ffp)):
                    feat_df = load_features_file(ffp)
                    if not feat_df.empty:
                        ft = feat_df.T.reset_index()
                        ft.columns = ["Feature", "Value"]

                        def fmtv(v):
                            try:
                                fv = float(v)
                                if fv != fv:
                                    return "N/A"
                                return f"{fv:.4f}" if abs(fv) < 10000 else f"{fv:,.1f}"
                            except Exception:
                                return "N/A" if (v == "" or pd.isna(v)) else str(v)

                        ft["Value"] = ft["Value"].apply(fmtv)
                        st.dataframe(ft, use_container_width=True, hide_index=True)
                        st.download_button(
                            "⬇ Download Feature CSV",
                            data=feat_df.to_csv(index=False),
                            file_name=f"{row.get('session_id', 'session')}_features.csv",
                            mime="text/csv", use_container_width=True,
                        )
                    else:
                        st.warning("Feature file is empty.")
                else:
                    st.info("Feature file not found on disk.")