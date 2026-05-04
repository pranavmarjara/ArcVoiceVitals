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
import base64
from datetime import datetime

matplotlib.use("Agg")

from audio_utils import preprocess_audio, save_audio, generate_demo_audio, check_minimum_duration, SAMPLE_RATE
from features import extract_sustained_vowel_features, extract_ddk_full_features, get_feature_groups
from storage import save_features, log_session, load_master_log, load_features_file, export_session_csv

st.set_page_config(page_title="Arc AI Voice Vitals", page_icon="🎙️", layout="wide", initial_sidebar_state="expanded")

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#F8F9FA",
    "axes.edgecolor": "#E0E0E0", "axes.labelcolor": "#555555",
    "text.color": "#222222", "xtick.color": "#888888", "ytick.color": "#888888",
    "grid.color": "#EEEEEE", "grid.alpha": 0.8, "font.family": "sans-serif",
})

for k, v in {
    "patient_name": "", "clinician_name": "", "session_id": "",
    "session_active": False, "test_step": 0,
    "preview_sid": f"ARC-{datetime.now().strftime('%Y%m%d_%H%M%S')}-{str(uuid.uuid4())[:8].upper()}",
    "recorded_audio_b64": None, "recording_test_key": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Space Grotesk',sans-serif!important;}
.stApp{background:#F2F2F2!important;}
[data-testid="stSidebar"]{background:#111111!important;}
[data-testid="stSidebar"] *{color:#FFFFFF!important;}
[data-testid="stSidebar"] .stRadio label{font-size:0.95rem!important;padding:0.5rem 0.8rem!important;}
.stButton>button{background:#111111!important;color:#FFFFFF!important;border:none!important;border-radius:12px!important;font-weight:600!important;font-size:0.95rem!important;padding:0.7rem 1.8rem!important;}
.stButton>button:hover{background:#333!important;transform:none!important;box-shadow:none!important;}
.stTextInput input{background:#fff!important;border:1px solid #E0E0E0!important;color:#111!important;border-radius:8px!important;}
.stTextInput label{color:#444!important;font-weight:500!important;}
[data-testid="stMetric"]{background:#fff!important;border:1px solid #E8E8E8!important;border-radius:10px!important;}
[data-testid="stMetric"] label{color:#888!important;}
[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#111!important;}
.streamlit-expanderHeader{background:#fff!important;border:1px solid #E8E8E8!important;color:#111!important;}
div[data-testid="stExpander"]{border:1px solid #E8E8E8!important;border-radius:10px!important;background:#fff!important;}
.stDataFrame{border:1px solid #E8E8E8!important;}
.stInfo{background:#EEF4FF!important;} .stSuccess{background:#EFFFEF!important;} .stWarning{background:#FFFBEE!important;} .stError{background:#FFF5F5!important;}
.arc-topbar{display:flex;align-items:center;justify-content:space-between;padding:1rem 2.5rem;background:#111;border-bottom:1px solid #222;margin:-1rem -1rem 0 -1rem;}
.arc-topbar-brand{font-size:1.15rem;font-weight:700;color:#fff;letter-spacing:0.02em;}
.arc-topbar-tag{font-size:0.7rem;font-weight:600;letter-spacing:0.18em;color:#888;text-transform:uppercase;}
.arc-sid-box{background:#F5F5F5;border:1px solid #E0E0E0;border-radius:8px;padding:0.8rem 1rem;margin:1rem 0;}
.arc-sid-val{font-family:monospace;font-size:0.88rem;color:#1A6BFF;font-weight:600;}
.arc-progress-bg{width:100%;height:4px;background:#E0E0E0;border-radius:2px;margin-bottom:0.4rem;}
.arc-progress-fill{height:4px;background:#1A6BFF;border-radius:2px;}
.arc-prompt-text{font-size:5.5rem;font-weight:300;color:#111;letter-spacing:0.05em;text-align:center;margin:1.5rem 0;font-family:Georgia,serif;}
.arc-test-label{font-size:0.72rem;font-weight:700;letter-spacing:0.22em;color:#1A6BFF;text-transform:uppercase;text-align:center;margin-bottom:1rem;}
.arc-instruction{font-size:0.83rem;color:#888;max-width:540px;margin:0 auto 2rem auto;line-height:1.75;text-align:center;}
.arc-results-hdr{font-size:0.7rem;font-weight:700;letter-spacing:0.15em;color:#888;text-transform:uppercase;margin:2rem 0 1rem 0;padding-bottom:0.5rem;border-bottom:1px solid #E0E0E0;}
.arc-status-active{background:#EFFFEF;border:1px solid #34C759;border-radius:12px;padding:1.5rem;}
.arc-status-inactive{background:#FFF5F5;border:1px solid #FFD0CC;border-radius:12px;padding:1.5rem;}

/* Recorder widget styles (injected into iframe) */
.rec-outer{display:flex;flex-direction:column;align-items:center;gap:1.2rem;padding:1rem 0;}
.rec-btn-row{display:flex;gap:1.5rem;justify-content:center;}
.rec-btn{display:inline-flex;align-items:center;gap:0.6rem;padding:0.85rem 2.4rem;border-radius:12px;font-size:1rem;font-weight:600;cursor:pointer;border:none;transition:background 0.18s ease;font-family:'Space Grotesk',sans-serif;}
.rec-btn-record{background:#111;color:#fff;}
.rec-btn-record:hover{background:#333;}
.rec-btn-stop{background:#FF453A;color:#fff;}
.rec-btn-stop:hover{background:#cc3830;}
.rec-btn-play{background:#111;color:#fff;}
.rec-btn-play:hover{background:#333;}
.rec-status{font-size:0.8rem;color:#888;text-align:center;min-height:1.2rem;}
.rec-status.recording{color:#FF453A;font-weight:600;}
.rec-timer{font-family:monospace;font-size:1.1rem;color:#111;font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1.2rem 0 1.5rem 0;border-bottom:1px solid #333;margin-bottom:1.5rem;">
        <div style="font-size:1.2rem;font-weight:700;color:#fff;">Arc AI Labs</div>
        <div style="font-size:0.7rem;color:#888;text-transform:uppercase;letter-spacing:0.1em;">Voice Vitals Analyzer</div>
        <div style="font-size:0.72rem;color:#666;margin-top:0.5rem;">Arc AI Labs Private Limited</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("", ["🧑‍⚕️  Session & Test", "📋  Patient History"], label_visibility="collapsed")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    if st.session_state.session_active:
        st.markdown(f"""
        <div style="padding:0.8rem;background:rgba(48,209,88,0.08);border:1px solid #34C759;border-radius:8px;font-size:0.78rem;">
            <div style="color:#34C759;font-weight:600;margin-bottom:0.4rem;">● ACTIVE SESSION</div>
            <div style="color:#fff;font-weight:600;">{st.session_state.patient_name}</div>
            <div style="color:#888;font-size:0.72rem;">{st.session_state.clinician_name}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""<div style="position:fixed;bottom:1rem;left:0.5rem;right:0.5rem;font-size:0.68rem;color:#555;text-align:center;">⚠️ Not for clinical diagnosis</div>""", unsafe_allow_html=True)


def mic_recorder_component(key: str) -> str | None:
    """
    Renders a Record / Stop / Play UI using st.components.v1.html.
    Returns base64-encoded WAV string when recording is done, else None.
    """
    import streamlit.components.v1 as components

    recorder_html = f"""
<!DOCTYPE html>
<html>
<head>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'Space Grotesk', sans-serif; }}
  .outer {{ display: flex; flex-direction: column; align-items: center; gap: 1rem; padding: 1.2rem 0; }}
  .btn-row {{ display: flex; gap: 1.5rem; justify-content: center; }}
  button {{
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.85rem 2.4rem; border-radius: 12px; font-size: 1rem;
    font-weight: 600; cursor: pointer; border: none;
    font-family: inherit; transition: background 0.15s;
  }}
  #recordBtn {{ background: #111; color: #fff; }}
  #recordBtn:hover {{ background: #333; }}
  #recordBtn:disabled {{ background: #888; cursor: not-allowed; }}
  #stopBtn {{ background: #FF453A; color: #fff; display: none; }}
  #stopBtn:hover {{ background: #cc3830; }}
  #playBtn {{ background: #111; color: #fff; display: none; }}
  #playBtn:hover {{ background: #333; }}
  #status {{ font-size: 0.8rem; color: #888; text-align: center; min-height: 1.2rem; }}
  #timer {{ font-family: monospace; font-size: 1.1rem; color: #111; font-weight: 600; display: none; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; background: #FF453A;
          display: inline-block; animation: blink 1s infinite; }}
  @keyframes blink {{ 0%,100%{{opacity:1}} 50%{{opacity:0}} }}
</style>
</head>
<body>
<div class="outer">
  <div id="timer">0:00</div>
  <div class="btn-row">
    <button id="recordBtn">🎙️ Record</button>
    <button id="stopBtn">⏹ Stop</button>
    <button id="playBtn">🔊 Play</button>
  </div>
  <div id="status">Press Record to start</div>
</div>

<script>
let mediaRecorder = null;
let chunks = [];
let timerInterval = null;
let seconds = 0;
let audioBlob = null;
let audioUrl = null;
let audioEl = null;

const recordBtn = document.getElementById('recordBtn');
const stopBtn   = document.getElementById('stopBtn');
const playBtn   = document.getElementById('playBtn');
const status    = document.getElementById('status');
const timerEl   = document.getElementById('timer');

function fmtTime(s) {{
  const m = Math.floor(s/60);
  const ss = String(s%60).padStart(2,'0');
  return m+':'+ss;
}}

recordBtn.addEventListener('click', async () => {{
  chunks = []; audioBlob = null; audioUrl = null;
  playBtn.style.display = 'none';
  try {{
    const stream = await navigator.mediaDevices.getUserMedia({{audio: true}});
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => {{ if(e.data.size>0) chunks.push(e.data); }};
    mediaRecorder.onstop = () => {{
      audioBlob = new Blob(chunks, {{type:'audio/wav'}});
      audioUrl  = URL.createObjectURL(audioBlob);
      audioEl   = new Audio(audioUrl);
      playBtn.style.display = 'inline-flex';
      status.innerHTML = '✅ Recording saved — press Play to preview or proceed';
      status.style.color = '#34C759';
      // Send base64 to Streamlit
      const reader = new FileReader();
      reader.onloadend = () => {{
        const b64 = reader.result.split(',')[1];
        window.parent.postMessage({{
          type: 'streamlit:setComponentValue',
          value: b64
        }}, '*');
      }};
      reader.readAsDataURL(audioBlob);
    }};
    mediaRecorder.start();
    seconds = 0;
    timerEl.style.display = 'block';
    timerEl.textContent = fmtTime(seconds);
    timerInterval = setInterval(() => {{
      seconds++;
      timerEl.textContent = fmtTime(seconds);
    }}, 1000);
    recordBtn.style.display = 'none';
    stopBtn.style.display   = 'inline-flex';
    status.innerHTML = '<span class="dot"></span>  Recording...';
    status.style.color = '#FF453A';
  }} catch(err) {{
    status.textContent = '❌ Microphone access denied. Please allow mic permissions.';
    status.style.color = '#FF453A';
  }}
}});

stopBtn.addEventListener('click', () => {{
  if(mediaRecorder && mediaRecorder.state !== 'inactive') {{
    mediaRecorder.stop();
    mediaRecorder.stream.getTracks().forEach(t => t.stop());
  }}
  clearInterval(timerInterval);
  stopBtn.style.display   = 'none';
  recordBtn.style.display = 'inline-flex';
  timerEl.style.display   = 'none';
}});

playBtn.addEventListener('click', () => {{
  if(audioEl) {{ audioEl.currentTime = 0; audioEl.play(); }}
}});
</script>
</body>
</html>
"""
    result = components.html(recorder_html, height=160, key=key)
    return result


# ════════════════════════════════════════════════════════════════════════
#  PAGE 1 — SESSION & TEST
# ════════════════════════════════════════════════════════════════════════
if "Session" in page:

    st.markdown("""
    <div class="arc-topbar">
        <div class="arc-topbar-brand">Arc Speech</div>
        <div class="arc-topbar-tag">Voice Vitals Test</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── PHASE 1: Registration ────────────────────────────────────────────
    if not st.session_state.session_active:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown("""
            <div style="background:#fff;border:1px solid #E8E8E8;border-radius:14px;padding:2rem 2.5rem;margin-bottom:1.5rem;">
                <div style="font-size:1.3rem;font-weight:700;color:#111;margin-bottom:0.3rem;">Patient Details</div>
                <div style="font-size:0.83rem;color:#888;margin-bottom:1.2rem;">Fill in the details to begin the voice assessment</div>
            </div>
            """, unsafe_allow_html=True)

            pname = st.text_input("Patient Name", placeholder="Enter patient full name")
            cname = st.text_input("Clinician Name", placeholder="Enter clinician full name")

            st.markdown(f"""
            <div class="arc-sid-box">
                <div style="font-size:0.7rem;font-weight:700;letter-spacing:0.12em;color:#888;text-transform:uppercase;margin-bottom:0.3rem;">Auto-Generated Session ID</div>
                <div class="arc-sid-val">{st.session_state.preview_sid}</div>
            </div>
            """, unsafe_allow_html=True)

            cr1, cr2 = st.columns(2)
            with cr1:
                if st.button("🔄 Regenerate ID"):
                    st.session_state.preview_sid = f"ARC-{datetime.now().strftime('%Y%m%d_%H%M%S')}-{str(uuid.uuid4())[:8].upper()}"
                    st.rerun()
            with cr2:
                if st.button("✅  Start Session & Begin Test", use_container_width=True):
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
                        st.session_state.recorded_audio_b64 = None
                        st.session_state.preview_sid = f"ARC-{datetime.now().strftime('%Y%m%d_%H%M%S')}-{str(uuid.uuid4())[:8].upper()}"
                        st.rerun()

        with col2:
            st.markdown("""
            <div class="arc-status-inactive">
                <div style="font-size:0.75rem;font-weight:700;color:#FF453A;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.6rem;">○ No Active Session</div>
                <div style="font-size:0.85rem;color:#888;">Enter patient details and click <strong style="color:#111;">Start Session & Begin Test</strong>.</div>
            </div>
            <div style="height:1rem"></div>
            <div style="background:#fff;border:1px solid #E8E8E8;border-radius:12px;padding:1.2rem 1.5rem;">
                <div style="font-size:0.7rem;font-weight:700;color:#888;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:1rem;">Workflow</div>
                <div style="color:#1A6BFF;font-weight:600;font-size:0.85rem;">① Enter Patient Details</div>
                <div style="font-size:0.75rem;color:#AAA;padding-left:1rem;border-left:2px solid #E8E8E8;margin-left:0.5rem;padding-bottom:0.5rem;">Session auto-created</div>
                <div style="color:#AAA;font-size:0.85rem;">② Sustained Vowel Test</div>
                <div style="font-size:0.75rem;color:#AAA;padding-left:1rem;border-left:2px solid #E8E8E8;margin-left:0.5rem;padding-bottom:0.5rem;">Record "aaah" for 3–5s</div>
                <div style="color:#AAA;font-size:0.85rem;">③ DDK Test</div>
                <div style="font-size:0.75rem;color:#AAA;padding-left:1rem;margin-left:0.5rem;">Record "pa-ta-ka"</div>
            </div>
            """, unsafe_allow_html=True)

    # ── PHASE 2: Test ────────────────────────────────────────────────────
    else:
        TEST_CONFIG = {
            0: {"key": "sustained_vowel", "label": "SUSTAINED VOWEL", "prompt": "aaah",
                "instruction": "For standardised testing please ask the patient to take a normal breath and sustain the vowel at a comfortable pitch and loudness for 3–5 seconds as steadily as possible."},
            1: {"key": "ddk", "label": "DDK REPETITION", "prompt": "pa-ta-ka",
                "instruction": "For standardised testing please ask the patient to repeat pa-ta-ka as quickly and clearly as possible for 5–7 seconds. Avoid coaching the rate."},
        }

        step = st.session_state.test_step
        cfg = TEST_CONFIG[min(step, 1)]
        test_key = cfg["key"]
        pct = int((step / 2) * 100)

        # Patient info strip
        st.markdown(f"""
        <div style="display:flex;gap:1.5rem;padding:0.8rem 1.2rem;background:#fff;border:1px solid #E8E8E8;border-radius:10px;margin-bottom:1.5rem;flex-wrap:wrap;align-items:center;">
            <div><div style="font-size:0.68rem;color:#888;text-transform:uppercase;">Patient</div><div style="font-weight:600;color:#111;">{st.session_state.patient_name}</div></div>
            <div style="border-left:1px solid #E8E8E8;padding-left:1.5rem;"><div style="font-size:0.68rem;color:#888;text-transform:uppercase;">Clinician</div><div style="font-weight:600;color:#111;">{st.session_state.clinician_name}</div></div>
            <div style="border-left:1px solid #E8E8E8;padding-left:1.5rem;"><div style="font-size:0.68rem;color:#888;text-transform:uppercase;">Session ID</div><div style="font-family:monospace;font-size:0.78rem;color:#1A6BFF;">{st.session_state.session_id}</div></div>
            <div style="margin-left:auto;"><span style="background:#EFFFEF;border:1px solid #34C759;border-radius:20px;padding:0.2rem 0.8rem;font-size:0.72rem;color:#34C759;font-weight:600;">● LIVE</span></div>
        </div>
        """, unsafe_allow_html=True)

        # Progress bar
        st.markdown(f"""
        <div class="arc-progress-bg"><div class="arc-progress-fill" style="width:{pct}%"></div></div>
        <div style="font-size:0.75rem;color:#888;margin-bottom:2rem;">Test {step+1} of 2 · Patient: {st.session_state.patient_name}</div>
        """, unsafe_allow_html=True)

        # Test label + giant prompt word
        st.markdown(f"""
        <div class="arc-test-label">{cfg['label']}</div>
        <div class="arc-prompt-text">{cfg['prompt']}</div>
        <div class="arc-instruction">{cfg['instruction']}</div>
        """, unsafe_allow_html=True)

        # ── Mic Recorder ────────────────────────────────────────────────
        _, mid, _ = st.columns([2, 3, 2])
        with mid:
            rec_result = mic_recorder_component(key=f"recorder_{test_key}_{step}")

            # Capture base64 from recorder component
            if rec_result is not None and isinstance(rec_result, str) and len(rec_result) > 100:
                st.session_state.recorded_audio_b64 = rec_result
                st.session_state.recording_test_key = test_key

            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

            # Action buttons below recorder
            bb1, bb2, bb3 = st.columns(3)
            with bb1:
                use_demo = st.button("🔬 Demo", use_container_width=True, key=f"demo_{step}")
            with bb2:
                if st.session_state.recorded_audio_b64 and st.session_state.recording_test_key == test_key:
                    process_btn = st.button("⚡ Process Recording", use_container_width=True, key=f"proc_{step}")
                else:
                    process_btn = False
            with bb3:
                end_btn = st.button("🔴 End Session", use_container_width=True, key=f"end_{step}")

            skip_btn = st.button("▶ Skip to Next Test" if step == 0 else "▶ Finish", use_container_width=True, key=f"skip_{step}")

        if end_btn:
            st.session_state.session_active = False
            st.session_state.patient_name = ""
            st.session_state.clinician_name = ""
            st.session_state.session_id = ""
            st.session_state.test_step = 0
            st.session_state.recorded_audio_b64 = None
            st.rerun()

        if skip_btn:
            st.session_state.recorded_audio_b64 = None
            if step == 0:
                st.session_state.test_step = 1
                st.rerun()
            else:
                st.session_state.test_step = 0
                st.session_state.session_active = False
                st.balloons()
                st.success("✅ Both tests complete! View results in Patient History.")
                st.rerun()

        # ── Load audio from recording or demo ───────────────────────────
        audio_data = None
        audio_sr = SAMPLE_RATE

        if use_demo:
            with st.spinner("Generating demo audio..."):
                audio_data, audio_sr = generate_demo_audio(test_key, duration=4.0)
            st.session_state.recorded_audio_b64 = None
            st.info("ℹ️ Demo audio generated.")

        elif process_btn and st.session_state.recorded_audio_b64:
            try:
                raw_bytes = base64.b64decode(st.session_state.recorded_audio_b64)
                audio_data, audio_sr = sf.read(io.BytesIO(raw_bytes))
                if audio_data.ndim > 1:
                    audio_data = np.mean(audio_data, axis=1)
                st.success(f"✅ Recording loaded — {len(audio_data)/audio_sr:.2f}s @ {audio_sr} Hz")
            except Exception as e:
                st.error(f"Could not decode recording: {e}")

        # ── Pipeline ─────────────────────────────────────────────────────
        if audio_data is not None:
            audio_p, sr_out, quality = preprocess_audio(audio_data, audio_sr)

            if not check_minimum_duration(audio_p, sr_out, 1.0):
                st.error("❌ Recording too short (< 1 second). Please record again.")
            else:
                if quality["rms"] < 0.001:
                    st.warning("⚠️ Audio level very low — check microphone.")

                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Duration", f"{quality['duration_sec']:.2f}s")
                c2.metric("Sample Rate", f"{quality['sample_rate']:,} Hz")
                c3.metric("RMS", f"{quality['rms']:.4f}")
                c4.metric("Level", f"{quality['snr_estimate_db']:.1f} dBFS")

                st.markdown("<div class='arc-results-hdr'>Waveform & Spectrogram</div>", unsafe_allow_html=True)
                pw, ps = st.columns(2)
                with pw:
                    fig, ax = plt.subplots(figsize=(6,2.5))
                    t = np.linspace(0, len(audio_p)/sr_out, len(audio_p))
                    ax.plot(t, audio_p, color="#1A6BFF", linewidth=0.6, alpha=0.9)
                    ax.fill_between(t, audio_p, alpha=0.15, color="#1A6BFF")
                    ax.set_xlabel("Time (s)", fontsize=8); ax.set_ylabel("Amplitude", fontsize=8)
                    ax.set_title("Waveform", fontsize=9); ax.set_xlim(0, t[-1]); ax.grid(True, alpha=0.4)
                    plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
                with ps:
                    fig2, ax2 = plt.subplots(figsize=(6,2.5))
                    D = librosa.amplitude_to_db(np.abs(librosa.stft(audio_p, n_fft=1024, hop_length=256)), ref=np.max)
                    img = ax2.imshow(D, aspect='auto', origin='lower',
                                     extent=[0, len(audio_p)/sr_out, 0, sr_out/2000],
                                     cmap='Blues', vmin=-80, vmax=0)
                    ax2.set_xlabel("Time (s)", fontsize=8); ax2.set_ylabel("Freq (kHz)", fontsize=8)
                    ax2.set_title("Spectrogram", fontsize=9)
                    plt.colorbar(img, ax=ax2, label="dB", pad=0.02)
                    plt.tight_layout(); st.pyplot(fig2, use_container_width=True); plt.close(fig2)

                st.markdown("<div class='arc-results-hdr'>Extracted Features</div>", unsafe_allow_html=True)
                prog = st.progress(0, text="Extracting features...")
                features = None
                try:
                    prog.progress(20, text="Running pipeline...")
                    features = extract_sustained_vowel_features(audio_p, sr_out) if test_key == "sustained_vowel" else extract_ddk_full_features(audio_p, sr_out)
                    prog.progress(75, text="Saving...")
                    afp = save_audio(audio_p, sr_out, st.session_state.session_id, test_key)
                    ffp = save_features(features, st.session_state.session_id, test_key)
                    log_session(st.session_state.session_id, st.session_state.patient_name,
                                st.session_state.clinician_name, test_key, afp, ffp, quality["duration_sec"])
                    prog.progress(100); prog.empty()
                except Exception as e:
                    prog.empty(); st.error(f"Feature extraction error: {e}"); st.exception(e)

                if features:
                    groups = get_feature_groups(test_key)
                    for gname, keys in groups.items():
                        avail = [k for k in keys if k in features]
                        if not avail: continue
                        expanded = gname in ["Fundamental Frequency (F0)","DDK Metrics","Voice Quality","Perturbation"]
                        with st.expander(f"**{gname}** — {len(avail)} features", expanded=expanded):
                            rows = []
                            for k in avail:
                                v = features.get(k, float('nan'))
                                if isinstance(v, float) and v != v: dv = "N/A"
                                elif isinstance(v, float): dv = f"{v:.4f}" if abs(v) < 10000 else f"{v:,.1f}"
                                else: dv = str(v)
                                rows.append({"Feature": k, "Value": dv})
                            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                    st.markdown("<div class='arc-results-hdr'>Export</div>", unsafe_allow_html=True)
                    e1, e2 = st.columns(2)
                    with e1:
                        csv = export_session_csv(st.session_state.session_id, st.session_state.patient_name,
                                                 st.session_state.clinician_name, test_key, features)
                        st.download_button("⬇️ Download Feature CSV", data=csv,
                                           file_name=f"{st.session_state.session_id}_{test_key}.csv",
                                           mime="text/csv", use_container_width=True)
                    with e2:
                        buf = io.BytesIO()
                        sf.write(buf, audio_p, sr_out, format="WAV"); buf.seek(0)
                        st.download_button("⬇️ Download Audio WAV", data=buf,
                                           file_name=f"{st.session_state.session_id}_{test_key}.wav",
                                           mime="audio/wav", use_container_width=True)

                    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
                    nx1, nx2, nx3 = st.columns([2,2,2])
                    with nx2:
                        nlabel = "▶  Next: DDK Test" if step == 0 else "✅  All Tests Complete"
                        if st.button(nlabel, use_container_width=True, key=f"next_{step}"):
                            st.session_state.recorded_audio_b64 = None
                            if step == 0:
                                st.session_state.test_step = 1; st.rerun()
                            else:
                                st.session_state.test_step = 0
                                st.session_state.session_active = False
                                st.balloons()
                                st.success("Both tests complete! Check Patient History.")
                                st.rerun()

                    st.markdown("""<div style="margin-top:1.5rem;padding:0.8rem 1rem;background:#FFFBEE;border:1px solid #FFE0A0;border-radius:8px;font-size:0.78rem;color:#888;">
                    ⚠️ <strong style="color:#333;">Disclaimer:</strong> For research and data collection only. Not for clinical diagnosis.</div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
#  PAGE 2 — PATIENT HISTORY
# ════════════════════════════════════════════════════════════════════════
else:
    st.markdown("""
    <div class="arc-topbar">
        <div class="arc-topbar-brand">Arc Speech</div>
        <div class="arc-topbar-tag">Patient History</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    df_log = load_master_log()

    if df_log.empty:
        st.markdown("""
        <div style="text-align:center;padding:3rem;background:#fff;border:1px dashed #E0E0E0;border-radius:12px;margin:2rem 0;">
            <div style="font-size:3rem;margin-bottom:1rem;">🗂️</div>
            <div style="font-size:1.1rem;font-weight:600;color:#111;margin-bottom:0.5rem;">No Sessions Yet</div>
            <div style="color:#888;font-size:0.9rem;">Start a patient session and run a voice test to see history here.</div>
        </div>""", unsafe_allow_html=True)
    else:
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Total Sessions", len(df_log))
        m2.metric("Unique Patients", df_log["patient_name"].nunique())
        m3.metric("Clinicians", df_log["clinician_name"].nunique())
        tc = df_log["test_type"].value_counts()
        m4.metric("Most Common Test", tc.index[0].replace("_"," ").title() if len(tc) else "N/A")

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        f1,f2,f3 = st.columns(3)
        with f1: pf = st.selectbox("Patient", ["All"] + sorted(df_log["patient_name"].dropna().unique().tolist()))
        with f2: tf = st.selectbox("Test Type", ["All"] + sorted(df_log["test_type"].dropna().unique().tolist()))
        with f3: cf = st.selectbox("Clinician", ["All"] + sorted(df_log["clinician_name"].dropna().unique().tolist()))

        fdf = df_log.copy()
        if pf != "All": fdf = fdf[fdf["patient_name"] == pf]
        if tf != "All": fdf = fdf[fdf["test_type"] == tf]
        if cf != "All": fdf = fdf[fdf["clinician_name"] == cf]

        st.markdown(f"**{len(fdf)} session(s) found**")
        disp = fdf[["session_id","patient_name","clinician_name","timestamp","test_type","duration_sec"]].copy()
        if "timestamp" in disp.columns:
            disp["timestamp"] = disp["timestamp"].apply(lambda x: str(x)[:19] if pd.notna(x) else "N/A")
        if "test_type" in disp.columns:
            disp["test_type"] = disp["test_type"].apply(lambda x: x.replace("_"," ").title() if isinstance(x,str) else x)
        if "duration_sec" in disp.columns:
            disp["duration_sec"] = disp["duration_sec"].apply(lambda x: f"{x:.2f}s" if pd.notna(x) else "N/A")
        st.dataframe(disp, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download Session Log", data=fdf.to_csv(index=False),
                           file_name=f"arc_sessions_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")

        st.markdown("---")
        st.markdown("### Session Detail Viewer")
        if len(fdf) > 0:
            opts = {f"{r['patient_name']} | {str(r['test_type']).replace('_',' ').title()} | {str(r['timestamp'])[:19]}": i
                    for i, r in fdf.iterrows()}
            sel = st.selectbox("Select session", list(opts.keys()))
            if sel:
                row = fdf.loc[opts[sel]]
                ffp = row.get("features_file","")
                if ffp and isinstance(ffp, str) and os.path.exists(str(ffp)):
                    feat_df = load_features_file(ffp)
                    if not feat_df.empty:
                        ft = feat_df.T.reset_index(); ft.columns = ["Feature","Value"]
                        def fmtv(v):
                            try:
                                fv = float(v)
                                if fv != fv: return "N/A"
                                return f"{fv:.4f}" if abs(fv) < 10000 else f"{fv:,.1f}"
                            except: return "N/A" if (v=="" or pd.isna(v)) else str(v)
                        ft["Value"] = ft["Value"].apply(fmtv)
                        st.dataframe(ft, use_container_width=True, hide_index=True)
                        st.download_button("⬇️ Download Feature CSV", data=feat_df.to_csv(index=False),
                                           file_name=f"{row.get('session_id','session')}_features.csv",
                                           mime="text/csv", use_container_width=True)
                    else:
                        st.warning("Feature file is empty.")
                else:
                    st.info("Feature file not found on disk.")