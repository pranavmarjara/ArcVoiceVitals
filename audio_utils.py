import numpy as np
import soundfile as sf
import librosa
import os
from datetime import datetime

SAMPLE_RATE = 44100
CHANNELS = 1


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio to [-1, 1] range."""
    max_val = np.max(np.abs(audio))
    if max_val < 1e-8:
        return audio
    return audio / max_val


def trim_silence(audio: np.ndarray, sr: int, top_db: float = 30.0) -> np.ndarray:
    """Energy-based silence trimming."""
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db, frame_length=512, hop_length=128)
    return trimmed


def check_minimum_duration(audio: np.ndarray, sr: int, min_seconds: float = 1.0) -> bool:
    """Check if audio meets minimum duration requirement."""
    return (len(audio) / sr) >= min_seconds


def estimate_snr(audio_raw: np.ndarray, sr: int) -> float:
    """
    Estimate SNR in dB using a noise-floor estimate from the quietest frames.

    Strategy:
      - Split signal into short frames (25 ms, 10 ms hop)
      - Compute RMS per frame
      - Signal power  = mean of the top 10 % of frame RMS values  (voiced/active frames)
      - Noise power   = mean of the bottom 10 % of frame RMS values (quietest / noise frames)
      - SNR (dB)      = 20 * log10(signal_rms / noise_rms)

    This is computed on the RAW (pre-normalization) audio so that actual
    recording level differences between sessions are preserved.
    """
    frame_len = int(0.025 * sr)   # 25 ms
    hop_len   = int(0.010 * sr)   # 10 ms hop

    # Build frames
    n_frames = max(1, (len(audio_raw) - frame_len) // hop_len + 1)
    frame_rms = np.array([
        float(np.sqrt(np.mean(audio_raw[i * hop_len: i * hop_len + frame_len] ** 2)))
        for i in range(n_frames)
        if i * hop_len + frame_len <= len(audio_raw)
    ])

    if len(frame_rms) < 4:
        # Too short to estimate properly — fall back to global RMS dBFS
        rms = float(np.sqrt(np.mean(audio_raw ** 2)))
        return float(20 * np.log10(rms + 1e-8))

    n_tail = max(1, len(frame_rms) // 10)
    sorted_rms = np.sort(frame_rms)

    noise_rms  = float(np.mean(sorted_rms[:n_tail]) + 1e-8)   # quietest 10 %
    signal_rms = float(np.mean(sorted_rms[-n_tail:]) + 1e-8)  # loudest  10 %

    snr_db = float(20 * np.log10(signal_rms / noise_rms))
    return round(snr_db, 2)


def check_audio_quality(audio_raw: np.ndarray, audio_processed: np.ndarray, sr: int) -> dict:
    """
    Compute quality metrics.

    Parameters
    ----------
    audio_raw       : original audio BEFORE normalization (preserves recording level)
    audio_processed : trimmed/normalized audio (used only for duration / n_samples)
    sr              : sample rate

    Returns
    -------
    dict with keys:
        rms              – RMS of the processed (normalised) signal  [0..1]
        level_dbfs       – recording level of the RAW signal in dBFS (≤ 0)
        snr_estimate_db  – true SNR estimate from RAW audio (dB, higher = cleaner)
        duration_sec     – duration of the PROCESSED (trimmed) audio
        sample_rate      – sample rate
        n_samples        – number of samples in processed audio
    """
    # RMS on normalised audio (for pipeline downstream checks like "too quiet")
    rms_processed = float(np.sqrt(np.mean(audio_processed ** 2)))

    # Recording level on RAW audio (tells you how much headroom above noise floor)
    rms_raw       = float(np.sqrt(np.mean(audio_raw ** 2)))
    level_dbfs    = float(20 * np.log10(rms_raw + 1e-8))

    # True SNR on RAW audio
    snr_db        = estimate_snr(audio_raw, sr)

    duration      = len(audio_processed) / sr

    return {
        "rms":              rms_processed,
        "level_dbfs":       round(level_dbfs, 2),
        "snr_estimate_db":  snr_db,           # NOW a real SNR, computed on raw audio
        "duration_sec":     round(duration, 3),
        "sample_rate":      sr,
        "n_samples":        len(audio_processed),
    }


def preprocess_audio(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int, dict]:
    """
    Full preprocessing pipeline.

    Order
    -----
    1. Resample to target SR if needed
    2. Convert to mono
    3. *** Capture quality metrics on RAW audio BEFORE normalisation ***
    4. Normalise
    5. Trim silence
    6. Return (processed_audio, sr, quality_dict)

    Quality metrics are computed on the raw signal so that actual recording
    level and SNR are meaningful across sessions.
    """
    # 1. Resample
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    # 2. Mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # 3. Keep a reference to raw audio for quality metrics
    audio_raw = audio.copy()

    # 4. Normalise
    audio = normalize_audio(audio)

    # 5. Trim silence
    audio_trimmed = trim_silence(audio, sr)
    if len(audio_trimmed) < sr * 0.5:
        audio_trimmed = audio   # guard: don't over-trim short recordings

    # 6. Quality — raw audio for level/SNR, trimmed for duration
    quality = check_audio_quality(audio_raw, audio_trimmed, sr)

    return audio_trimmed, sr, quality


def save_audio(audio: np.ndarray, sr: int, session_id: str, test_type: str,
               base_dir: str = "data") -> str:
    """Save audio to WAV file and return path."""
    os.makedirs(base_dir, exist_ok=True)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_session = session_id.replace(":", "-").replace("/", "-")
    filename    = f"{safe_session}_{test_type}_{timestamp}.wav"
    filepath    = os.path.join(base_dir, filename)
    sf.write(filepath, audio, sr, subtype="PCM_16")
    return filepath


def load_audio(filepath: str) -> tuple[np.ndarray, int]:
    """Load audio from file."""
    audio, sr = librosa.load(filepath, sr=None, mono=True)
    return audio, sr


def generate_demo_audio(test_type: str, duration: float = 3.0,
                        sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """
    Generate synthetic demo audio for testing when microphone is unavailable.
    Sustained vowel : sine wave with harmonics.
    DDK             : amplitude-modulated bursts.
    """
    t = np.linspace(0, duration, int(sr * duration))

    if test_type == "sustained_vowel":
        f0    = 120.0
        audio = np.zeros_like(t)
        for harmonic in range(1, 8):
            audio += (1.0 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t)
        mod    = 1 + 0.02 * np.sin(2 * np.pi * 5.0 * t)
        audio *= mod
        audio += 0.005 * np.random.randn(len(t))
    else:
        audio          = np.zeros_like(t)
        syllable_rate  = 5.0
        burst_duration = 0.08
        for i in range(int(duration * syllable_rate)):
            start = int(i / syllable_rate * sr)
            end   = min(start + int(burst_duration * sr), len(audio))
            if start < len(audio):
                burst           = np.sin(2 * np.pi * 150 * t[start:end])
                burst          *= np.hanning(len(burst))
                audio[start:end] += burst
        audio += 0.01 * np.random.randn(len(t))

    return normalize_audio(audio), sr