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
    duration = len(audio) / sr
    return duration >= min_seconds


def check_audio_quality(audio: np.ndarray, sr: int) -> dict:
    """Check basic audio quality metrics."""
    rms = float(np.sqrt(np.mean(audio ** 2)))
    snr_estimate = float(20 * np.log10(rms + 1e-8))
    duration = len(audio) / sr
    return {
        "rms": rms,
        "snr_estimate_db": snr_estimate,
        "duration_sec": duration,
        "sample_rate": sr,
        "n_samples": len(audio)
    }


def preprocess_audio(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int, dict]:
    """
    Full preprocessing pipeline:
    1. Resample to target SR if needed
    2. Normalize
    3. Trim silence
    Returns: (processed_audio, sample_rate, quality_info)
    """
    # Resample if needed
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    # Convert to mono if stereo
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Normalize
    audio = normalize_audio(audio)

    # Trim silence
    audio_trimmed = trim_silence(audio, sr)

    # If trimming made it too short, use original
    if len(audio_trimmed) < sr * 0.5:
        audio_trimmed = audio

    quality = check_audio_quality(audio_trimmed, sr)
    return audio_trimmed, sr, quality


def save_audio(audio: np.ndarray, sr: int, session_id: str, test_type: str, base_dir: str = "data") -> str:
    """Save audio to WAV file and return path."""
    os.makedirs(base_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_session = session_id.replace(":", "-").replace("/", "-")
    filename = f"{safe_session}_{test_type}_{timestamp}.wav"
    filepath = os.path.join(base_dir, filename)
    sf.write(filepath, audio, sr, subtype='PCM_16')
    return filepath


def load_audio(filepath: str) -> tuple[np.ndarray, int]:
    """Load audio from file."""
    audio, sr = librosa.load(filepath, sr=None, mono=True)
    return audio, sr


def generate_demo_audio(test_type: str, duration: float = 3.0, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """
    Generate synthetic demo audio for testing when microphone is not available.
    Sustained vowel: sine wave with harmonics
    DDK: amplitude-modulated noise bursts
    """
    t = np.linspace(0, duration, int(sr * duration))

    if test_type == "sustained_vowel":
        # Simulate sustained vowel with F0 ~120 Hz and harmonics
        f0 = 120.0
        audio = np.zeros_like(t)
        for harmonic in range(1, 8):
            amplitude = 1.0 / harmonic
            audio += amplitude * np.sin(2 * np.pi * f0 * harmonic * t)
        # Add slight amplitude modulation (shimmer simulation)
        mod = 1 + 0.02 * np.sin(2 * np.pi * 5.0 * t)
        audio *= mod
        # Add very low noise floor
        audio += 0.005 * np.random.randn(len(t))
    else:
        # Simulate DDK (pa-ta-ka) - amplitude modulated noise bursts
        audio = np.zeros_like(t)
        syllable_rate = 5.0  # 5 syllables/sec
        burst_duration = 0.08  # 80ms each burst
        for i in range(int(duration * syllable_rate)):
            start = int(i / syllable_rate * sr)
            end = min(start + int(burst_duration * sr), len(audio))
            if start < len(audio):
                burst = np.sin(2 * np.pi * 150 * t[start:end])
                burst *= np.hanning(len(burst))
                audio[start:end] += burst
        audio += 0.01 * np.random.randn(len(t))

    return normalize_audio(audio), sr