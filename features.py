import numpy as np
import librosa
import scipy.signal
import scipy.stats
from typing import Optional
import warnings

warnings.filterwarnings("ignore")

try:
    import parselmouth
    from parselmouth.praat import call
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    PARSELMOUTH_AVAILABLE = False


# ─────────────────────────────────────────────
# PRAAT-BASED FEATURES (via parselmouth)
# ─────────────────────────────────────────────

def _get_praat_sound(audio: np.ndarray, sr: int) -> Optional["parselmouth.Sound"]:
    if not PARSELMOUTH_AVAILABLE:
        return None
    try:
        sound = parselmouth.Sound(audio, sampling_frequency=sr)
        return sound
    except Exception:
        return None


def extract_f0_features(audio: np.ndarray, sr: int) -> dict:
    """Extract fundamental frequency (F0) statistics."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            pitch = call(sound, "To Pitch", 0.0, 75.0, 600.0)
            f0_values = pitch.selected_array['frequency']
            f0_voiced = f0_values[f0_values > 0]

            if len(f0_voiced) > 5:
                features["F0_Mean_Hz"] = float(np.mean(f0_voiced))
                features["F0_Min_Hz"] = float(np.min(f0_voiced))
                features["F0_Max_Hz"] = float(np.max(f0_voiced))
                features["F0_Std_Hz"] = float(np.std(f0_voiced))
                features["F0_Range_Hz"] = float(np.max(f0_voiced) - np.min(f0_voiced))
            else:
                features.update({"F0_Mean_Hz": np.nan, "F0_Min_Hz": np.nan,
                                  "F0_Max_Hz": np.nan, "F0_Std_Hz": np.nan, "F0_Range_Hz": np.nan})
        except Exception:
            features.update({"F0_Mean_Hz": np.nan, "F0_Min_Hz": np.nan,
                              "F0_Max_Hz": np.nan, "F0_Std_Hz": np.nan, "F0_Range_Hz": np.nan})
    else:
        # Fallback: pyin
        try:
            f0_arr, voiced_flag, _ = librosa.pyin(
                audio, fmin=75.0, fmax=600.0, sr=sr, frame_length=2048
            )
            f0_voiced = f0_arr[voiced_flag & ~np.isnan(f0_arr)]
            if len(f0_voiced) > 5:
                features["F0_Mean_Hz"] = float(np.nanmean(f0_voiced))
                features["F0_Min_Hz"] = float(np.nanmin(f0_voiced))
                features["F0_Max_Hz"] = float(np.nanmax(f0_voiced))
                features["F0_Std_Hz"] = float(np.nanstd(f0_voiced))
                features["F0_Range_Hz"] = float(np.nanmax(f0_voiced) - np.nanmin(f0_voiced))
            else:
                features.update({"F0_Mean_Hz": np.nan, "F0_Min_Hz": np.nan,
                                  "F0_Max_Hz": np.nan, "F0_Std_Hz": np.nan, "F0_Range_Hz": np.nan})
        except Exception:
            features.update({"F0_Mean_Hz": np.nan, "F0_Min_Hz": np.nan,
                              "F0_Max_Hz": np.nan, "F0_Std_Hz": np.nan, "F0_Range_Hz": np.nan})

    return features


def extract_jitter(audio: np.ndarray, sr: int) -> dict:
    """Extract jitter (local) - cycle-to-cycle F0 variation."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            point_process = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
            jitter_local = call(point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)
            jitter_rap = call(point_process, "Get jitter (rap)", 0.0, 0.0, 0.0001, 0.02, 1.3)
            features["Jitter_Local_%"] = float(jitter_local * 100) if not np.isnan(jitter_local) else np.nan
            features["Jitter_RAP_%"] = float(jitter_rap * 100) if not np.isnan(jitter_rap) else np.nan
        except Exception:
            features["Jitter_Local_%"] = np.nan
            features["Jitter_RAP_%"] = np.nan
    else:
        # Fallback: estimate from zero-crossings
        try:
            f0_arr, voiced_flag, _ = librosa.pyin(audio, fmin=75, fmax=600, sr=sr)
            f0_voiced = f0_arr[voiced_flag & ~np.isnan(f0_arr)]
            if len(f0_voiced) > 10:
                periods = 1.0 / f0_voiced
                diffs = np.abs(np.diff(periods))
                jitter_est = float(np.mean(diffs) / np.mean(periods) * 100)
                features["Jitter_Local_%"] = jitter_est
                features["Jitter_RAP_%"] = np.nan
            else:
                features["Jitter_Local_%"] = np.nan
                features["Jitter_RAP_%"] = np.nan
        except Exception:
            features["Jitter_Local_%"] = np.nan
            features["Jitter_RAP_%"] = np.nan

    return features


def extract_shimmer(audio: np.ndarray, sr: int) -> dict:
    """Extract shimmer (local) - cycle-to-cycle amplitude variation."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            point_process = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
            shimmer_local = call([sound, point_process], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
            shimmer_db = call([sound, point_process], "Get shimmer (local, dB)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
            features["Shimmer_Local_%"] = float(shimmer_local * 100) if not np.isnan(shimmer_local) else np.nan
            features["Shimmer_dB"] = float(shimmer_db) if not np.isnan(shimmer_db) else np.nan
        except Exception:
            features["Shimmer_Local_%"] = np.nan
            features["Shimmer_dB"] = np.nan
    else:
        # Fallback: amplitude envelope variation
        try:
            envelope = np.abs(scipy.signal.hilbert(audio))
            frame_length = int(0.025 * sr)
            hop_length = int(0.010 * sr)
            frame_rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
            if len(frame_rms) > 10:
                diffs = np.abs(np.diff(frame_rms))
                shimmer_est = float(np.mean(diffs) / (np.mean(frame_rms) + 1e-8) * 100)
                features["Shimmer_Local_%"] = shimmer_est
                features["Shimmer_dB"] = np.nan
            else:
                features["Shimmer_Local_%"] = np.nan
                features["Shimmer_dB"] = np.nan
        except Exception:
            features["Shimmer_Local_%"] = np.nan
            features["Shimmer_dB"] = np.nan

    return features


def extract_hnr(audio: np.ndarray, sr: int) -> dict:
    """Extract Harmonics-to-Noise Ratio (HNR)."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
            hnr = call(harmonicity, "Get mean", 0, 0)
            features["HNR_dB"] = float(hnr) if not np.isnan(hnr) else np.nan
        except Exception:
            features["HNR_dB"] = np.nan
    else:
        # Fallback: autocorrelation-based HNR estimate
        try:
            frame_length = int(0.04 * sr)
            hop_length = int(0.01 * sr)
            hnr_list = []
            for start in range(0, len(audio) - frame_length, hop_length):
                frame = audio[start:start + frame_length]
                autocorr = np.correlate(frame, frame, mode='full')
                autocorr = autocorr[len(autocorr)//2:]
                # Peak beyond lag 0
                min_lag = int(sr / 600)
                max_lag = int(sr / 75)
                if max_lag < len(autocorr):
                    lag_range = autocorr[min_lag:max_lag]
                    peak = np.max(lag_range)
                    peak_idx = np.argmax(lag_range)
                    r0 = autocorr[0]
                    if r0 > 0 and peak > 0:
                        hnr_val = 10 * np.log10(peak / max(r0 - peak, 1e-8))
                        hnr_list.append(hnr_val)
            features["HNR_dB"] = float(np.mean(hnr_list)) if hnr_list else np.nan
        except Exception:
            features["HNR_dB"] = np.nan

    return features


def extract_cpp(audio: np.ndarray, sr: int) -> dict:
    """Extract Cepstral Peak Prominence (CPP)."""
    features = {}
    try:
        frame_length = int(0.04 * sr)
        hop_length = int(0.01 * sr)
        cpp_values = []

        for start in range(0, len(audio) - frame_length, hop_length):
            frame = audio[start:start + frame_length]
            if np.max(np.abs(frame)) < 0.001:
                continue

            # Compute cepstrum
            spectrum = np.fft.rfft(frame * np.hanning(len(frame)))
            log_spectrum = np.log(np.abs(spectrum) ** 2 + 1e-8)
            cepstrum = np.fft.irfft(log_spectrum).real

            # Search for peak in quefrency range [1/600, 1/75] sec
            min_q = int(sr / 600)
            max_q = int(sr / 75)

            if max_q < len(cepstrum):
                peak_region = cepstrum[min_q:max_q]
                peak_val = np.max(peak_region)
                # Compute regression line to subtract
                x = np.arange(min_q, max_q)
                slope, intercept, _, _, _ = scipy.stats.linregress(x, cepstrum[min_q:max_q])
                regression = slope * x + intercept
                cpp = peak_val - np.mean(regression)
                cpp_values.append(cpp)

        features["CPP_dB"] = float(np.mean(cpp_values)) if cpp_values else np.nan
    except Exception:
        features["CPP_dB"] = np.nan

    return features


def extract_formants(audio: np.ndarray, sr: int) -> dict:
    """Extract formant frequencies F1, F2, F3."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            formants = call(sound, "To Formant (burg)", 0.0, 5, 5500, 0.025, 50)
            f1 = call(formants, "Get mean", 1, 0, 0, "hertz")
            f2 = call(formants, "Get mean", 2, 0, 0, "hertz")
            f3 = call(formants, "Get mean", 3, 0, 0, "hertz")
            features["F1_Hz"] = float(f1) if not np.isnan(f1) else np.nan
            features["F2_Hz"] = float(f2) if not np.isnan(f2) else np.nan
            features["F3_Hz"] = float(f3) if not np.isnan(f3) else np.nan
        except Exception:
            features["F1_Hz"] = np.nan
            features["F2_Hz"] = np.nan
            features["F3_Hz"] = np.nan
    else:
        # Fallback: LPC-based formant estimation
        try:
            pre_emp = librosa.effects.preemphasis(audio)
            frame_length = int(0.025 * sr)
            center = len(audio) // 2
            frame = pre_emp[max(0, center - frame_length//2):center + frame_length//2]
            frame *= np.hamming(len(frame))

            order = int(sr / 1000) + 4  # rule of thumb: sr_kHz + 4
            lpc_coeffs = librosa.lpc(frame, order=order)
            roots = np.roots(lpc_coeffs)
            roots_above = roots[np.imag(roots) >= 0]
            angles = np.angle(roots_above)
            freqs = sorted(angles * (sr / (2 * np.pi)))
            freqs = [f for f in freqs if 200 < f < 5000]

            features["F1_Hz"] = float(freqs[0]) if len(freqs) > 0 else np.nan
            features["F2_Hz"] = float(freqs[1]) if len(freqs) > 1 else np.nan
            features["F3_Hz"] = float(freqs[2]) if len(freqs) > 2 else np.nan
        except Exception:
            features["F1_Hz"] = np.nan
            features["F2_Hz"] = np.nan
            features["F3_Hz"] = np.nan

    return features


def extract_intensity(audio: np.ndarray, sr: int) -> dict:
    """Extract intensity (mean dB)."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            intensity = call(sound, "To Intensity", 100.0, 0.0, "yes")
            mean_intensity = call(intensity, "Get mean", 0, 0, "dB")
            features["Intensity_Mean_dB"] = float(mean_intensity) if not np.isnan(mean_intensity) else np.nan
        except Exception:
            features["Intensity_Mean_dB"] = np.nan
    else:
        rms = np.sqrt(np.mean(audio ** 2))
        features["Intensity_Mean_dB"] = float(20 * np.log10(rms + 1e-8) + 94)  # SPL ref

    return features


def extract_voice_breaks(audio: np.ndarray, sr: int) -> dict:
    """Count voice breaks (gaps in voiced regions)."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            pitch = call(sound, "To Pitch", 0.0, 75.0, 600.0)
            point_process = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
            voice_report = call([sound, pitch, point_process], "Voice report", 0.0, 0.0, 75.0, 600.0, 1.3, 1.6, 0.03, 0.45)
            # Parse voice breaks from report
            breaks = 0
            for line in voice_report.split('\n'):
                if 'Voice breaks' in line and ':' in line:
                    try:
                        breaks = int(line.split(':')[-1].strip().split()[0])
                    except Exception:
                        pass
            features["Voice_Breaks_Count"] = breaks
        except Exception:
            features["Voice_Breaks_Count"] = np.nan
    else:
        # Fallback: count voiced/unvoiced transitions
        try:
            f0_arr, voiced_flag, _ = librosa.pyin(audio, fmin=75, fmax=600, sr=sr)
            if voiced_flag is not None:
                transitions = np.sum(np.diff(voiced_flag.astype(int)) < 0)
                features["Voice_Breaks_Count"] = int(transitions)
            else:
                features["Voice_Breaks_Count"] = np.nan
        except Exception:
            features["Voice_Breaks_Count"] = np.nan

    return features


def extract_duration(audio: np.ndarray, sr: int) -> dict:
    """Extract duration of audio."""
    duration = len(audio) / sr
    return {"Duration_sec": float(duration)}


# ─────────────────────────────────────────────
# DDK FEATURES
# ─────────────────────────────────────────────

def extract_ddk_features(audio: np.ndarray, sr: int) -> dict:
    """Extract DDK (diadochokinesis) features."""
    features = {}

    try:
        # Amplitude envelope
        envelope = np.abs(scipy.signal.hilbert(audio))
        # Smooth envelope
        window = int(0.01 * sr)  # 10ms window
        kernel = np.ones(window) / window
        env_smooth = np.convolve(envelope, kernel, mode='same')

        # Adaptive threshold for peak detection
        threshold = np.mean(env_smooth) + 0.5 * np.std(env_smooth)
        min_distance = int(0.08 * sr)  # at least 80ms between peaks

        # Find peaks (syllable nuclei)
        peaks, peak_props = scipy.signal.find_peaks(
            env_smooth,
            height=threshold,
            distance=min_distance,
            prominence=np.std(env_smooth) * 0.3
        )

        duration = len(audio) / sr

        if len(peaks) >= 2:
            # Syllable rate
            syllable_rate = len(peaks) / duration
            features["DDK_Syllable_Rate_per_sec"] = float(syllable_rate)

            # Inter-peak intervals
            intervals = np.diff(peaks) / sr
            features["DDK_Interval_Mean_sec"] = float(np.mean(intervals))
            features["DDK_Interval_Std_sec"] = float(np.std(intervals))

            # Rhythm regularity (coefficient of variation of intervals)
            cv = float(np.std(intervals) / (np.mean(intervals) + 1e-8))
            features["DDK_Rhythm_CV"] = cv
            features["DDK_Rhythm_Regularity"] = float(1.0 - min(cv, 1.0))

            # Pause detection (gaps between peaks where envelope is low)
            pause_threshold = np.mean(env_smooth) * 0.3
            pause_count = 0
            for i in range(len(peaks) - 1):
                segment = env_smooth[peaks[i]:peaks[i+1]]
                if np.any(segment < pause_threshold):
                    pause_count += 1
            features["DDK_Pause_Count"] = int(pause_count)

            # Peak amplitude stats
            peak_amplitudes = env_smooth[peaks]
            features["DDK_Peak_Amplitude_Mean"] = float(np.mean(peak_amplitudes))
            features["DDK_Peak_Amplitude_Std"] = float(np.std(peak_amplitudes))
            features["DDK_Peak_Count"] = int(len(peaks))

        else:
            features["DDK_Syllable_Rate_per_sec"] = np.nan
            features["DDK_Interval_Mean_sec"] = np.nan
            features["DDK_Interval_Std_sec"] = np.nan
            features["DDK_Rhythm_CV"] = np.nan
            features["DDK_Rhythm_Regularity"] = np.nan
            features["DDK_Pause_Count"] = np.nan
            features["DDK_Peak_Amplitude_Mean"] = np.nan
            features["DDK_Peak_Amplitude_Std"] = np.nan
            features["DDK_Peak_Count"] = int(len(peaks))

    except Exception:
        for k in ["DDK_Syllable_Rate_per_sec", "DDK_Interval_Mean_sec", "DDK_Interval_Std_sec",
                  "DDK_Rhythm_CV", "DDK_Rhythm_Regularity", "DDK_Pause_Count",
                  "DDK_Peak_Amplitude_Mean", "DDK_Peak_Amplitude_Std", "DDK_Peak_Count"]:
            features[k] = np.nan

    return features


# ─────────────────────────────────────────────
# GENERAL ACOUSTIC FEATURES
# ─────────────────────────────────────────────

def extract_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 13) -> dict:
    """Extract 13 MFCC mean values."""
    features = {}
    try:
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc,
                                     n_fft=2048, hop_length=512, n_mels=40)
        mfcc_means = np.mean(mfcc, axis=1)
        for i, val in enumerate(mfcc_means, 1):
            features[f"MFCC_{i:02d}"] = float(val)
    except Exception:
        for i in range(1, n_mfcc + 1):
            features[f"MFCC_{i:02d}"] = np.nan
    return features


def extract_zcr(audio: np.ndarray, sr: int) -> dict:
    """Extract Zero Crossing Rate."""
    features = {}
    try:
        zcr = librosa.feature.zero_crossing_rate(audio, frame_length=2048, hop_length=512)
        features["ZCR_Mean"] = float(np.mean(zcr))
        features["ZCR_Std"] = float(np.std(zcr))
    except Exception:
        features["ZCR_Mean"] = np.nan
        features["ZCR_Std"] = np.nan
    return features


def extract_spectral_centroid(audio: np.ndarray, sr: int) -> dict:
    """Extract spectral centroid."""
    features = {}
    try:
        cent = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=2048, hop_length=512)
        features["Spectral_Centroid_Mean_Hz"] = float(np.mean(cent))
        features["Spectral_Centroid_Std_Hz"] = float(np.std(cent))

        bw = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        features["Spectral_Bandwidth_Mean_Hz"] = float(np.mean(bw))

        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85)
        features["Spectral_Rolloff_85pct_Hz"] = float(np.mean(rolloff))
    except Exception:
        for k in ["Spectral_Centroid_Mean_Hz", "Spectral_Centroid_Std_Hz",
                  "Spectral_Bandwidth_Mean_Hz", "Spectral_Rolloff_85pct_Hz"]:
            features[k] = np.nan
    return features


def extract_rms_energy(audio: np.ndarray, sr: int) -> dict:
    """Extract RMS energy."""
    features = {}
    try:
        rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
        features["RMS_Energy_Mean"] = float(np.mean(rms))
        features["RMS_Energy_Std"] = float(np.std(rms))
        features["RMS_Energy_Max"] = float(np.max(rms))
    except Exception:
        features["RMS_Energy_Mean"] = np.nan
        features["RMS_Energy_Std"] = np.nan
        features["RMS_Energy_Max"] = np.nan
    return features


# ─────────────────────────────────────────────
# MAIN EXTRACTION PIPELINES
# ─────────────────────────────────────────────

def extract_sustained_vowel_features(audio: np.ndarray, sr: int) -> dict:
    """Full feature extraction for sustained vowel ('aaah') task."""
    features = {}
    features.update(extract_duration(audio, sr))
    features.update(extract_f0_features(audio, sr))
    features.update(extract_jitter(audio, sr))
    features.update(extract_shimmer(audio, sr))
    features.update(extract_hnr(audio, sr))
    features.update(extract_cpp(audio, sr))
    features.update(extract_formants(audio, sr))
    features.update(extract_intensity(audio, sr))
    features.update(extract_voice_breaks(audio, sr))
    features.update(extract_mfcc(audio, sr))
    features.update(extract_zcr(audio, sr))
    features.update(extract_spectral_centroid(audio, sr))
    features.update(extract_rms_energy(audio, sr))
    return features


def extract_ddk_full_features(audio: np.ndarray, sr: int) -> dict:
    """Full feature extraction for DDK ('pa-ta-ka') task."""
    features = {}
    features.update(extract_duration(audio, sr))
    features.update(extract_ddk_features(audio, sr))
    features.update(extract_f0_features(audio, sr))
    features.update(extract_intensity(audio, sr))
    features.update(extract_mfcc(audio, sr))
    features.update(extract_zcr(audio, sr))
    features.update(extract_spectral_centroid(audio, sr))
    features.update(extract_rms_energy(audio, sr))
    return features


def get_feature_groups(test_type: str) -> dict:
    """Return feature groupings for display."""
    if test_type == "sustained_vowel":
        return {
            "Temporal": ["Duration_sec"],
            "Fundamental Frequency (F0)": ["F0_Mean_Hz", "F0_Min_Hz", "F0_Max_Hz", "F0_Std_Hz", "F0_Range_Hz"],
            "Perturbation": ["Jitter_Local_%", "Jitter_RAP_%", "Shimmer_Local_%", "Shimmer_dB"],
            "Voice Quality": ["HNR_dB", "CPP_dB", "Voice_Breaks_Count"],
            "Resonance (Formants)": ["F1_Hz", "F2_Hz", "F3_Hz"],
            "Intensity": ["Intensity_Mean_dB"],
            "MFCCs": [f"MFCC_{i:02d}" for i in range(1, 14)],
            "Spectral": ["ZCR_Mean", "ZCR_Std", "Spectral_Centroid_Mean_Hz",
                         "Spectral_Centroid_Std_Hz", "Spectral_Bandwidth_Mean_Hz",
                         "Spectral_Rolloff_85pct_Hz"],
            "Energy": ["RMS_Energy_Mean", "RMS_Energy_Std", "RMS_Energy_Max"],
        }
    else:
        return {
            "Temporal": ["Duration_sec"],
            "DDK Metrics": ["DDK_Syllable_Rate_per_sec", "DDK_Interval_Mean_sec",
                            "DDK_Interval_Std_sec", "DDK_Rhythm_CV",
                            "DDK_Rhythm_Regularity", "DDK_Pause_Count",
                            "DDK_Peak_Count"],
            "DDK Amplitude": ["DDK_Peak_Amplitude_Mean", "DDK_Peak_Amplitude_Std"],
            "Fundamental Frequency (F0)": ["F0_Mean_Hz", "F0_Min_Hz", "F0_Max_Hz", "F0_Std_Hz", "F0_Range_Hz"],
            "Intensity": ["Intensity_Mean_dB"],
            "MFCCs": [f"MFCC_{i:02d}" for i in range(1, 14)],
            "Spectral": ["ZCR_Mean", "ZCR_Std", "Spectral_Centroid_Mean_Hz",
                         "Spectral_Centroid_Std_Hz", "Spectral_Bandwidth_Mean_Hz",
                         "Spectral_Rolloff_85pct_Hz"],
            "Energy": ["RMS_Energy_Mean", "RMS_Energy_Std", "RMS_Energy_Max"],
        }