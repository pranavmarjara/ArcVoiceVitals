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

# Sentinel written into every feature dict so downstream consumers
# (CSV exports, history viewer, cross-session comparisons) always know
# which code path produced the numbers.
_BACKEND = "praat" if PARSELMOUTH_AVAILABLE else "librosa_fallback"


# ─────────────────────────────────────────────────────────────────────────────
# PRAAT SOUND HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _get_praat_sound(audio: np.ndarray, sr: int) -> Optional["parselmouth.Sound"]:
    if not PARSELMOUTH_AVAILABLE:
        return None
    try:
        return parselmouth.Sound(audio, sampling_frequency=sr)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL FEATURE EXTRACTORS
# Each function stamps {"extraction_backend": _BACKEND} only at the top-level
# pipeline functions (extract_sustained_vowel_features / extract_ddk_full_features)
# to avoid duplicating the key on every sub-dict merge.
# ─────────────────────────────────────────────────────────────────────────────

def extract_f0_features(audio: np.ndarray, sr: int) -> dict:
    """Extract fundamental frequency (F0) statistics."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            pitch    = call(sound, "To Pitch", 0.0, 75.0, 600.0)
            f0_vals  = pitch.selected_array["frequency"]
            f0_voiced = f0_vals[f0_vals > 0]
            if len(f0_voiced) > 5:
                features["F0_Mean_Hz"]  = float(np.mean(f0_voiced))
                features["F0_Min_Hz"]   = float(np.min(f0_voiced))
                features["F0_Max_Hz"]   = float(np.max(f0_voiced))
                features["F0_Std_Hz"]   = float(np.std(f0_voiced))
                features["F0_Range_Hz"] = float(np.max(f0_voiced) - np.min(f0_voiced))
            else:
                for k in ("F0_Mean_Hz","F0_Min_Hz","F0_Max_Hz","F0_Std_Hz","F0_Range_Hz"):
                    features[k] = np.nan
        except Exception:
            for k in ("F0_Mean_Hz","F0_Min_Hz","F0_Max_Hz","F0_Std_Hz","F0_Range_Hz"):
                features[k] = np.nan
    else:
        # Fallback: pYIN (not Praat autocorrelation — values are NOT interchangeable)
        try:
            f0_arr, voiced_flag, _ = librosa.pyin(
                audio, fmin=75.0, fmax=600.0, sr=sr, frame_length=2048
            )
            f0_voiced = f0_arr[voiced_flag & ~np.isnan(f0_arr)]
            if len(f0_voiced) > 5:
                features["F0_Mean_Hz"]  = float(np.nanmean(f0_voiced))
                features["F0_Min_Hz"]   = float(np.nanmin(f0_voiced))
                features["F0_Max_Hz"]   = float(np.nanmax(f0_voiced))
                features["F0_Std_Hz"]   = float(np.nanstd(f0_voiced))
                features["F0_Range_Hz"] = float(np.nanmax(f0_voiced) - np.nanmin(f0_voiced))
            else:
                for k in ("F0_Mean_Hz","F0_Min_Hz","F0_Max_Hz","F0_Std_Hz","F0_Range_Hz"):
                    features[k] = np.nan
        except Exception:
            for k in ("F0_Mean_Hz","F0_Min_Hz","F0_Max_Hz","F0_Std_Hz","F0_Range_Hz"):
                features[k] = np.nan

    return features


def extract_jitter(audio: np.ndarray, sr: int) -> dict:
    """Extract jitter (local) — cycle-to-cycle F0 variation."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            pp = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
            jl = call(pp, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)
            jr = call(pp, "Get jitter (rap)",   0.0, 0.0, 0.0001, 0.02, 1.3)
            features["Jitter_Local_%"] = float(jl * 100) if not np.isnan(jl) else np.nan
            features["Jitter_RAP_%"]   = float(jr * 100) if not np.isnan(jr) else np.nan
        except Exception:
            features["Jitter_Local_%"] = np.nan
            features["Jitter_RAP_%"]   = np.nan
    else:
        # Fallback: period-difference ratio via pYIN
        # NOTE: this is a coarse approximation, NOT the Praat local jitter formula.
        try:
            f0_arr, voiced_flag, _ = librosa.pyin(audio, fmin=75, fmax=600, sr=sr)
            f0_voiced = f0_arr[voiced_flag & ~np.isnan(f0_arr)]
            if len(f0_voiced) > 10:
                periods   = 1.0 / f0_voiced
                diffs     = np.abs(np.diff(periods))
                jitter_est = float(np.mean(diffs) / np.mean(periods) * 100)
                features["Jitter_Local_%"] = jitter_est
            else:
                features["Jitter_Local_%"] = np.nan
            features["Jitter_RAP_%"] = np.nan   # not computable without Praat
        except Exception:
            features["Jitter_Local_%"] = np.nan
            features["Jitter_RAP_%"]   = np.nan

    return features


def extract_shimmer(audio: np.ndarray, sr: int) -> dict:
    """Extract shimmer (local) — cycle-to-cycle amplitude variation."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            pp  = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
            sl  = call([sound, pp], "Get shimmer (local)",    0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
            sdb = call([sound, pp], "Get shimmer (local, dB)",0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
            features["Shimmer_Local_%"] = float(sl  * 100) if not np.isnan(sl)  else np.nan
            features["Shimmer_dB"]      = float(sdb)       if not np.isnan(sdb) else np.nan
        except Exception:
            features["Shimmer_Local_%"] = np.nan
            features["Shimmer_dB"]      = np.nan
    else:
        # Fallback: frame-RMS amplitude variation
        # NOTE: mathematically different from Praat's peak-amplitude shimmer.
        try:
            fl  = int(0.025 * sr)
            hop = int(0.010 * sr)
            frame_rms = librosa.feature.rms(y=audio, frame_length=fl, hop_length=hop)[0]
            if len(frame_rms) > 10:
                diffs = np.abs(np.diff(frame_rms))
                features["Shimmer_Local_%"] = float(
                    np.mean(diffs) / (np.mean(frame_rms) + 1e-8) * 100
                )
            else:
                features["Shimmer_Local_%"] = np.nan
            features["Shimmer_dB"] = np.nan   # not computable without Praat
        except Exception:
            features["Shimmer_Local_%"] = np.nan
            features["Shimmer_dB"]      = np.nan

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
        # Fallback: autocorrelation-based HNR estimate per frame
        # NOTE: this is an approximation and will differ from Praat cc-HNR.
        try:
            fl  = int(0.04 * sr)
            hop = int(0.01 * sr)
            hnr_list = []
            for start in range(0, len(audio) - fl, hop):
                frame    = audio[start:start + fl]
                autocorr = np.correlate(frame, frame, mode="full")
                autocorr = autocorr[len(autocorr) // 2:]
                min_lag  = int(sr / 600)
                max_lag  = int(sr / 75)
                if max_lag < len(autocorr):
                    lag_range = autocorr[min_lag:max_lag]
                    peak = np.max(lag_range)
                    r0   = autocorr[0]
                    if r0 > 0 and peak > 0:
                        hnr_list.append(10 * np.log10(peak / max(r0 - peak, 1e-8)))
            features["HNR_dB"] = float(np.mean(hnr_list)) if hnr_list else np.nan
        except Exception:
            features["HNR_dB"] = np.nan

    return features


def extract_cpp(audio: np.ndarray, sr: int) -> dict:
    """Extract Cepstral Peak Prominence (CPP)."""
    features = {}
    try:
        fl  = int(0.04 * sr)
        hop = int(0.01 * sr)
        cpp_values = []
        for start in range(0, len(audio) - fl, hop):
            frame = audio[start:start + fl]
            if np.max(np.abs(frame)) < 0.001:
                continue
            spectrum     = np.fft.rfft(frame * np.hanning(len(frame)))
            log_spectrum = np.log(np.abs(spectrum) ** 2 + 1e-8)
            cepstrum     = np.fft.irfft(log_spectrum).real
            min_q = int(sr / 600)
            max_q = int(sr / 75)
            if max_q < len(cepstrum):
                region   = cepstrum[min_q:max_q]
                peak_val = np.max(region)
                x        = np.arange(min_q, max_q)
                slope, intercept, _, _, _ = scipy.stats.linregress(x, cepstrum[min_q:max_q])
                cpp_values.append(peak_val - np.mean(slope * x + intercept))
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
            features["F1_Hz"] = features["F2_Hz"] = features["F3_Hz"] = np.nan
    else:
        # Fallback: LPC root tracking
        # NOTE: LPC formants are not equivalent to Praat Burg formants.
        try:
            pre_emp = librosa.effects.preemphasis(audio)
            fl      = int(0.025 * sr)
            center  = len(audio) // 2
            frame   = pre_emp[max(0, center - fl // 2): center + fl // 2]
            frame  *= np.hamming(len(frame))
            order   = int(sr / 1000) + 4
            coeffs  = librosa.lpc(frame, order=order)
            roots   = np.roots(coeffs)
            roots   = roots[np.imag(roots) >= 0]
            angles  = np.angle(roots)
            freqs   = sorted(angles * (sr / (2 * np.pi)))
            freqs   = [f for f in freqs if 200 < f < 5000]
            features["F1_Hz"] = float(freqs[0]) if len(freqs) > 0 else np.nan
            features["F2_Hz"] = float(freqs[1]) if len(freqs) > 1 else np.nan
            features["F3_Hz"] = float(freqs[2]) if len(freqs) > 2 else np.nan
        except Exception:
            features["F1_Hz"] = features["F2_Hz"] = features["F3_Hz"] = np.nan

    return features


def extract_intensity(audio: np.ndarray, sr: int) -> dict:
    """Extract intensity (mean dB)."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            intensity = call(sound, "To Intensity", 100.0, 0.0, "yes")
            mean_i = call(intensity, "Get mean", 0, 0, "dB")
            features["Intensity_Mean_dB"] = float(mean_i) if not np.isnan(mean_i) else np.nan
        except Exception:
            features["Intensity_Mean_dB"] = np.nan
    else:
        rms = np.sqrt(np.mean(audio ** 2))
        features["Intensity_Mean_dB"] = float(20 * np.log10(rms + 1e-8) + 94)

    return features


def extract_voice_breaks(audio: np.ndarray, sr: int) -> dict:
    """Count voice breaks (gaps in voiced regions)."""
    features = {}
    sound = _get_praat_sound(audio, sr)

    if sound is not None:
        try:
            pitch = call(sound, "To Pitch", 0.0, 75.0, 600.0)
            pp    = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
            report = call(
                [sound, pitch, pp], "Voice report",
                0.0, 0.0, 75.0, 600.0, 1.3, 1.6, 0.03, 0.45
            )
            breaks = 0
            for line in report.split("\n"):
                if "Voice breaks" in line and ":" in line:
                    try:
                        breaks = int(line.split(":")[-1].strip().split()[0])
                    except Exception:
                        pass
            features["Voice_Breaks_Count"] = breaks
        except Exception:
            features["Voice_Breaks_Count"] = np.nan
    else:
        try:
            _, voiced_flag, _ = librosa.pyin(audio, fmin=75, fmax=600, sr=sr)
            if voiced_flag is not None:
                features["Voice_Breaks_Count"] = int(
                    np.sum(np.diff(voiced_flag.astype(int)) < 0)
                )
            else:
                features["Voice_Breaks_Count"] = np.nan
        except Exception:
            features["Voice_Breaks_Count"] = np.nan

    return features


def extract_duration(audio: np.ndarray, sr: int) -> dict:
    return {"Duration_sec": float(len(audio) / sr)}


# ─────────────────────────────────────────────────────────────────────────────
# DDK FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def extract_ddk_features(audio: np.ndarray, sr: int) -> dict:
    """
    Extract DDK (diadochokinesis) features.

    Amplitude normalisation note
    ----------------------------
    Peak amplitudes are measured on the normalised audio (which is what we
    receive here).  They are therefore relative to the session's own peak
    level and CANNOT be compared across sessions as absolute loudness values.
    The field "DDK_Peak_Amplitude_Mean" reflects within-session syllable
    consistency, not absolute SPL.  Cross-session comparisons should rely on
    DDK_Syllable_Rate_per_sec and DDK_Rhythm_Regularity instead.
    """
    features = {}
    try:
        envelope  = np.abs(scipy.signal.hilbert(audio))
        kernel    = np.ones(int(0.01 * sr)) / int(0.01 * sr)
        env_smooth = np.convolve(envelope, kernel, mode="same")

        threshold    = np.mean(env_smooth) + 0.5 * np.std(env_smooth)
        min_distance = int(0.08 * sr)

        peaks, _ = scipy.signal.find_peaks(
            env_smooth,
            height=threshold,
            distance=min_distance,
            prominence=np.std(env_smooth) * 0.3,
        )

        duration = len(audio) / sr

        if len(peaks) >= 2:
            intervals = np.diff(peaks) / sr
            cv        = float(np.std(intervals) / (np.mean(intervals) + 1e-8))

            features["DDK_Syllable_Rate_per_sec"]  = float(len(peaks) / duration)
            features["DDK_Interval_Mean_sec"]       = float(np.mean(intervals))
            features["DDK_Interval_Std_sec"]        = float(np.std(intervals))
            features["DDK_Rhythm_CV"]               = cv
            features["DDK_Rhythm_Regularity"]       = float(1.0 - min(cv, 1.0))

            pause_threshold = np.mean(env_smooth) * 0.3
            pause_count = sum(
                1 for i in range(len(peaks) - 1)
                if np.any(env_smooth[peaks[i]:peaks[i + 1]] < pause_threshold)
            )
            features["DDK_Pause_Count"]            = int(pause_count)
            features["DDK_Peak_Amplitude_Mean"]    = float(np.mean(env_smooth[peaks]))
            features["DDK_Peak_Amplitude_Std"]     = float(np.std(env_smooth[peaks]))
            features["DDK_Peak_Count"]             = int(len(peaks))
        else:
            for k in ("DDK_Syllable_Rate_per_sec","DDK_Interval_Mean_sec",
                      "DDK_Interval_Std_sec","DDK_Rhythm_CV","DDK_Rhythm_Regularity",
                      "DDK_Pause_Count","DDK_Peak_Amplitude_Mean","DDK_Peak_Amplitude_Std"):
                features[k] = np.nan
            features["DDK_Peak_Count"] = int(len(peaks))

    except Exception:
        for k in ("DDK_Syllable_Rate_per_sec","DDK_Interval_Mean_sec",
                  "DDK_Interval_Std_sec","DDK_Rhythm_CV","DDK_Rhythm_Regularity",
                  "DDK_Pause_Count","DDK_Peak_Amplitude_Mean","DDK_Peak_Amplitude_Std",
                  "DDK_Peak_Count"):
            features[k] = np.nan

    return features


# ─────────────────────────────────────────────────────────────────────────────
# GENERAL ACOUSTIC FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def extract_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 13) -> dict:
    features = {}
    try:
        mfcc = librosa.feature.mfcc(
            y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=2048, hop_length=512, n_mels=40
        )
        for i, val in enumerate(np.mean(mfcc, axis=1), 1):
            features[f"MFCC_{i:02d}"] = float(val)
    except Exception:
        for i in range(1, n_mfcc + 1):
            features[f"MFCC_{i:02d}"] = np.nan
    return features


def extract_zcr(audio: np.ndarray, sr: int) -> dict:
    features = {}
    try:
        zcr = librosa.feature.zero_crossing_rate(audio, frame_length=2048, hop_length=512)
        features["ZCR_Mean"] = float(np.mean(zcr))
        features["ZCR_Std"]  = float(np.std(zcr))
    except Exception:
        features["ZCR_Mean"] = features["ZCR_Std"] = np.nan
    return features


def extract_spectral_centroid(audio: np.ndarray, sr: int) -> dict:
    features = {}
    try:
        cent    = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=2048, hop_length=512)
        bw      = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85)
        features["Spectral_Centroid_Mean_Hz"]   = float(np.mean(cent))
        features["Spectral_Centroid_Std_Hz"]    = float(np.std(cent))
        features["Spectral_Bandwidth_Mean_Hz"]  = float(np.mean(bw))
        features["Spectral_Rolloff_85pct_Hz"]   = float(np.mean(rolloff))
    except Exception:
        for k in ("Spectral_Centroid_Mean_Hz","Spectral_Centroid_Std_Hz",
                  "Spectral_Bandwidth_Mean_Hz","Spectral_Rolloff_85pct_Hz"):
            features[k] = np.nan
    return features


def extract_rms_energy(audio: np.ndarray, sr: int) -> dict:
    features = {}
    try:
        rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
        features["RMS_Energy_Mean"] = float(np.mean(rms))
        features["RMS_Energy_Std"]  = float(np.std(rms))
        features["RMS_Energy_Max"]  = float(np.max(rms))
    except Exception:
        features["RMS_Energy_Mean"] = features["RMS_Energy_Std"] = features["RMS_Energy_Max"] = np.nan
    return features


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINES
# ─────────────────────────────────────────────────────────────────────────────

def extract_sustained_vowel_features(audio: np.ndarray, sr: int) -> dict:
    """Full feature extraction for sustained vowel ('aaah') task."""
    features: dict = {}
    features["extraction_backend"] = _BACKEND   # ← always present in CSV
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
    features: dict = {}
    features["extraction_backend"] = _BACKEND   # ← always present in CSV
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
            "Metadata":                   ["extraction_backend"],
            "Temporal":                   ["Duration_sec"],
            "Fundamental Frequency (F0)": ["F0_Mean_Hz","F0_Min_Hz","F0_Max_Hz","F0_Std_Hz","F0_Range_Hz"],
            "Perturbation":               ["Jitter_Local_%","Jitter_RAP_%","Shimmer_Local_%","Shimmer_dB"],
            "Voice Quality":              ["HNR_dB","CPP_dB","Voice_Breaks_Count"],
            "Resonance (Formants)":       ["F1_Hz","F2_Hz","F3_Hz"],
            "Intensity":                  ["Intensity_Mean_dB"],
            "MFCCs":                      [f"MFCC_{i:02d}" for i in range(1, 14)],
            "Spectral":                   ["ZCR_Mean","ZCR_Std","Spectral_Centroid_Mean_Hz",
                                           "Spectral_Centroid_Std_Hz","Spectral_Bandwidth_Mean_Hz",
                                           "Spectral_Rolloff_85pct_Hz"],
            "Energy":                     ["RMS_Energy_Mean","RMS_Energy_Std","RMS_Energy_Max"],
        }
    else:
        return {
            "Metadata":                   ["extraction_backend"],
            "Temporal":                   ["Duration_sec"],
            "DDK Metrics":                ["DDK_Syllable_Rate_per_sec","DDK_Interval_Mean_sec",
                                           "DDK_Interval_Std_sec","DDK_Rhythm_CV",
                                           "DDK_Rhythm_Regularity","DDK_Pause_Count","DDK_Peak_Count"],
            "DDK Amplitude":              ["DDK_Peak_Amplitude_Mean","DDK_Peak_Amplitude_Std"],
            "Fundamental Frequency (F0)": ["F0_Mean_Hz","F0_Min_Hz","F0_Max_Hz","F0_Std_Hz","F0_Range_Hz"],
            "Intensity":                  ["Intensity_Mean_dB"],
            "MFCCs":                      [f"MFCC_{i:02d}" for i in range(1, 14)],
            "Spectral":                   ["ZCR_Mean","ZCR_Std","Spectral_Centroid_Mean_Hz",
                                           "Spectral_Centroid_Std_Hz","Spectral_Bandwidth_Mean_Hz",
                                           "Spectral_Rolloff_85pct_Hz"],
            "Energy":                     ["RMS_Energy_Mean","RMS_Energy_Std","RMS_Energy_Max"],
        }