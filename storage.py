import os
import shutil
import tempfile
import pandas as pd
import numpy as np
from datetime import datetime

DATA_DIR   = "data"
MASTER_LOG = os.path.join(DATA_DIR, "master_log.csv")
MASTER_LOG_COLUMNS = [
    "session_id", "patient_name", "clinician_name",
    "timestamp", "test_type", "audio_file", "features_file", "duration_sec",
]


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(MASTER_LOG):
        pd.DataFrame(columns=MASTER_LOG_COLUMNS).to_csv(MASTER_LOG, index=False)


def save_features(features: dict, session_id: str, test_type: str) -> str:
    """Save features dictionary to CSV and return filepath."""
    ensure_data_dir()
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_session = session_id.replace(":", "-").replace("/", "-")
    filename     = f"{safe_session}_{test_type}_features_{timestamp}.csv"
    filepath     = os.path.join(DATA_DIR, filename)

    clean = {
        k: ("" if isinstance(v, float) and np.isnan(v) else v)
        for k, v in features.items()
    }
    pd.DataFrame([clean]).to_csv(filepath, index=False)
    return filepath


def log_session(session_id: str, patient_name: str, clinician_name: str,
                test_type: str, audio_file: str, features_file: str,
                duration_sec: float) -> None:
    """
    Append a session record to master_log.csv using an atomic read-modify-write.

    Why atomic?
    -----------
    The old code opened the file in "append" mode and wrote directly.
    If the process crashed mid-write the CSV could be left with a
    partial row, corrupting every subsequent pandas.read_csv() call and
    making the entire history unreadable.

    This implementation:
      1. Reads the existing log (or starts fresh if absent/corrupt).
      2. Appends the new row in memory.
      3. Writes to a temporary file in the same directory.
      4. Atomically replaces the old log with the temp file (os.replace).
    Steps 3-4 are atomic on all major OS / filesystems: readers always
    see either the old complete file or the new complete file, never a
    partial write.
    """
    ensure_data_dir()

    new_row = pd.DataFrame([{
        "session_id":    session_id,
        "patient_name":  patient_name,
        "clinician_name": clinician_name,
        "timestamp":     datetime.now().isoformat(),
        "test_type":     test_type,
        "audio_file":    audio_file,
        "features_file": features_file,
        "duration_sec":  round(duration_sec, 3),
    }])

    # 1. Load existing log (tolerate corruption gracefully)
    if os.path.exists(MASTER_LOG):
        try:
            existing = pd.read_csv(MASTER_LOG)
            # Ensure all expected columns are present
            for col in MASTER_LOG_COLUMNS:
                if col not in existing.columns:
                    existing[col] = ""
        except Exception:
            existing = pd.DataFrame(columns=MASTER_LOG_COLUMNS)
    else:
        existing = pd.DataFrame(columns=MASTER_LOG_COLUMNS)

    # 2. Append in memory
    combined = pd.concat([existing, new_row], ignore_index=True)[MASTER_LOG_COLUMNS]

    # 3. Write to a temp file in the same directory (same filesystem = atomic rename)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=DATA_DIR, suffix=".csv.tmp")
    try:
        os.close(tmp_fd)
        combined.to_csv(tmp_path, index=False)
        # 4. Atomic replace
        os.replace(tmp_path, MASTER_LOG)
    except Exception:
        # Clean up temp file if something went wrong
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def load_master_log() -> pd.DataFrame:
    """Load and return master log as DataFrame."""
    ensure_data_dir()
    if not os.path.exists(MASTER_LOG):
        return pd.DataFrame(columns=MASTER_LOG_COLUMNS)
    try:
        df = pd.read_csv(MASTER_LOG)
        if df.empty:
            return pd.DataFrame(columns=MASTER_LOG_COLUMNS)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        return df.sort_values("timestamp", ascending=False).reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=MASTER_LOG_COLUMNS)


def load_features_file(filepath: str) -> pd.DataFrame:
    """Load a features CSV file."""
    if not os.path.exists(filepath):
        return pd.DataFrame()
    try:
        return pd.read_csv(filepath)
    except Exception:
        return pd.DataFrame()


def get_all_patient_names() -> list:
    """Return sorted list of unique patient names from master log."""
    df = load_master_log()
    if df.empty or "patient_name" not in df.columns:
        return []
    return sorted(df["patient_name"].dropna().unique().tolist())


def features_to_display_df(features: dict) -> pd.DataFrame:
    """Convert features dict to a display-friendly DataFrame."""
    rows = []
    for name, value in features.items():
        if isinstance(value, float):
            if np.isnan(value):
                fmt = "N/A"
            elif abs(value) > 1000:
                fmt = f"{value:,.1f}"
            elif abs(value) < 0.001 and value != 0:
                fmt = f"{value:.4e}"
            else:
                fmt = f"{value:.4f}"
        elif isinstance(value, int):
            fmt = str(value)
        elif value == "" or value is None:
            fmt = "N/A"
        else:
            fmt = str(value)
        rows.append({"Feature": name, "Value": fmt})
    return pd.DataFrame(rows)


def export_session_csv(session_id: str, patient_name: str, clinician_name: str,
                       test_type: str, features: dict) -> str:
    """Build a complete export CSV string with metadata."""
    lines = [
        "# Arc AI Labs Private Limited - Voice Vitals Analyzer",
        f"# Export Date: {datetime.now().isoformat()}",
        f"# Session ID: {session_id}",
        f"# Patient Name: {patient_name}",
        f"# Clinician Name: {clinician_name}",
        f"# Test Type: {test_type}",
        "# DISCLAIMER: Research tool only. Not for clinical diagnosis.",
        "",
        "Feature,Value",
    ]
    for k, v in features.items():
        val = "N/A" if (isinstance(v, float) and np.isnan(v)) else v
        lines.append(f"{k},{val}")
    return "\n".join(lines)