import os
import csv
import json
import pandas as pd
import numpy as np
from datetime import datetime

DATA_DIR = "data"
MASTER_LOG = os.path.join(DATA_DIR, "master_log.csv")
MASTER_LOG_COLUMNS = [
    "session_id", "patient_name", "clinician_name",
    "timestamp", "test_type", "audio_file", "features_file", "duration_sec"
]


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(MASTER_LOG):
        df = pd.DataFrame(columns=MASTER_LOG_COLUMNS)
        df.to_csv(MASTER_LOG, index=False)


def save_features(features: dict, session_id: str, test_type: str) -> str:
    """Save features dictionary to CSV and return filepath."""
    ensure_data_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_session = session_id.replace(":", "-").replace("/", "-")
    filename = f"{safe_session}_{test_type}_features_{timestamp}.csv"
    filepath = os.path.join(DATA_DIR, filename)

    # Convert NaN to empty string for CSV
    clean_features = {}
    for k, v in features.items():
        if isinstance(v, float) and np.isnan(v):
            clean_features[k] = ""
        else:
            clean_features[k] = v

    df = pd.DataFrame([clean_features])
    df.to_csv(filepath, index=False)
    return filepath


def log_session(session_id: str, patient_name: str, clinician_name: str,
                test_type: str, audio_file: str, features_file: str,
                duration_sec: float):
    """Append session record to master log CSV."""
    ensure_data_dir()
    timestamp = datetime.now().isoformat()

    row = {
        "session_id": session_id,
        "patient_name": patient_name,
        "clinician_name": clinician_name,
        "timestamp": timestamp,
        "test_type": test_type,
        "audio_file": audio_file,
        "features_file": features_file,
        "duration_sec": round(duration_sec, 3)
    }

    file_exists = os.path.exists(MASTER_LOG)
    with open(MASTER_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_LOG_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_master_log() -> pd.DataFrame:
    """Load and return master log as DataFrame."""
    ensure_data_dir()
    if not os.path.exists(MASTER_LOG):
        return pd.DataFrame(columns=MASTER_LOG_COLUMNS)
    try:
        df = pd.read_csv(MASTER_LOG)
        if df.empty:
            return pd.DataFrame(columns=MASTER_LOG_COLUMNS)
        # Parse timestamp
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
        df = pd.read_csv(filepath)
        return df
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
    for feature_name, value in features.items():
        if isinstance(value, float):
            if np.isnan(value):
                formatted = "N/A"
            elif abs(value) > 1000:
                formatted = f"{value:,.1f}"
            elif abs(value) < 0.001 and value != 0:
                formatted = f"{value:.4e}"
            else:
                formatted = f"{value:.4f}"
        elif isinstance(value, int):
            formatted = str(value)
        elif value == "" or value is None:
            formatted = "N/A"
        else:
            formatted = str(value)

        rows.append({
            "Feature": feature_name,
            "Value": formatted
        })

    return pd.DataFrame(rows)


def export_session_csv(session_id: str, patient_name: str, clinician_name: str,
                       test_type: str, features: dict) -> str:
    """Build a complete export CSV string with metadata."""
    lines = []
    lines.append("# Arc AI Labs Private Limited - Voice Vitals Analyzer")
    lines.append(f"# Export Date: {datetime.now().isoformat()}")
    lines.append(f"# Session ID: {session_id}")
    lines.append(f"# Patient Name: {patient_name}")
    lines.append(f"# Clinician Name: {clinician_name}")
    lines.append(f"# Test Type: {test_type}")
    lines.append("# DISCLAIMER: Research tool only. Not for clinical diagnosis.")
    lines.append("")
    lines.append("Feature,Value")
    for k, v in features.items():
        if isinstance(v, float) and np.isnan(v):
            lines.append(f"{k},N/A")
        else:
            lines.append(f"{k},{v}")
    return "\n".join(lines)