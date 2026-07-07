"""data.py - real and synthetic health series for PrinterHealth."""
from __future__ import annotations
import numpy as np
from pathlib import Path


def fetch_ambient_temp():
    """Load ambient temperature sensor data from Numenta Anomaly Benchmark (NAB).

    Real hourly temperature readings from a facility monitoring system that
    experienced a documented system failure event.  The gradual thermal drift
    followed by an abrupt spike mirrors the degradation signature of print-head
    overheating in high-throughput printers.

    Reference: Ahmad et al. (2017) 'Unsupervised Real-Time Anomaly Detection
    for Streaming Data', Neurocomputing 262:134–147.
    NAB GitHub: github.com/numenta/NAB.
    """
    import pandas as pd
    url = ("https://raw.githubusercontent.com/numenta/NAB/master/"
           "data/realKnownCause/ambient_temperature_system_failure.csv")
    df = pd.read_csv(url)
    arr = df["value"].astype(float).to_numpy()
    return {
        "series": arr,
        "source": "NAB Ambient Temperature — System Failure Dataset",
        "frequency": "hourly",
        "n_points": len(arr),
    }


def make_synthetic(n=730, seed=42):
    """Synthetic sensor series with trend, seasonality, and noise (fallback)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    s = (20 + 0.02 * t
         + 3 * np.sin(2 * np.pi * t / 7)
         + 6 * np.sin(2 * np.pi * t / 365)
         + rng.normal(0, 1, n))
    return {"series": s, "source": "Synthetic"}


def load_real(csv_name, value_col, date_col=None):
    csv_path = Path("data/raw") / csv_name
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")
    import pandas as pd
    df = pd.read_csv(csv_path)
    if date_col:
        df = df.sort_values(date_col)
    arr = df[value_col].astype(float).to_numpy()
    if np.isnan(arr).any():
        arr = np.nan_to_num(arr, nan=float(np.nanmean(arr)))
    return {"series": arr}
