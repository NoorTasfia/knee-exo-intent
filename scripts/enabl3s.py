"""Shared helpers for loading ENABL3S (Hu, Rouse & Hargrove 2018)."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "enabl3s"
FS = 1000  # Hz, processed data (a level-walking stride is ~1400 samples)

MODES = {0: "Sit", 1: "LW", 2: "RA", 3: "RD", 4: "SA", 5: "SD", 6: "Stand"}
MODE_NAMES = {0: "Sitting", 1: "Level walking", 2: "Ramp ascent", 3: "Ramp descent",
              4: "Stair ascent", 5: "Stair descent", 6: "Standing"}


def subjects():
    """Subject IDs that are downloaded and extracted."""
    return sorted(p.name for p in DATA_DIR.glob("AB*") if p.is_dir())


def load_circuit(subject, circuit):
    """One post-processed circuit trial (all channels, Mode and gait-event columns)."""
    return pd.read_csv(DATA_DIR / subject / "Processed" / f"{subject}_Circuit_{circuit:03d}_post.csv")


def circuits(subject):
    return sorted(int(p.stem.split("_")[2]) for p in (DATA_DIR / subject / "Processed").glob("*_post.csv"))


def gait_events(df, side="Right", event="Heel_Contact"):
    """Sample indices of one gait event and their 4-digit triggers."""
    idx = df[f"{side}_{event}"].dropna().astype(int).to_numpy()
    trig = df[f"{side}_{event}_Trigger"].dropna().astype(int).to_numpy()
    return idx, trig


def decode_trigger(trigger):
    """Trigger digits: [current mode][current phase][next mode][next phase]."""
    trigger = np.asarray(trigger)
    return trigger // 1000, trigger // 10 % 10


def load_features(subject, window_ms=300):
    """Pre-computed features at every gait event.

    Returns X (DataFrame), next-mode labels y, current-mode labels, leg phase.
    """
    f = pd.read_csv(DATA_DIR / subject / "Features" / f"{subject}_Features_{window_ms}.csv")
    current, nxt = decode_trigger(f["Trigger"].astype(int))
    X = f.drop(columns=["Leg Phase", "Trigger"])
    return X, nxt, current, f["Leg Phase"].to_numpy()
