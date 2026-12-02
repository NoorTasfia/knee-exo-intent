"""Step 4: cut windows at gait events from Processed/ data and compute hand-crafted features.

Channels are arranged relative to the leg that produced the event (ipsi = that leg, contra = the other),
like the provided feature files, so a right and a left heel contact look alike to the classifier.
"""
import numpy as np

import enabl3s as E

CACHE_DIR = E.DATA_DIR.parent / "cache"
EVENTS = [("Right", "Heel_Contact"), ("Right", "Toe_Off"), ("Left", "Heel_Contact"), ("Left", "Toe_Off")]
EMG = ["TA", "MG", "SOL", "BF", "ST", "VL", "RF"]
IMU = [f"{seg}_{ax}" for seg in ("Shank", "Thigh") for ax in ("Ax", "Ay", "Az", "Gy", "Gz", "Gx")]
GONIO = ["Ankle", "Knee", "Ankle_Velocity", "Knee_Velocity"]
WAIST = [f"Waist_{ax}" for ax in ("Ax", "Ay", "Az", "Gy", "Gz", "Gx")]
BIN = 10  # samples per CNN time step: 1000 Hz -> 100 Hz
EMG_THR = 1e-3  # dead zone for zero crossings / slope sign changes (Hudgins 1993); EMG here is ~1e-2 in amplitude


def channels(side):
    """(column names, sensor group) in a fixed ipsi/contra order for an event on `side`."""
    other = "Left" if side == "Right" else "Right"
    cols, groups = [], []
    for leg, tag in ((side, "Ipsi"), (other, "Contra")):
        for names, group in ((IMU, "IMU"), (GONIO, "Gonio"), (EMG, "EMG")):
            cols += [f"{leg}_{n}" for n in names]
            groups += [group] * len(names)
    return cols + WAIST, groups + ["IMU"] * len(WAIST)


def channel_names():
    cols, groups = channels("Right")
    return [c.replace("Right_", "Ipsi_").replace("Left_", "Contra_") for c in cols], groups


def mech_features(w):
    """w: (channels, samples) -> mean, std, min, max, first, last per channel."""
    return np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1), w[:, 0], w[:, -1]])


def emg_features(w, thr=EMG_THR):
    """Hudgins time-domain set: mean absolute value, waveform length, zero crossings, slope sign changes."""
    mav = np.abs(w).mean(1)
    d = np.diff(w, axis=1)
    wl = np.abs(d).sum(1)
    zc = ((w[:, :-1] * w[:, 1:] < 0) & (np.abs(d) >= thr)).sum(1)
    ssc = ((d[:, :-1] * d[:, 1:] < 0) & ((np.abs(d[:, :-1]) >= thr) | (np.abs(d[:, 1:]) >= thr))).sum(1)
    return np.concatenate([mav, wl, zc, ssc])


def feature_names():
    names, groups = channel_names()
    mech = [n for n, g in zip(names, groups) if g != "EMG"]
    emg = [n for n, g in zip(names, groups) if g == "EMG"]
    return ([f"{n} {s}" for s in ("Mean", "Std", "Min", "Max", "First", "Last") for n in mech]
            + [f"{n} {s}" for s in ("MAV", "WL", "ZC", "SSC") for n in emg])


def downsample(w, is_emg):
    """CNN input: 10-sample bins; mean for mechanical channels, mean absolute value (envelope) for EMG."""
    b = w[:, : w.shape[1] // BIN * BIN].reshape(len(w), -1, BIN)
    return np.where(is_emg[:, None], np.abs(b).mean(2), b.mean(2))


def extract(subject, window_ms=300, delay_ms=0):
    """Windows ending `delay_ms` after every gait event of every circuit.

    Returns dict with feat (N, F), raw (N, channels, window_ms // 10), next and current mode,
    event index into EVENTS, circuit number. Events whose next mode is Sit are dropped, as in the provided features.
    Cached in data/cache/ because parsing 50 CSVs takes a minute.
    """
    cache = CACHE_DIR / f"{subject}_w{window_ms}_d{delay_ms}.npz"
    if cache.exists():
        return dict(np.load(cache))
    out = {k: [] for k in ("feat", "raw", "next", "current", "event", "circuit")}
    for c in E.circuits(subject):
        df = E.load_circuit(subject, c)
        for ev, (side, event) in enumerate(EVENTS):
            cols, groups = channels(side)
            is_emg = np.array([g == "EMG" for g in groups])
            sig = df[cols].to_numpy(np.float32).T
            idx, trig = E.gait_events(df, side, event)
            current, nxt = E.decode_trigger(trig)
            for i, cur, n in zip(idx, current, nxt):
                end = i + delay_ms
                if n == 0 or end - window_ms < 0 or end > sig.shape[1]:
                    continue
                w = sig[:, end - window_ms:end]
                if np.isnan(w).any():
                    continue
                out["feat"].append(np.concatenate([mech_features(w[~is_emg]), emg_features(w[is_emg])]))
                out["raw"].append(downsample(w, is_emg))
                out["next"].append(n); out["current"].append(cur); out["event"].append(ev); out["circuit"].append(c)
    out = {k: np.asarray(v, dtype=np.float32 if k in ("feat", "raw") else np.int16) for k, v in out.items()}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out
