"""Step 6: mode-switching knee exoskeleton in MuJoCo.

Model: a planar leg on a test bench. The thigh is fixed (hip 1 m above the floor), the shank + foot swing about a
hinge knee driven by the exoskeleton motor. The user's leg is assumed passive (e.g. weak quadriceps), so the
exoskeleton alone must produce the knee motion of the mode the user is in.

Controller (one impedance law per mode, plus inverse-dynamics feedforward of the shank):
    tau = tau_ff(q_ref, dq_ref, ddq_ref) + K_m (q_ref,m(phase) - q) + D_m (dq_ref,m(phase) - dq)
The reference q_ref,m is the knee angle averaged over gait cycles of the dataset itself (Step 2 figure).
Mode references start at different angles (stair ascent lands with the knee ~60 deg flexed), so after every
switch the reference is blended from where the previous one ended over the first 25 % of the stride.
The mode m is chosen once per stride at heel contact, either from the true label (oracle), from the
classifier (predicted), or always level walking (fixed controller). Tracking error is measured against the
TRUE mode's reference, i.e. what the user actually needed.
"""
import numpy as np
import mujoco

import enabl3s as E

CACHE = E.DATA_DIR.parent / "cache" / "knee_reference.npz"
WALK_MODES = (1, 2, 3, 4, 5)
# Stiffness [Nm/rad] and damping [Nms/rad] per mode: stairs need more support than level walking
GAINS = {1: (120, 4), 2: (150, 5), 3: (150, 5), 4: (200, 6), 5: (200, 6), 6: (150, 5)}
TORQUE_LIMIT = 60.0  # Nm, typical for a portable knee exo

MJCF = f"""
<mujoco model="knee_exo_bench">
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 -2 2" dir="0 1 -1"/>
    <geom type="plane" size="1 1 0.1" rgba=".9 .9 .9 1"/>
    <body name="thigh" pos="0 0 1">
      <geom type="capsule" fromto="0 0 0 0 0 -0.45" size="0.06" rgba=".7 .5 .4 1"/>
      <body name="shank" pos="0 0 -0.45">
        <joint name="knee" type="hinge" axis="0 1 0" range="-5 120" limited="true" damping="0.5" armature="0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.43" size="0.045" mass="3.5" rgba=".7 .5 .4 1"/>
        <geom type="box" pos="0.05 0 -0.46" size="0.11 0.04 0.03" mass="1.0" rgba=".3 .3 .3 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="exo" joint="knee" gear="1" ctrllimited="true" ctrlrange="-{TORQUE_LIMIT} {TORQUE_LIMIT}"/>
  </actuator>
</mujoco>
"""


def knee_reference(subjects=None, n=101):
    """Mean right-knee flexion angle [deg, flexion positive] over the gait cycle (heel contact to heel contact)
    per walking mode, from steady strides of all subjects; plus the mean stride time per mode. Cached."""
    if CACHE.exists():
        d = np.load(CACHE)
        return {m: d[f"q{m}"] for m in WALK_MODES}, {m: float(d[f"T{m}"]) for m in WALK_MODES}
    strides, times = {m: [] for m in WALK_MODES}, {m: [] for m in WALK_MODES}
    for s in subjects or E.subjects():
        for c in E.circuits(s):
            df = E.load_circuit(s, c)
            knee = -df["Right_Knee"].to_numpy()  # dataset: flexion negative
            idx, trig = E.gait_events(df, "Right", "Heel_Contact")
            cur, nxt = E.decode_trigger(trig)
            for i in range(len(idx) - 1):
                if cur[i] == nxt[i] == cur[i + 1] and nxt[i] in strides and 600 < idx[i + 1] - idx[i] < 2500:
                    k = knee[idx[i]:idx[i + 1]]
                    strides[nxt[i]].append(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(k)), k))
                    times[nxt[i]].append((idx[i + 1] - idx[i]) / E.FS)
    ref = {m: np.mean(strides[m], 0) for m in WALK_MODES}
    T = {m: float(np.mean(times[m])) for m in WALK_MODES}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **{f"q{m}": ref[m] for m in WALK_MODES}, **{f"T{m}": T[m] for m in WALK_MODES})
    return ref, T


class KneeExo:
    def __init__(self, ref, T):
        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data = mujoco.MjData(self.model)
        self.ref, self.T = ref, T
        self.dt = self.model.opt.timestep

        self.inv = mujoco.MjData(self.model)  # scratch data for inverse dynamics
        # per mode: phase grid, angle and its derivatives w.r.t. phase (divide by stride time for time derivatives)
        self.table = {}
        for m, q in ref.items():
            x = np.linspace(0, 1, len(q))
            dq = np.gradient(q, x)
            self.table[m] = (x, *np.deg2rad([q, dq, np.gradient(dq, x)]))

    def reference(self, mode, phase, stride_time):
        """Desired angle, velocity, acceleration [rad, rad/s, rad/s^2] at gait phase(s) in [0, 1].
        Standing (or any non-walking mode): knee held almost straight."""
        phase = np.asarray(phase, dtype=float)
        if mode not in self.ref:
            return np.full_like(phase, np.deg2rad(5.0)), np.zeros_like(phase), np.zeros_like(phase)
        x, q, dq, ddq = self.table[mode]
        return np.interp(phase, x, q), np.interp(phase, x, dq) / stride_time, np.interp(phase, x, ddq) / stride_time**2

    def feedforward(self, q, dq, ddq):
        """Torque that makes the shank follow (q, dq, ddq) exactly: inertia + gravity + joint damping."""
        self.inv.qpos[0], self.inv.qvel[0], self.inv.qacc[0] = q, dq, ddq
        mujoco.mj_inverse(self.model, self.inv)
        return self.inv.qfrc_inverse[0]

    def run(self, true_modes, ctrl_modes):
        """Simulate consecutive strides. Each stride lasts the TRUE mode's mean stride time; the controller
        uses ctrl_modes[k] for its reference and gains. Returns a log dict of arrays."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = self.reference(true_modes[0], 0, self.T.get(true_modes[0], 1.2))[0]
        log = {k: [] for k in ("t", "q", "q_true", "q_ctrl", "tau", "stride")}
        end_true = end_ctrl = None  # where each reference ended in the previous stride
        for k, (mt, mc) in enumerate(zip(true_modes, ctrl_modes)):
            Ts = self.T.get(mt, 1.2)
            K, D = GAINS.get(mc, GAINS[1])
            phase = np.arange(int(Ts / self.dt)) * self.dt / Ts
            w, dw, ddw = blend(phase, Ts)
            qr, dqr, ddqr = self.reference(mc, phase, Ts)
            qt = self.reference(mt, phase, Ts)[0]
            if end_true is not None:
                off_true, off_ctrl = end_true - qt[0], end_ctrl - qr[0]
                qr, dqr, ddqr = qr + off_ctrl * w, dqr + off_ctrl * dw, ddqr + off_ctrl * ddw
                qt = qt + off_true * w
            q, tau = np.empty(len(phase)), np.empty(len(phase))
            for i in range(len(phase)):
                q[i], dq = self.data.qpos[0], self.data.qvel[0]
                u = self.feedforward(qr[i], dqr[i], ddqr[i]) + K * (qr[i] - q[i]) + D * (dqr[i] - dq)
                tau[i] = self.data.ctrl[0] = min(max(u, -TORQUE_LIMIT), TORQUE_LIMIT)
                mujoco.mj_step(self.model, self.data)
            t0 = log["t"][-1][-1] + self.dt if log["t"] else 0.0
            log["t"].append(t0 + np.arange(len(phase)) * self.dt); log["q"].append(q); log["tau"].append(tau)
            log["stride"].append(np.full(len(phase), k)); log["q_true"].append(qt); log["q_ctrl"].append(qr)
            end_true, end_ctrl = qt[-1], qr[-1]
        return {k: np.concatenate(v) for k, v in log.items()}

def blend(phase, stride_time, width=0.25):
    """Weight of the previous stride's offset: 1 -> 0 smoothly (smoothstep) over the first `width` of the stride,
    with its first and second time derivatives."""
    s, c = np.minimum(phase / width, 1.0), 1 / (width * stride_time)
    on = phase < width
    return 1 - (3 * s**2 - 2 * s**3), on * -(6 * s - 6 * s**2) * c, on * -(6 - 12 * s) * c**2

def metrics(log):
    """Knee tracking error vs what the user needed (true mode), plus torque effort."""
    err = np.rad2deg(log["q"] - log["q_true"])
    return {"RMSE [deg]": float(np.sqrt(np.mean(err ** 2))),
            "max error [deg]": float(np.abs(err).max()),
            "mean |torque| [Nm]": float(np.abs(log["tau"]).mean()),
            "saturated [%]": float(100 * (np.abs(log["tau"]) >= TORQUE_LIMIT - 1e-6).mean())}
