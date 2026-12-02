"""Render the Project D demo video: two real ENABL3S circuits (all six modes), three exo controllers side by side.

    uv run python scripts/make_video.py            # results/exo_demo.mp4 (+ a short results/exo_demo.gif for the README)

Left to right: oracle (true mode), the classifier (leave-one-subject-out random forest, deciding at every right heel
contact) and a fixed level-walking controller. In each panel the brown leg is the simulated leg moved by the exo motor and
the transparent green leg is the knee angle the person actually needed. The strip at the bottom shows the knee angles
over the whole circuit with a moving cursor; grey bands mark strides where the classifier chose the wrong mode.
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier

import enabl3s as E
import exo_sim as X
import features as F
from view_exo import GHOST

ROOT = Path(__file__).resolve().parent.parent
W, PANEL_H, STRIP_H = 1440, 520, 296
PW = W // 3
FPS = 30
NAMES = {0: "Sitting", 1: "Level walking", 2: "Ramp ascent", 3: "Ramp descent", 4: "Stair ascent", 5: "Stair descent",
         6: "Standing"}
CONTROLLERS = [("Oracle", "always the true mode"), ("Classifier", "RF, leave-one-subject-out"),
               ("Fixed", "level walking only")]
COLORS = {"Oracle": "#2a7ab9", "Classifier": "#e08a1e", "Fixed": "#c8372d"}


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), ("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def decisions(subject, circuits):
    """True and RF-predicted next mode at every right heel contact of the given circuits, played one after the other
    (RF trained on the other subjects)."""
    data = {s: F.extract(s) for s in E.subjects()}
    train = [s for s in data if s != subject]
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0).fit(
        np.concatenate([data[s]["feat"] for s in train]), np.concatenate([data[s]["next"] for s in train]))
    d = data[subject]
    true, pred = [], []
    for c in circuits:
        sel = (d["event"] == 0) & (d["circuit"] == c)
        true += d["next"][sel].tolist()
        pred += rf.predict(d["feat"][sel]).tolist()
    return true, pred


def strip_image(logs, true, pred):
    """Bottom strip (knee angle over the circuit) and a function mapping time -> pixel x of the cursor."""
    dpi = 100
    fig, ax = plt.subplots(figsize=(W / dpi, STRIP_H / dpi), dpi=dpi)
    L = logs["Oracle"]
    n_lab = 0
    for k, (t_, p_) in enumerate(zip(true, pred)):
        t = L["t"][L["stride"] == k]
        if t_ != p_:
            ax.axvspan(t[0], t[-1], color="grey", alpha=0.25, lw=0)
        if k == 0 or true[k - 1] != t_:
            ax.text(t[0] + 0.08, 104 if n_lab % 2 == 0 else 93, NAMES[t_], fontsize=8, va="bottom")  # stagger labels
            n_lab += 1
            ax.axvline(t[0], color="k", lw=0.4, alpha=0.4)
    ax.plot(L["t"], np.rad2deg(L["q_true"]), "k--", lw=1.2, label="needed")
    for name in ("Classifier", "Fixed"):
        ax.plot(logs[name]["t"], np.rad2deg(logs[name]["q"]), color=COLORS[name], lw=1.1, label=name)
    ax.set_xlim(L["t"][0], L["t"][-1]); ax.set_ylim(-10, 118)
    ax.set_ylabel("knee [deg]"); ax.set_xlabel("time [s]")
    ax.legend(loc="lower right", fontsize=9, ncol=3, bbox_to_anchor=(1, 1), frameon=False)
    fig.text(0.05, 0.955, "Knee angle over the walk.  Grey = stride where the classifier chose the wrong mode.  "
             "3D view: brown = exo leg, green = angle the person needed.", fontsize=9, va="top")
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.15, top=0.86)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    x0, x1 = ax.get_xlim()
    bb = ax.get_window_extent()
    plt.close(fig)
    y_top, y_bot = STRIP_H - bb.y1, STRIP_H - bb.y0
    return img, (lambda t: bb.x0 + (t - x0) / (x1 - x0) * bb.width), (y_top, y_bot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=None, help="test subject (default: the first one, as in notebook 04)")
    ap.add_argument("--circuits", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--gif-seconds", type=float, default=16)
    a = ap.parse_args()
    subject = a.subject or E.subjects()[0]

    true, pred = decisions(subject, a.circuits)
    print(f"{subject} circuits {a.circuits}: {len(true)} strides, classifier wrong on {sum(t != p for t, p in zip(true, pred))}")
    ref, T = X.knee_reference()
    exo = X.KneeExo(ref, T)
    ctrl = {"Oracle": true, "Classifier": pred, "Fixed": [1] * len(true)}
    logs = {n: exo.run(true, c) for n, c in ctrl.items()}
    rmse = {n: X.metrics(l)["RMSE [deg]"] for n, l in logs.items()}
    print({n: round(v, 2) for n, v in rmse.items()})

    xml = X.MJCF.replace("</worldbody>", GHOST, 1).replace(
        "<option", '<visual><global offwidth="800" offheight="800"/></visual>\n'
        '  <asset><texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".78 .85 .93" width="64" height="64"/>'
        '</asset>\n  <option', 1)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, PANEL_H, PW)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance, cam.lookat[:] = 90, -5, 2.1, (0.08, 0.17, 0.55)

    strip, tx, (y_top, y_bot) = strip_image(logs, true, pred)
    f_title, f_sub, f_txt = font(24, True), font(16), font(18)
    L0 = logs["Oracle"]
    times = np.arange(0, L0["t"][-1], 1 / FPS)
    out = ROOT / "results" / "exo_demo.mp4"
    gif_frames = []
    with imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as vid:
        for t in times:
            i = min(int(round(t / exo.dt)), len(L0["t"]) - 1)
            k = int(L0["stride"][i])
            frame = Image.new("RGB", (W, PANEL_H + STRIP_H), "white")
            for p, (name, sub) in enumerate(CONTROLLERS):
                L = logs[name]
                data.qpos[0], data.qpos[1] = L["q"][i], L["q_true"][i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                panel = Image.fromarray(renderer.render())
                d = ImageDraw.Draw(panel)
                d.rectangle([0, 0, PW, 8], fill=COLORS[name])
                d.text((16, 16), name, font=f_title, fill="black")
                d.text((16, 46), sub, font=f_sub, fill="#444")
                err = np.rad2deg(L["q"][i] - L["q_true"][i])
                wrong = ctrl[name][k] != true[k]
                d.text((16, PANEL_H - 108), f"Person:  {NAMES[true[k]]}", font=f_txt, fill="black")
                d.text((16, PANEL_H - 80), f"Exo uses: {NAMES[ctrl[name][k]]}", font=f_txt,
                       fill="#c8372d" if wrong else "#1d7a35")
                d.text((16, PANEL_H - 52), f"Knee error {err:+5.0f} deg   (circuit RMSE {rmse[name]:.1f} deg)",
                       font=f_txt, fill="black")
                frame.paste(panel, (p * PW, 0))
            s = strip.copy()
            ImageDraw.Draw(s).line([(tx(L0["t"][i]), y_top), (tx(L0["t"][i]), y_bot)], fill="#2a7ab9", width=3)
            frame.paste(s, (0, PANEL_H))
            vid.append_data(np.asarray(frame))
            if t < a.gif_seconds and round(t * FPS) % 4 == 0:  # 7.5 fps, 720 px wide
                gif_frames.append(frame.resize((W // 2, (PANEL_H + STRIP_H) // 2), Image.LANCZOS))
    renderer.close()
    print("written", out, f"({len(times) / FPS:.0f} s)")
    gif = ROOT / "results" / "exo_demo.gif"
    gif_frames[0].save(gif, save_all=True, append_images=gif_frames[1:], duration=133, loop=0, optimize=True)
    print("written", gif, f"({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
