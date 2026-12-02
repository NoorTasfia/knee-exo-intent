"""Build the Project D report PDF from report_template.md and the CSVs in results/.

    uv run python report/build_report.py

Numbers and tables are filled in from results/*.csv, so after re-running the notebooks (e.g. on all 10 subjects)
this script rebuilds the report with the new numbers. Needs Chrome or Edge for the HTML -> PDF step.
"""
import datetime
import subprocess
import sys
from pathlib import Path
from string import Template

import markdown
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"

BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "google-chrome", "chromium"]

CSS = """
@page { size: A4; margin: 15mm 14mm 16mm 14mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 9.6pt; line-height: 1.32; color: #111;
       column-count: 2; column-gap: 7mm; text-align: justify; hyphens: auto; }
.title { column-span: all; text-align: center; margin-bottom: 8pt; }
h1 { font-size: 16pt; line-height: 1.2; margin: 0 0 6pt; font-weight: normal; }
.author { font-size: 10pt; margin: 0 0 8pt; }
.abstract { text-align: justify; font-size: 9pt; margin: 0 6mm; }
h2 { font-size: 10pt; text-transform: uppercase; letter-spacing: .4pt; text-align: center; margin: 10pt 0 4pt; break-after: avoid; }
h3 { font-size: 9.6pt; font-style: italic; font-weight: normal; margin: 7pt 0 3pt; break-after: avoid; }
p { margin: 0 0 5pt; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 4pt 0 2pt; break-inside: avoid; }
th, td { padding: 1.5pt 3pt; text-align: right; }
th:first-child, td:first-child { text-align: left; }
thead th { border-top: 1pt solid #000; border-bottom: .6pt solid #000; }
tbody tr:last-child td { border-bottom: 1pt solid #000; }
.caption, figcaption { font-size: 8pt; text-align: center; margin: 2pt 0 7pt; }
figure { margin: 4pt 0 6pt; break-inside: avoid; }
figure.wide { column-span: all; }
figure img { width: 100%; }
figure.wide img { width: 88%; display: block; margin: 0 auto; }
.eq { text-align: center; font-style: italic; }
.refs p { font-size: 8pt; padding-left: 14pt; text-indent: -14pt; margin-bottom: 2.5pt; text-align: left; }
ol, ul { margin: 0 0 5pt; padding-left: 14pt; }
"""


def md_table(df, fmt="{:.1f}"):
    head = "| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |"
    rule = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, float) else str(v) for v in r]) + " |"
            for i, r in zip(df.index, df.itertuples(index=False))]
    return "\n".join([head, rule, *rows])


def values():
    v = {"date": datetime.date.today().strftime("%B %Y")}
    ds = pd.read_csv(RES / "dataset.csv")  # written by notebook 03: the subjects these results come from
    v.update(n_subjects=len(ds), n_events=f"{ds['events'].sum():,}", n_train=len(ds) - 1)

    s4 = pd.read_csv(RES / "step4_summary.csv", index_col=0)
    for key, row in {"lda": "LDA (own features)", "rf": "RF (own features)", "prov": "RF (provided features)",
                     "cnn": "1D-CNN (raw windows)", "svm": "SVM (own features)"}.items():
        v[f"{key}_o"], v[f"{key}_t"] = f"{s4.loc[row, 'overall err %']:.1f}", f"{s4.loc[row, 'transition err %']:.1f}"
    ratio = s4["transition err %"] / s4["steady err %"]
    v["ratio_lo"], v["ratio_hi"] = f"{ratio.min():.1f}", f"{ratio.max():.1f}"
    t1 = s4[["overall err %", "steady err %", "transition err %"]].copy()
    t1["range %"] = [f"{a:.1f}–{b:.1f}" for a, b in zip(s4["best subject"], s4["worst subject"])]
    t1.columns = ["Overall", "Steady", "Transition", "Range"]
    t1.index.name = "Model"
    v["table_classifiers"] = md_table(t1)

    ab = pd.read_csv(RES / "step5_sensor_ablation.csv", index_col=[0, 1])
    cell = ab["overall err %"].map("{:.1f}".format) + " / " + ab["transition err %"].map("{:.1f}".format)
    t2 = cell.unstack(0)[["LDA", "RF"]].loc[["IMU only", "EMG only", "Gonio only", "IMU + Gonio", "All"]]
    t2.index = t2.index.str.replace("Gonio", "Goniometer"); t2.index.name = "Sensors"
    v["table_ablation"] = md_table(t2)
    v["ims_o"], v["all_o"], v["emg_o"] = (f"{ab.loc[('RF', k), 'overall err %']:.1f}" for k in ("IMU + Gonio", "All", "EMG only"))

    imp = pd.read_csv(RES / "step4_rf_importance_groups.csv", index_col=0).iloc[:, 0]
    v["emg_imp"] = f"{100 * imp['EMG']:.0f}"

    if (RES / "step5_delay.csv").exists():
        d = pd.read_csv(RES / "step5_delay.csv")
        t = d.pivot(index="delay ms", columns="sensors", values="transition err %")
        t.index = t.index.astype(str); t.index.name = "Delay [ms]"
        all0, all120 = t.loc["0", "All"], t.loc["120", "All"]
        trans = ""
        if (RES / "step5_transitions.csv").exists():
            tr = pd.read_csv(RES / "step5_transitions.csv", index_col=0)
            top = tr.head(2)
            trans = (" The hardest transitions are " + " and ".join(
                f"{i} ({r['error %']:.0f} % error, mostly predicted as {r['most common wrong guess']})" for i, r in top.iterrows())
                + ": the classifier tends to keep the old mode one step too long, i.e. it switches late rather than wrongly.")
        v["delay_section"] = ("### C. How early can the decision be made?\n\n" + md_table(t) +
            "\n\n<p class=\"caption\">Table III. RF transition error [%] when the window ends 0–120 ms after the gait event.</p>\n\n"
            "<figure><img src=\"../results/step5_delay.png\"><figcaption>Fig. 2. Error vs decision delay (RF).</figcaption></figure>\n\n"
            f"Waiting after the gait event lets the window include the start of the new movement, but the gain is small: "
            f"transition error falls only from {all0:.1f} % to {all120:.1f} % at 120 ms, so deciding at the gait event costs little."
            + trans)
        v["sim_letter"], v["fig_sim"], v["tab_sim"] = "D", "3", "IV"
    else:
        v["delay_section"] = ""
        v["sim_letter"], v["fig_sim"], v["tab_sim"] = "C", "2", "III"

    s6 = pd.read_csv(RES / "step6_summary.csv", index_col=0)
    v["orc_rmse"], v["pred_rmse"], v["fix_rmse"] = (f"{s6.loc[k, 'RMSE [deg]']:.1f}" for k in ("Oracle", "Predicted (RF)", "Fixed LW"))
    v["pred_max"] = f"{s6.loc['Predicted (RF)', 'max error [deg]']:.0f}"
    v["gain"] = f"{s6.loc['Fixed LW', 'RMSE [deg]'] / s6.loc['Predicted (RF)', 'RMSE [deg]']:.1f}"
    t3 = s6[["RMSE [deg]", "max error [deg]", "mean |torque| [Nm]"]].copy()
    t3.columns = ["RMSE [°]", "Max error [°]", "Mean torque [Nm]"]
    t3.index = ["Oracle (true mode)", "Predicted (RF)", "Fixed (level walking)"]; t3.index.name = "Mode selection"
    v["table_sim"] = md_table(t3)
    v["personal_section"] = personal_section(v)
    return v


def personal_section(v):
    """Step 7 (notebook 06): personalisation with a short calibration walk. Empty if not run yet."""
    if not (RES / "step7_summary.csv").exists():
        return ""
    s = pd.read_csv(RES / "step7_summary.csv", index_col=0)
    ts = pd.read_csv(RES / "step7_tests.csv").set_index(["comparison", "metric"])
    letter, fig, tab = chr(ord(v["sim_letter"]) + 1), int(v["fig_sim"]) + 1, {"III": "IV", "IV": "V"}[v["tab_sim"]]
    t = s[["labelled events", "overall mean", "steady mean", "transition mean", "overall std"]].copy()
    t["labelled events"] = t["labelled events"].astype(int).astype(str)
    t.index = ["None (other subjects only)", "+ first 50 events", "+ 50 random events", "+ 50 least-confident events",
               "+ whole pool", "New user's data only"]
    t.columns = ["Labels", "Overall", "Steady", "Transition", "Subject SD"]; t.index.name = "Calibration"
    g = lambda m, c: s.loc[m, f"{c} mean"]
    p = lambda a, b, c="overall": ts.loc[(f"{a} -> {b}", c), "p (Wilcoxon)"]
    return (f"### {letter}. Personalisation with a short calibration walk\n\n"
        "Table I shows large differences between test subjects for every model. Following the user-adaptive "
        "training of Hur et al. [8] and the active learning of Ding et al. [9], each test subject's first six circuits "
        "(≈ 2.8 min of walking, ≈ 290 gait events) form a calibration pool and the remaining circuits a fixed test set. "
        "Labelled pool events are added to the other subjects' training data with weight 5, chosen in recording order, at random, "
        "or as the events the uncalibrated RF is least confident about. Results are means over 10 test subjects and 3 random seeds; "
        "significance is a paired Wilcoxon test over subjects.\n\n" + md_table(t) +
        f"\n\n<p class=\"caption\">Table {tab}. Error [%] on the held-out circuits after calibration. Subject SD = spread of overall error between test subjects.</p>\n\n"
        f"<figure class=\"wide\"><img src=\"../results/step7_personalisation.png\"><figcaption>Fig. {fig}. Left, middle: error vs number of "
        "labelled calibration events (seed 0). Right: overall error per test subject before and after 50 least-confident events.</figcaption></figure>\n\n"
        f"Fifty least-confident events reduce overall error from {g('source only','overall'):.1f} % to {g('active','overall'):.1f} % "
        f"(all 10 subjects improve, p = {p('source only','active'):.3f}) and steady-state error from {g('source only','steady'):.1f} % to "
        f"{g('active','steady'):.1f} %, and they shrink the spread between subjects from {s.loc['source only','overall std']:.1f} to "
        f"{s.loc['active','overall std']:.1f} points. Choosing uncertain events beats random and chronological choice "
        f"(p = {p('random','active'):.3f}) and matches the whole pool with about six times fewer labels. A model trained on the new user's "
        f"data alone is worse than no calibration ({g('own data only','overall'):.1f} %, {g('own data only','transition'):.1f} % at transitions): "
        "the public data supply the transition examples. Transition error, however, falls only from "
        f"{g('source only','transition'):.1f} % to {g('active','transition'):.1f} %: calibration corrects who the user is, not when a "
        "mode change becomes visible in the signals.")


def print_pdf(html, pdf):
    for b in BROWSERS:
        try:
            subprocess.run([b, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=120)
            print("written", pdf)
            return
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    print("No Chrome/Edge found; open", html, "in a browser and print to PDF.")


def main():
    text = Template((HERE / "report_template.md").read_text(encoding="utf-8")).substitute(values())
    body = markdown.markdown(text, extensions=["tables", "md_in_html"])
    html = HERE / "report.html"
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Project D report</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    print_pdf(html, HERE / "Project_D_report.pdf")

if __name__ == "__main__":
    main()
