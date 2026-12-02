# Locomotion-intent recognition for a mode-switching knee exoskeleton

**Question:** can wearable sensors (EMG, IMU, goniometer) tell what a person is about to do (walk, take stairs or a ramp, stand, sit) early enough for a knee exoskeleton to switch its assistance in time? And which sensors are actually needed?

![Knee exo in MuJoCo: oracle vs classifier vs fixed controller](results/exo_demo.gif)

*A recorded walk from test subject AB156, who was never seen in training. Left: the exo is told the true mode. Middle: the classifier picks the mode at every heel contact. Right: no mode switching. Full 29 s video: [`results/exo_demo.mp4`](results/exo_demo.mp4).*

**Pipeline:** public wearable dataset → windows at gait events → hand-crafted features or a 1D-CNN → classifier evaluated leave-one-subject-out → the predicted mode drives a mode-switching impedance controller for a knee exoskeleton in MuJoCo.

Author: Tasfia Noor Chowdhury ([noortasfia.github.io](https://noortasfia.github.io/projects/knee-exo/)). Full write-up: [`report/Project_D_report.pdf`](report/Project_D_report.pdf).

## Key results (10 subjects, leave-one-subject-out)

- **8.5 % error** predicting the upcoming locomotion mode with a random forest on hand-crafted features, slightly better than the dataset authors' feature set (9.0 %).
- **EMG is not needed** for mode recognition: IMU + goniometer alone gives 8.2 %, and EMG alone gives 23.0 %.
- **Transitions are the hard part:** 24.7 % error at mode changes vs 3.8 % in steady walking. Waiting 120 ms after the gait event helps only a little (22.3 %).
- **Exoskeleton simulation:** mode switching driven by the classifier cuts knee tracking error from 13.5° (fixed level-walking controller) to 4.1° RMSE, against 0.5° with the true mode.
- **Personalisation:** adding the 50 events from a new user that the model is least sure about cuts error from 8.3 % to 6.3 % (all 10 subjects improve, Wilcoxon p = 0.002), matching the whole ≈290-event pool with about 6× fewer labels.

| Classifier | overall err % | steady err % | transition err % |
|---|---|---|---|
| LDA, hand-crafted features | 14.8 | 8.1 | 37.5 |
| SVM, hand-crafted features | 11.7 | 9.6 | **18.6** |
| **RF, hand-crafted features** | **8.5** | **3.8** | 24.7 |
| RF, dataset authors' features | 9.0 | 4.2 | 25.1 |
| 1D-CNN, raw windows | 12.2 | 9.6 | 21.4 |

| Sensor set (RF) | overall err % | transition err % |
|---|---|---|
| IMU only | 10.9 | 30.0 |
| EMG only | 23.0 | 41.1 |
| Goniometer only | 10.5 | 25.4 |
| **IMU + goniometer** | **8.2** | **24.2** |
| All | 8.5 | 24.7 |

| Exo controller | knee RMSE [deg] | max error [deg] | mean torque [Nm] |
|---|---|---|---|
| Oracle (true mode) | 0.54 | 4.1 | 8.2 |
| **Predicted (RF)** | **4.13** | 24.3 | 8.2 |
| Fixed level walking | 13.49 | 55.4 | 7.7 |

![Exo simulation: oracle vs classifier vs fixed controller](results/step6_circuit_example.png)

## Data

ENABL3S (Hu, Rouse & Hargrove, *Front. Robot. AI* 2018, [doi:10.3389/frobt.2018.00014](https://doi.org/10.3389/frobt.2018.00014)): 10 able-bodied subjects, 7 EMG channels per leg, knee and ankle goniometers, thigh and shank IMUs, and 7 modes (sitting, standing, level walking, ramp ascent/descent, stair ascent/descent) including the transitions between them. The data is not included in this repository. `scripts/download_enabl3s.py` fetches it from figshare (about 600 MB per subject).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/enabl3s.py` | Data loaders and labels (next mode from the `Trigger` code; transition flag) |
| `scripts/features.py` | 300 ms windows ending at each gait event; Hudgins EMG features and summary statistics for mechanical channels |
| `scripts/exo_sim.py` | Planar thigh–shank knee model in MuJoCo; inverse-dynamics feedforward plus per-mode impedance control with smooth reference blending |
| `notebooks/01`–`06` | Exploration, baseline, feature pipeline and CNN, exo simulation, sensor ablation and decision delay, personalisation |
| `results/` | All figures and CSV tables reported above |
| `report/` | Report PDF and the script that rebuilds it from `results/*.csv` |
| `models/knee_exo.xml` | The MuJoCo knee-exo model |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python scripts/run_all.py     # downloads ENABL3S, then runs notebooks 01–06 (about 1 h 45 min)
uv run python scripts/view_exo.py    # live MuJoCo viewer; add --controller fixed to compare
uv run python scripts/make_video.py  # rebuilds results/exo_demo.mp4 and .gif
```

## Evaluation rules

- Leave-one-subject-out cross-validation only, never a random split across subjects.
- Transition error is reported separately from steady-state error.
- Feature scaling is fitted on the training folds only.

## Limitations

- Lab sensors and lab sensor placement from a public dataset; no new data was recorded for this project.
- The exoskeleton model is a swing-only bench model with a passive leg: no ground contact, body weight or user muscle torque.
- One mode decision per stride, at heel contact.
- 10 able-bodied subjects; no clinical population.
