<div class="title" markdown="1">

# Does Locomotion-Intent Recognition Make a Knee Exoskeleton Better? From Wearable-Sensor Classification to Closed-Loop Simulation

<p class="author">Tasfia Noor Chowdhury<br>M.Sc. Robotics &amp; Mechatronics Engineering, University of Dhaka<br>tasfiaa.chowdhury@gmail.com · $date</p>

<div class="abstract" markdown="1">

**Abstract.** Powered lower-limb exoskeletons need to know whether the user is walking, climbing stairs or
negotiating a ramp, and they need to know it *before* the new activity starts. This work builds a complete
intent-recognition pipeline on the public ENABL3S dataset ($n_subjects able-bodied subjects, $n_events gait events) and then
asks the question that classification papers usually skip: how much does the remaining classification error
cost the user once the prediction drives a controller? A random forest on hand-crafted features from 300 ms
windows predicts the next locomotion mode with $rf_o % error in leave-one-subject-out evaluation ($rf_t % at mode
transitions), on par with the dataset authors' features. Removing all EMG channels does not degrade accuracy
($ims_o % vs $all_o %), suggesting an exoskeleton can rely on its own mechanical sensors. In a MuJoCo knee-exoskeleton
simulation with mode-specific impedance control, classifier-driven mode switching reduces knee tracking error from
$fix_rmse° (single fixed controller) to $pred_rmse°, against $orc_rmse° for perfect mode knowledge. The largest remaining errors
come from a small number of "standing" predictions during walking, which lock the knee and are a safety concern.
A three-minute calibration walk, of which only 50 uncertain gait events need labels, lowers the classification error by a
further quarter and roughly halves the gap between users, but leaves transition errors almost unchanged.

</div>
</div>

## I. Introduction

Lower-limb exoskeletons assist differently on level ground, ramps and stairs: stair ascent needs a strongly flexed knee
at foot contact and large extension torque, level walking does not. A controller tuned for one mode therefore helps
little, or even hinders, in another. Commercial devices often let the user select the mode with a button, which is slow
and error-prone. Automatic **locomotion-mode recognition** from wearable sensors has been studied for over a decade
with EMG, inertial and joint-angle signals [2], [5], and the ENABL3S benchmark [1] made bilateral recordings of
these signals public.

Most of this literature reports classification error. For a wearable robot, the more relevant question is what the
error does to assistance: a wrong prediction during steady walking may be harmless, while the same error rate
concentrated at transitions, or a confusion that locks the knee, is not. This project therefore connects the two:

1. A reproducible pipeline from raw signals to next-mode prediction, evaluated leave-one-subject-out.
2. A sensor ablation: is EMG worth its practical cost for an exoskeleton?
3. A closed-loop MuJoCo simulation in which predictions select the knee controller, compared against
   perfect knowledge and against no mode recognition.

## II. Methods

### A. Dataset

ENABL3S [1] contains 10 able-bodied subjects walking a circuit that includes level walking (LW), ramp ascent
and descent (RA, RD), stair ascent and descent (SA, SD), standing and sitting, about 50 circuits per subject.
Signals are recorded at 1 kHz from 14 surface EMG channels (7 muscles per leg), 5 six-axis IMUs (both thighs and
shanks, waist) and knee and ankle goniometers on both legs. Every heel contact and toe off carries a label of the
current and the next locomotion mode. A gait event is a *transition* when the two differ. This analysis uses $n_subjects subjects.

### B. Windowing and features

At each of the $n_events gait events a 300 ms window ending at the event is extracted. Channels are ordered relative to the
leg that produced the event (ipsilateral, contralateral, waist), so that left and right events share one feature space.
For the 38 mechanical channels (IMU, joint angle and velocity) six statistics are computed: mean, standard deviation,
minimum, maximum, first and last value. For the 14 EMG channels the time-domain set of Hudgins et al. [3] is used:
mean absolute value, waveform length, zero crossings and slope sign changes, the standard set in myoelectric control [4]. This gives 284 features. The extracted
events and labels match the dataset authors' feature files one-to-one, which allows a direct comparison.

### C. Classifiers and evaluation

Linear discriminant analysis (LDA, shrinkage), an RBF support vector machine and a random forest (RF, 300 trees) [6]
are trained on the features. A 1D convolutional network (three convolutional layers, global average pooling,
≈ 50 k parameters) is trained end-to-end on the window itself, down-sampled to 100 Hz with EMG replaced by its envelope.
All models are evaluated **leave-one-subject-out**: the test person is never seen in training, and standardisation
statistics come from the training subjects only. Errors are reported separately for steady-state and transition events.

### D. Knee-exoskeleton simulation

A planar leg on a test bench is modelled in MuJoCo [7]: a fixed thigh and a 3.5 kg shank with a 1 kg foot rotate about
a hinge knee driven by a 60 Nm motor. The leg is assumed passive, so the exoskeleton produces the full knee motion.
For each walking mode, the reference trajectory is the knee angle averaged over all steady strides of all subjects.
The controller combines inverse-dynamics feedforward with mode-specific impedance,

<p class="eq">τ = τ<sub>ff</sub>(q<sub>r</sub>, q̇<sub>r</sub>, q̈<sub>r</sub>) + K<sub>m</sub>(q<sub>r</sub> − q) + D<sub>m</sub>(q̇<sub>r</sub> − q̇),</p>

with stiffer gains for stairs. Because the mode references start at different angles (stair ascent lands with the knee
≈ 60° flexed), the reference is blended smoothly from its previous value over the first 25 % of the stride after a
switch. At every right heel contact the mode for the next stride is chosen by (i) the true label (*oracle*),
(ii) the leave-one-subject-out RF (*predicted*) or (iii) always level walking (*fixed*). Every circuit of every subject
is simulated, and knee-angle error is measured against the reference of the **true** mode, i.e. the motion the user needed.

## III. Results

### A. Classification

$table_classifiers

<p class="caption">Table I. Leave-one-subject-out error (mean over test subjects) for next-mode prediction. Range = best and worst test subject.</p>

The RF on the new features reaches $rf_o % overall and $rf_t % transition error, comparable to the
RF on the dataset authors' 368 features ($prov_o % / $prov_t %). The 1D-CNN has a higher overall error ($cnn_o %) but a lower
transition error ($cnn_t %) than the RF, and it gained most from additional data: with 6 subjects it reached only 18.3 % /
28.3 %. The SVM shows the same trade-off ($svm_o % overall, $svm_t % at transitions). All models make
$ratio_lo–$ratio_hi× more errors at transitions than in steady state, and every model varies strongly between test subjects
(Table I, range), which points to inter-subject variability as the main remaining difficulty.

<figure class="wide"><img src="../results/step5_sensor_ablation.png"><figcaption>Fig. 1. Sensor ablation: steady-state and transition error for each sensor set (left LDA, right RF).</figcaption></figure>

### B. Which sensors matter

$table_ablation

<p class="caption">Table II. Overall / transition error [%] per sensor set.</p>

With the RF, mechanical sensors alone (IMU + goniometer, $ims_o %) perform as well as all sensors ($all_o %), and EMG alone is
the weakest set ($emg_o %). The random-forest importance agrees: $emg_imp % of the total importance falls on EMG features.
For an exoskeleton, which has joint encoders and can carry IMUs at little cost, EMG electrodes add set-up time, sweat
and fatigue sensitivity without a measurable gain here.

$delay_section

### $sim_letter. Closed-loop exoskeleton simulation

$table_sim

<p class="caption">Table $tab_sim. Knee tracking error relative to the true mode's reference, averaged over all simulated circuits. Max error = largest error within a circuit, averaged over circuits.</p>

<figure class="wide"><img src="../results/step6_circuit_example.png"><figcaption>Fig. $fig_sim. One circuit of a test subject. Dashed: knee motion the user needed; solid: simulated exoskeleton knee. Grey: strides where the classifier chose the wrong mode.</figcaption></figure>

Classifier-driven switching reduces the tracking error by a factor of $gain compared with a single level-walking
controller ($fix_rmse° → $pred_rmse° RMSE), recovering most of the benefit of perfect mode knowledge ($orc_rmse°). The fixed
controller fails exactly where assistance matters most: it under-flexes the knee by tens of degrees on stairs (Fig. $fig_sim, bottom).
The remaining error is not spread evenly. Fig. $fig_sim (middle) shows the most harmful failure: when a walking stride is classified as
*standing*, the controller holds the knee straight while the user needs to swing it; such an error would trip a real user.

$personal_section

## IV. Discussion

**What the classifier error costs.** The $rf_o % classification error translated into a $pred_rmse° average tracking error, but the largest error within a circuit
averages $pred_max°, because errors cluster at transitions and in a few confusions. Reporting only accuracy hides this;
the closed-loop simulation exposes which errors are dangerous. This motivates confidence-gated switching (keep the
current mode unless the classifier is confident) and mode-transition rules that forbid physically implausible jumps
such as walking → standing within one stride.

**EMG.** In this dataset mechanical signals carry the information needed for mode recognition. EMG may still matter
for estimating *how much* torque to give, or for users with altered gait, but not for *which* mode to select.

**Limitations.** The simulation is a swing-only bench model without ground contact or body weight, the leg is passive,
the mode is selected once per stride, and references are population averages. Results are for $n_subjects able-bodied subjects;
users with impairments, the target group of exoskeletons, typically show larger inter-subject variability.

**Personalisation.** Calibration helped most for the subjects the population model served worst, which matters for
exoskeleton users, whose gait varies more than that of able-bodied subjects. Because it fixes steady-state errors but not
transitions, the two problems need different tools: user calibration for the first, and models of mode sequences
(e.g. classifiers conditioned on the previous mode) for the second.

**Future work.** Previous-mode-conditioned classifiers for transitions, mid-stride switching at toe off, confidence-gated
switching, cross-dataset validation on a second public dataset, and validation on a wearable sensor prototype (Project A of this portfolio).

## V. Conclusion

A leave-one-subject-out locomotion-intent classifier built from wearable signals reaches $rf_o % error and, when it
selects the controller of a simulated knee exoskeleton, reduces knee tracking error $gain-fold compared with no mode
recognition. EMG was not needed. The simulation also shows that a few specific misclassifications dominate the
remaining error, which points to where intent recognition for exoskeletons should improve next.

**Code and data.** Project page with the demonstration video: noortasfia.github.io/projects/knee-exo. Code is available on request. The ENABL3S data are public [1].

## References

<div class="refs" markdown="1">

[1] B. Hu, E. Rouse, and L. Hargrove, "Benchmark datasets for bilateral lower-limb neuromechanical signals from wearable sensors during unassisted locomotion in able-bodied individuals," *Front. Robot. AI*, vol. 5, p. 14, 2018, doi:10.3389/frobt.2018.00014.

[2] H. Huang, T. A. Kuiken, and R. D. Lipschutz, "A strategy for identifying locomotion modes using surface electromyography," *IEEE Trans. Biomed. Eng.*, vol. 56, no. 1, pp. 65–73, 2009.

[3] B. Hudgins, P. Parker, and R. N. Scott, "A new strategy for multifunction myoelectric control," *IEEE Trans. Biomed. Eng.*, vol. 40, no. 1, pp. 82–94, 1993, doi:10.1109/10.204774.

[4] K. Englehart and B. Hudgins, "A robust, real-time control scheme for multifunction myoelectric control," *IEEE Trans. Biomed. Eng.*, vol. 50, no. 7, pp. 848–854, 2003, doi:10.1109/TBME.2003.813539.

[5] A. J. Young and D. P. Ferris, "State of the art and future directions for lower limb robotic exoskeletons," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 25, no. 2, pp. 171–182, 2017.

[6] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[7] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," in *Proc. IEEE/RSJ IROS*, 2012, pp. 5026–5033.

[8] B. Hur, S. Baek, I. Kang, and D. Kim, "Learning based lower limb joint kinematic estimation using open source IMU data," *Sci. Rep.*, vol. 15, 2025, doi:10.1038/s41598-025-89716-4.

[9] Z. Ding, T. Hu, Y. Li, L. Li, Q. Li, P. Jin, and C. Yi, "A novel active learning framework for cross-subject human activity recognition from surface electromyography," *Sensors*, vol. 24, no. 18, p. 5949, 2024, doi:10.3390/s24185949.

</div>
