# CSS-LCF3D

**An Adaptive Center Refinement Framework for Camera–LiDAR 3D Vehicle Detection in Autonomous Driving**  
Congcong Xi and Zhongyun Yuan · Taiyuan University of Technology

## Reproduce the main results

Download this repository and run from its root. Keep evidence.zip compressed. Python 3.12 and NumPy 2.5.0 were used to check the replay. A CPU is sufficient.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --bootstrap
~~~

The first run refits the six 32-coefficient selectors, checks the threshold crossings, integrates the Hard precision envelopes and recalculates Moderate car 3D AP_R40 at IoU 0.70. The second also replays 2,000 paired draws per split and checks the estimates and interval endpoints. Both should finish with "All checks passed."

| Evaluation | CSS vs retrained LCF3D (pp) | CSS vs full step (pp) | CSS vs calibrated uniform step (pp) |
|---|---:|---:|---:|
| KITTI validation | +2.7904 | +0.4497 | +0.3557 |
| DAIR-V2X-V, cleaned training labels | +2.9797 | +0.5431 | -0.1717 |
| V2X-Seq-SPD, pooled | +1.7975 | +0.3394 | +0.2787 |

Each contrast averages paired differences for seeds 804, 805 and 806. KITTI and DAIR informed development. The transfer evaluation kept the DAIR-adapted models fixed on two later dates. Pooled AP ranks predictions across both dates before averaging across seeds. The unit of resampling is a KITTI frame, a DAIR time block or a V2X-Seq sequence. Intervals condition on the fitted models.

## Contents and scope

- **center_step_selection.py** implements projected edges, ray evidence, feature interactions, ridge fitting and action selection. Use mode joint_with_prior for the reported CSS. Candidate order is full, half, original, with ties favoring longer steps.
- **metrics.py** and **reproduce.py** replay cached matching decisions. The original 3D IoU and matching operations precede this release. Replaying events cannot verify raw sensor calibration, regenerate predictions or reproduce training end to end.
- **evidence.zip** includes training calibration descriptors and target IoUs, fitted coefficients, split IDs, fixed-pair IoUs, score events, reference metrics and Hard curves. SHA256.txt covers this archive. All-point Hard AP changes by about +0.125 pp when replacing the recovery head with CSS fixed.
- In events, ng counts eligible annotations. The first pass records scores and frame indices. The second records scores, frame indices and changes in TP and FP counts. C denotes full correction, dense the fitted uniform fraction, and joint_with_prior the adaptive policy. The transfer files use A, C, Uniform and CSS.
- **axis_head.py**, **binned_center.py**, **matched_features.py** and **train_matched.py** provide model and training source for inspection. They require additional inputs, including PyTorch, detector features and cached targets for training. They are outside the CPU replay.

## Data and upstream software

Obtain [KITTI](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d), [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X), [V2X-Seq](https://github.com/AIR-THU/DAIR-V2X-Seq) and [LCF3D](https://github.com/CarloSgaravatti/LCF3D) from their providers under the applicable terms. Raw sensor data, full checkpoints and the upstream detector are excluded. For implementation or checkpoint inquiries, contact the corresponding author listed in the manuscript.
