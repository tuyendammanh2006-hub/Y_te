# Supplementary subgroup fairness table — V5

`SUPPLEMENTARY_FAIRNESS_SUBGROUPS_V5.csv` consolidates the subgroup results from the six strict locked-test prediction sets. It preserves all 26 columns from the per-task outputs, including n, event/non-event counts, prevalence, TPR, FPR, PPV, Brier, calibration slope/intercept/calibration-in-the-large, ECE, ROC-AUC, and the corresponding interval fields where estimable.

## Interpretation

- A subgroup metric is left blank when the minimum sample/event-count rule in the analysis script makes the estimate too unstable. Blank does not mean zero.
- Wilson intervals are used for binomial proportions; bootstrap intervals for Brier/calibration/AUC are participant-level resampling intervals.
- For NHANES CDC, these intervals are **not** survey-design-based. They must not be used to make population-level subgroup inferences. A future NHANES subgroup analysis must apply MEC weights, strata, and PSU design variables to the relevant estimands.
- The table describes a fixed internal locked test, not a prospective or external cohort. It is not proof of algorithmic fairness.
- Group labels follow the source coding and are not normalized into demographic claims beyond the coding in the original file.
