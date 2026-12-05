# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation" bounty
(`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-kit`, $20).

`main.py` reads a JSON line per case from `MAKEFUN_INPUT_DIR` and writes `{"label", "onset_time"}`
to `MAKEFUN_OUTPUT_DIR`. Python 3.13 standard library only.

## How it decides

The brief lists shapes, so the classifier measures shape features on a median-smoothed, binned
series and decides in the order the shapes actually differ:

1. **Nothing happened?** Judged on the *peak*, not the endpoints: a spike that recovers fully
   leaves the early and late levels equal, so an endpoint test calls it `no_change`. Comparing the
   peak against the base first fixes that.
2. **Spike.** The peak sits well above base *and* the series comes back down toward it.
3. **Rise vs step.** A sustained rise's tail still climbs (least-squares slope over the last 15% of
   the record, in units of the whole move); a step's tail is level. Width of the climb is a second,
   weaker vote.
4. **The brief's rules.** A (fewer than 15 active readings), B (span under 14 days), then C (a 2–5
   reading tail younger than 7 days) are applied in the brief's order. A change that fails the
   brief's confirmation requirement (≥6 before spanning 10 days, ≥7 after spanning 14 days) reports
   `insufficient_data`, which the brief calls a real answer.

Onset follows the chosen shape: the foot of the excursion for a spike, the last reading inside the
old band for a step, and — for a rise — a walk *back* from the end while the level is above a band
above base. Thresholding forward catches noise and lands early; the walk-back put dev-1 at 42.02
against an accepted 42.09, while the forward crossing put it at 28.6.

## Validation

All 8 public examples pass the kit's checker. On a 800-case synthetic corpus built from the brief's
own shape list (linear/accelerating/slowing/two-stage rise, abrupt/ramp/overshoot step, four spike
profiles, plus noise, gaps, floor readings, restart transients), pass rate went from 412/800 with
the first threshold-cascade version to 548/800.

A 30 000-reading case runs in 0.18 s against a 1.2 s cap.
