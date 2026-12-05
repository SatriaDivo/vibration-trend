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
4. **Temporary effects, before anything else.** A restart transient (the record opens high and
   decays to a flat baseline), a tail that only returns to an earlier high regime, and a lone glitch
   all answer `no_change`. Each reaches the same short recent tail as rule C's departure and only its
   shape separates them, so they are tested first.
5. **The brief's rules.** A (fewer than 15 active readings), B (span under 14 days), then C (a 2–5
   reading tail younger than 7 days, glitches removed before counting) are applied in the brief's
   order. A change that fails the confirmation requirement (≥6 before spanning 10 days, ≥7 after
   spanning 14 days) reports `insufficient_data`. So does one that confirms but whose post-onset
   group is 7 or fewer readings or spans under 14 days: the brief excludes that band.
6. **Onset clamping.** An estimate that misses confirmation by a reading is moved to the nearest
   reading that satisfies it, rather than discarding a correct label.

Onset follows the chosen shape: the foot of the excursion for a spike, the last reading inside the
old band for a step, and — for a rise — a walk *back* from the end while the level is above a band
above base. Thresholding forward catches noise and lands early; the walk-back put dev-1 at 42.02
against an accepted 42.09, while the forward crossing put it at 28.6.

## Validation

All 8 public examples pass the kit's checker. On an 800-case synthetic corpus built from the brief's
own shape list (linear/accelerating/slowing/two-stage rise, abrupt/ramp/overshoot step, four spike
profiles, plus noise, gaps, floor readings), pass rate is 554/800, up from 412/800 at the first
threshold cascade.

A second 225-case corpus covers what the first had none of: ground-truth `insufficient_data`. It
builds rules A, B and C from the brief's wording, C's four stated negatives (restart transient,
return to an earlier high regime, lone glitch, an earlier confirmed change) and the exclusion band
the brief carves out between C and confirmation. Pass rate there went from 114/225 to 205/225 —
rule C from 4/20 to 20/20, the restart transient from 0/20 to 20/20.

Two corpus mistakes worth recording, because the solver was right both times: a "transient" that
decayed only to 3x base is a step, and one placed at the END of a record is a spike. A restart
transient opens the record and lands back on the baseline.

A 30 000-reading case runs in 0.18 s against a 1.2 s cap.
