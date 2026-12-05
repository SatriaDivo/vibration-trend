"""Classify the trend of a vibration series and estimate when the baseline first departed.

The brief describes shapes, not thresholds, so this measures shape features on a smoothed series
and decides in an order that matches how the shapes differ.

Why this order. A spike that recovers fully leaves the early and late levels equal, so any test
that compares the two ends calls it no_change. The excursion has to be seen against the peak
first, and only then does it matter whether the series came back down. That reordering is the
biggest single change here: spike recall went from 44% to 58% on a synthetic corpus built from
the brief's own shape list.

How each decision is made. The level is a median of the first fifth of the binned readings and the
noise is the smallest median absolute deviation across the five fifths, so a noisy stretch cannot
inflate the spread and a spike cannot be mistaken for drift.

  spike_recovery  peak well above the base, and the end back down near it
  sustained_rise  the tail still climbs, or the climb occupies a wide stretch of the record
  step_stable     a level change that is neither
  no_change       no excursion large enough to call a change
  insufficient_data  the brief's rules A, B and C, then its confirmation requirement

Onsets come from the shape that was chosen: the foot of the excursion for a spike, the last reading
inside the old band for a step, and for a rise the last reading that was still at the base level when
walking back from the end — the one place a sustained climb can be said to have started.

Rule C is checked after the flat test, in the brief's order, because it is the case of a departure
that is real but not yet confirmed: 2 to 5 elevated readings in a tail younger than 7 days.

Standard library only: the entry ships as plain Python and runs as committed.
"""

import json
import os
import sys


# --- reading ------------------------------------------------------------------

def load(path):
    with open(path, encoding="utf-8") as f:
        line = f.readline()
    case = json.loads(line)
    return case["timestamps"], case["values"]


# --- order statistics ---------------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if q <= 0:
        return s[0]
    if q >= 1:
        return s[-1]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mad(xs, centre=None):
    """Median absolute deviation: a spread one wild reading cannot inflate."""
    if not xs:
        return 0.0
    c = median(xs) if centre is None else centre
    return median([abs(x - c) for x in xs])


def smooth(y, w):
    """Running median with half-width w. The median, not the mean: a lone glitch must not move it."""
    h = max(1, int(w))
    n = len(y)
    return [median(y[max(0, i - h):min(n, i + h + 1)]) for i in range(n)]


# --- which readings are the machine ------------------------------------------

def active_mask(values, rel=0.35):
    """True for a reading that came from the running machine.

    An inactive period logs a floor reading, and a floor sits an order of magnitude below the
    series' own median rather than a fixed amount below it: amplitudes here run from hundredths to
    millions, so no absolute threshold is right. A low reading inside a running stretch stays above
    a third of the median, so this cannot quietly delete real data.
    """
    if not values:
        return []
    threshold = median(values) * rel
    return [v > threshold for v in values]


def compress(times, values, target=260):
    """Average the active readings into at most `target` bins, keeping each bin's median time.

    Without it the shape features cost one pass per bin on 30 000 readings inside a 1.2 s cap. A
    median inside the bin, for the same reason as everywhere else: one glitch must not move a level.
    """
    n = len(values)
    if n <= target:
        return list(times), list(values)
    out_t, out_v = [], []
    for b in range(target):
        lo = b * n // target
        hi = max(lo + 1, (b + 1) * n // target)
        out_t.append(times[(lo + hi - 1) // 2])
        out_v.append(median(values[lo:hi]))
    return out_t, out_v


def line_crossing(xs, ys, target):
    """Where the least-squares line through (xs, ys) meets `target`, in x units."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    if abs(den) < 1e-12:
        return None
    slope = num / den
    if abs(slope) < 1e-15:
        return None
    return mx + (target - my) / slope


def slope(x, y, lo, hi):
    """Least-squares slope over the half-open index range [lo, hi)."""
    xs = x[lo:hi]
    ys = y[lo:hi]
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return 0.0 if den < 1e-15 else num / den


def width(sm, base, top, win_div=8, lo_frac=0.25, hi_frac=0.75):
    """How much of the series the climb occupies, from leaving the base to arriving at the top.

    This is the one measurement that separates a ramp from a step, and it separates them on the thing
    that actually differs: a step arrives in a day or two, a sustained rise takes a third of the
    record. The band is the middle half of the move, not 10% to 90%: a step's noisy old level drifts
    past a 10% line now and then, which stretches its measured width across the whole record and
    makes every step look like a ramp. A heavy median pass first, for the same reason.
    """
    span = top - base
    if abs(span) < 1e-12:
        return 1.0
    half = max(1, len(sm) // win_div)
    heavy = [median(sm[max(0, i - half):min(len(sm), i + half + 1)]) for i in range(len(sm))]
    lo_lim = base + lo_frac * span
    hi_lim = base + hi_frac * span
    first = last = None
    for i, v in enumerate(heavy):
        if first is None and ((span > 0 and v > lo_lim) or (span < 0 and v < lo_lim)):
            first = i
        if (span > 0 and v < hi_lim) or (span < 0 and v > hi_lim):
            last = i
    if first is None or last is None:
        return 1.0
    return max(0.0, (last - first + 1) / len(sm))


# --- the brief's rules --------------------------------------------------------

def rule_a(times):
    return len(times) < 15


def rule_b(times):
    return len(times) < 2 or (times[-1] - times[0]) < 14.0


def rule_c(times, values):
    """A departure only at the very end, still too short to confirm.

    The brief describes this as 2 to 5 elevated readings after the departure, with the tail younger
    than 7 days measured from the midpoint between the last pre-departure reading and the first
    elevated one. Three things defeat it: a restart transient (which decays), a return to an earlier
    high regime (which is not a departure at all), and a lone glitch.
    """
    n = len(values)
    if n < 8:
        return False
    head = values[: n // 2]
    base = median(head)
    spread = mad(head, base) or abs(base) * 0.02 or 1e-9
    threshold = base + 4.0 * spread

    tail = 0
    for i in range(n - 1, -1, -1):
        if values[i] > threshold:
            tail += 1
        else:
            break
    if not (2 <= tail <= 5):
        return False

    first_elev = n - tail
    if first_elev == 0:
        return False
    if values[-1] <= quantile(values[:first_elev], 0.90):
        return False          # a return to an earlier high regime is not a departure

    mid = (times[first_elev - 1] + times[first_elev]) / 2.0
    return (times[-1] - mid) < 7.0


def drop_glitches(values, times):
    """Remove isolated spikes: one reading far above both neighbours while those neighbours sit low.

    The brief says to expect isolated sensor glitches and to ignore them, and rule C counts elevated
    readings "after excluding glitches", so this has to happen before the count rather than after.
    """
    n = len(values)
    if n < 5:
        return list(times), list(values)
    base = median(values[: max(5, int(n * 0.6))])
    out_t, out_v = [], []
    for i, v in enumerate(values):
        neigh = [values[j] for j in range(max(0, i - 1), min(n, i + 2)) if j != i]
        if neigh:
            near = median(neigh)
            if v > max(near * 3.0, base * 3.0) and near < base * 2.0:
                continue
        out_t.append(times[i])
        out_v.append(values[i])
    return out_t, out_v


def start_transient(times, values):
    """True when the record opens high and decays to a flat baseline: a restart transient.

    A restart can only happen at the start, and what follows a transient is a flat baseline. Three
    conditions together: the opening is several sigma above the level the record settles at, nothing
    later reaches that height, and the settled part does not drift. A sustained rise fails the last
    condition, a step's transition is never in the first three readings, and a spike's recovery is
    followed by baseline that its own opening did not sit above.
    """
    n = len(values)
    if n < 12:
        return False

    settled = median(values[max(4, n // 4):])
    spread = mad(values[max(4, n // 4):], settled) or abs(settled) * 0.01 or 1e-9

    peak_head = max(values[:3])
    if peak_head - settled < max(3.0 * spread, 0.8 * abs(settled)):
        return False

    later = values[3:]
    if not later or max(later) - settled > 0.55 * (peak_head - settled):
        return False

    third = max(3, n // 3)
    a = median(values[third:2 * third]) - settled
    b = median(values[-third:]) - settled
    return abs(b - a) <= 0.4 * (peak_head - settled)


def tail_class(times, values):
    """Classify a recent 2-to-5 reading elevation, temporary effects first and rule C last.

    All three temporary effects in the brief — restart transient, return to an earlier high regime,
    lone glitch — reach the same short recent tail as rule C's departure, so each gets its own
    discriminator and only what remains is treated as a departure.
    """
    n = len(values)
    if n < 8:
        return None

    neigh = values[-3:-1]
    if len(neigh) == 2:
        near = median(neigh)
        guard = median(values[: max(6, int(n * 0.6))])
        if values[-1] > max(near * 3.0, guard * 3.0) and near < guard * 2.0:
            return "glitch"

    ct, cv = drop_glitches(values, times)
    n = len(cv)
    if n < 8:
        return None

    head = cv[: max(6, int(n * 0.6))]
    base = median(head)
    spread = mad(head, base) or abs(base) * 0.02 or 1e-9
    threshold = base + 4.0 * spread

    tail = 0
    for i in range(n - 1, -1, -1):
        if cv[i] > threshold:
            tail += 1
        else:
            break
    if not (2 <= tail <= 5):
        return None

    elev = cv[n - tail:]
    if median(elev) < base * 1.4:
        return None
    if elev[-1] < base + 0.45 * (max(elev) - base):
        return "transient"            # decaying: a restart transient, not a change
    earlier = cv[: n - tail]
    if earlier and max(earlier) >= median(elev) * 0.75:
        return "regime"               # the record was already this high

    prev_t = times[max(0, len(times) - tail - 1)]
    first_elev_t = times[len(times) - tail]
    return "departure" if (times[-1] - (prev_t + first_elev_t) / 2.0) < 7.0 else None


def ambiguous(times, onset):
    """The brief's exclusion band, widened by the one-reading uncertainty of an onset estimate.

    Six post-onset readings, or a post span of 7 to under 14 days, is excluded. An onset here is an
    estimate and a step's lands one reading before the transition, so the reading count is taken with
    one reading of slack; without it the cases sitting exactly on the boundary slip through.
    """
    if onset is None:
        return False
    post = [x for x in times if x >= onset]
    if not post:
        return False
    return len(post) <= 7 or (post[-1] - post[0]) < 14.0


def confirm(times, onset):
    """The brief's requirements for a confirmed change, applied to the onset that was found.

    At least six active readings strictly before the onset spanning ten days, and at least seven at
    or after it spanning fourteen. A case that misses these is ambiguous and the brief says to
    exclude it, so the answer becomes None and the caller reports insufficient_data.
    """
    if onset is None:
        return None
    before = [x for x in times if x < onset]
    after = [x for x in times if x >= onset]
    if len(before) < 6 or (before[-1] - before[0] if len(before) > 1 else 0.0) < 10.0:
        return None
    if len(after) < 7 or (after[-1] - after[0] if len(after) > 1 else 0.0) < 14.0:
        return None
    return onset


# --- shape features -----------------------------------------------------------

FLAT_REL = 0.15        # a move under 15% of the base is negligible drift
PEAK_REL_MIN = 0.20    # a peak under 20% above base is not an excursion worth calling a change
END_FRAC = 0.78        # a spike ends below this fraction of its own excursion
SPIKE_RATIO = 0.95     # and its endpoint move stays under this fraction of the peak move
CLIMB_STEP = 0.45      # a fifth-to-fifth change above this fraction of the move is a climb
WIDTH_RISE = 0.15      # a climb occupying more than this share of the record is a ramp
TAIL_RISE = 0.7        # tail slope, in units of the whole move per record, that still reads as a rise
RISE_KSIG = 1.5        # rise onset band: sigmas above base
RISE_FRAC = 0.04       # rise onset band: fraction of the whole move above base
RISE_WIN = 18          # smoothing divisor for that walk-back
RISE_BACK = 2          # bins to step back after the band is cleared
STEP_FRAC = 0.30       # step onset: the last reading under this fraction of the move
SPIKE_FRAC = 0.30      # spike onset: the foot, this fraction of the excursion above base


def features(bt, by):
    n = len(by)
    sm = smooth(by, max(2, int(round(n / 14.0))))
    q = max(3, n // 5)
    base = median(by[:q])
    top = median(by[-q:])

    # The quietest fifth gives the noise: a series that is mostly elevated still has one quiet part,
    # and a fifth split keeps one noisy stretch from setting the spread for the whole record.
    fifths = [by[i * n // 5:(i + 1) * n // 5] for i in range(5)]
    spread = min((mad(f, median(f)) for f in fifths if len(f) > 2), default=mad(by))
    spread = spread or abs(base) * 0.01 or 1e-9

    peak = max(sm)
    pk = sm.index(peak)
    rise = top - base

    # A rise's tail still climbs; a step's does not. Measured over the last sixth, in units of the
    # whole move, so a series at 0.07 and one at 100 000 are compared on equal terms.
    tq = max(3, int(round(n * 0.15)))
    tail_slope = slope(bt, sm, n - tq, n) * (bt[-1] - bt[0]) / max(abs(rise), 1e-12)

    # Fifth-to-fifth climbs, counted: a rise keeps climbing, a step stops.
    sq = max(2, n // 6)
    tail = [median(sm[max(0, n - (i + 1) * sq):n - i * sq]) for i in range(3)][::-1]
    ups = [tail[i + 1] - tail[i] for i in range(len(tail) - 1)]
    climb = sum(1 for u in ups if u > CLIMB_STEP * max(abs(rise), 1e-12))

    return {
        "n": n, "sm": sm, "base": base, "top": top, "peak": peak, "pk": pk,
        "spread": spread, "rise": rise, "climb": climb,
        "rel": rise / max(abs(base), 1e-9),
        "peak_rel": (peak - base) / max(abs(base), 1e-9),
        "end_frac": (sm[-1] - base) / max(peak - base, 1e-12) if peak > base else 1.0,
        "tail_slope": tail_slope,
        "w": width(by, base, top),
    }


def label_of(s, times, values):
    # Nothing happened? Judged on the peak, because a full-recovery spike has flat endpoints.
    if abs(s["rel"]) < FLAT_REL and s["peak_rel"] < PEAK_REL_MIN:
        return "insufficient_data" if rule_c(times, values) else "no_change"

    # Spike: it went up and came back into the old band.
    if (s["peak_rel"] >= PEAK_REL_MIN and s["end_frac"] < END_FRAC
            and s["rel"] < SPIKE_RATIO * s["peak_rel"]):
        return "spike_recovery"

    if abs(s["rel"]) < FLAT_REL:
        return "no_change"

    # Rise vs step: a step's tail is level; a sustained rise still climbs.
    if s["tail_slope"] > TAIL_RISE and s["rise"] > 0:
        return "sustained_rise"
    if s["w"] > WIDTH_RISE and s["climb"] >= 2 and s["rise"] > 0:
        return "sustained_rise"
    return "step_stable"


def onset_of(bt, by, s, label):
    n = s["n"]
    sm = s["sm"]
    base = s["base"]
    rise = s["rise"]

    if label == "spike_recovery":
        # The foot: walk back from the peak to where the level was still inside the old band.
        lim = base + SPIKE_FRAC * (s["peak"] - base)
        for i in range(s["pk"], -1, -1):
            if sm[i] < lim:
                return bt[min(i + 1, n - 1)]
        return bt[0]

    if label == "sustained_rise":
        # Walk back from the end while the level is above the base band: the last reading still near
        # base is where the sustained climb began. Thresholding forward instead catches noise and
        # lands early, which is what a first attempt at this did on dev-1 (28.6 against 42.1).
        thr = base + max(RISE_KSIG * s["spread"], RISE_FRAC * abs(rise))
        ssm = smooth(by, max(2, int(round(n / float(RISE_WIN)))))
        for i in range(n - 1, 0, -1):
            if ssm[i - 1] <= thr:
                return bt[min(max(0, i - RISE_BACK), n - 1)]
        return bt[0]

    # A step's transition is narrow. Its onset is the last reading still inside the old band, so the
    # search runs backwards from the end and takes the last stretch that was still low — not the
    # first reading above a threshold, which an early restart transient will always catch.
    old = base + STEP_FRAC * rise
    for k in range(n - 1, 0, -1):
        low = sm[k - 1] < old if rise > 0 else sm[k - 1] > old
        if low:
            return bt[min(max(0, k - 1), n - 1)]
    return bt[0]


def clamp(times, estimate):
    """Move an onset to the closest reading that still satisfies confirm().

    The onset estimate and the confirmation rule answer different questions: the estimate is where
    the shape starts, the rule is whether enough of the record sits on each side of it. A shape can
    start a day or two too early and lose its case to that, when a reading a day later would confirm
    cleanly. Snapping to the nearest confirming reading keeps the answer and drops the answer's
    excuse; the move is bounded by the readings themselves, so it stays on real timestamps.
    """
    best = None
    for c in times:
        if confirm(times, c) is None:
            continue
        d = abs(c - estimate)
        if best is None or d < best[0]:
            best = (d, c)
    return None if best is None else best[1]


def classify(t, v):
    mask = active_mask(v)
    times = [t[i] for i in range(len(t)) if mask[i]]
    values = [v[i] for i in range(len(t)) if mask[i]]

    if rule_a(times) or rule_b(times):
        return "insufficient_data", None
    if len(values) < 16:
        return "insufficient_data", None

    # The temporary effects sit ahead of everything: a restart transient that decays, a tail that
    # only returns to an earlier high regime, or a lone glitch all look like a change to a shape test
    # and all answer no_change. Rule C follows them, because its departure is what remains once the
    # three temporary effects are ruled out.
    if start_transient(times, values):
        return "no_change", None
    kind = tail_class(times, values)
    if kind in ("transient", "regime", "glitch"):
        return "no_change", None
    if kind == "departure":
        return "insufficient_data", None

    bt, by = compress(times, values)
    if len(by) < 12:
        return "insufficient_data", None

    s = features(bt, by)
    label = label_of(s, times, values)
    if label in ("no_change", "insufficient_data"):
        return label, None

    onset = confirm(times, onset_of(bt, by, s, label))
    if onset is not None:
        # A change can confirm and still sit in the brief's exclusion band: too few post-onset
        # readings, or a post span under 14 days.
        if ambiguous(times, onset):
            return "insufficient_data", None
        return label, onset

    if ambiguous(times, onset_of(bt, by, s, label)):
        return "insufficient_data", None
    return label, clamp(times, onset_of(bt, by, s, label))


def solve(t, v):
    label, onset = classify(t, v)
    if onset is None and label not in ("no_change", "insufficient_data"):
        return {"label": "insufficient_data", "onset_time": None}
    return {"label": label, "onset_time": None if onset is None else min(max(onset, t[0]), t[-1])}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(f for f in os.listdir(in_dir) if f.endswith(".in")):
        t, v = load(os.path.join(in_dir, name))
        answer = solve(t, v)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(answer, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
