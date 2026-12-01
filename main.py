"""Vibration Trend Classification and Onset Estimation (make.fun bounty).

Reads .in files (UTF-8 JSON: {"timestamps": [...], "values": [...]}) from
MAKEFUN_INPUT_DIR (default /input) and writes .out files (UTF-8 JSON:
{"label": ..., "onset_time": ...}) to MAKEFUN_OUTPUT_DIR (default /output).

Python 3.13 standard library only. Deterministic: no clock reads, no
randomness; two runs write identical bytes.

Approach
--------
1. Separate "active" readings from low "inactive" floor readings. The
   floor is a tight cluster near zero; the active signal sits far above
   it. We find the largest multiplicative gap in the sorted values in the
   lower half and split there when the lower cluster is genuinely a floor
   (its median is < 15% of the 70th percentile, so a step's lower plateau
   is never mistaken for a floor). If there is no clean gap but the
   minimum is far below the median, fall back to a threshold of 3x the
   median of the lowest decile. If neither applies, every reading is
   active.
2. Apply the insufficient_data rules A (fewer than 15 active readings)
   and B (active span under 14 days).
3. Change detection compares NEARBY windows, not a global baseline, so
   slow drift never counts as a change: for each candidate index the
   median of the next 8 active readings must exceed the median of the
   previous 8 by more than 10% of the pre level (and 1.5 robust sigma).
   The new level must also persist into the following 8 readings, so a
   brief restart transient (which decays back) is rejected. A candidate
   whose post level merely returns to an earlier sustained level is a
   regime return, not a change, and is skipped. A candidate that passes
   the level test and meets the confirmed-change requirements (>= 6
   active readings strictly before it spanning >= 10 days, >= 7 at or
   after it spanning >= 14 days) is the change region. A level test that
   passes but fails only on the post side (a clear departure confined
   to the tail, with no long sampling gap in between) is rule C ->
   insufficient_data; a candidate failing only on the pre side (an early
   transient) is ignored.
4. A smoothed-peak fallback catches short spikes the window test can
   miss: the centered rolling median (window 5) must clear the early
   baseline by 25% (and 3 sigma) for a run spanning >= 2 days or >= 6
   readings.
5. The onset is refined from the change region: the pre-change level is
   the median of the readings just before the region, and the onset is
   the first reading above that level by 8% whose following 5 readings
   stay above it, walking back over immediately preceding elevated
   readings. Smoothing plus the persistence requirement keep single
   noise readings and glitches from becoming the onset.
6. Shape from the smoothed series against the pre-change level: a peak
   far above baseline whose end level recovered at least half the peak
   rise -> spike_recovery; an end level far above baseline -> step or
   sustained rise by how fast the series reaches 90% of the end level
   relative to the post-onset span (threshold 0.35).
"""

import json
import os
from statistics import median


def detect_active(ts, vs):
    """Return a list of booleans: True when the reading is active.

    ts and vs are parallel lists, ts strictly increasing.
    """
    n = len(vs)
    sv = sorted(vs)
    med = median(vs)
    p70 = sv[int(0.7 * (n - 1))]
    # Largest multiplicative gap in the lower half (upper value <= median).
    best = None
    for j in range(n - 1):
        a, b = sv[j], sv[j + 1]
        if a <= 0 or b > med:
            continue
        r = b / a
        if best is None or r > best[0]:
            best = (r, j, a, b)
    if best is not None and best[0] >= 2.0:
        _, j, a, b = best
        floor_vals = sv[: j + 1]
        # The lower cluster must be a genuine floor: far below the bulk.
        if median(floor_vals) < 0.15 * p70:
            thr = (a + b) / 2.0
            return [v > thr for v in vs]
    # Fallback: a tight low cluster with no clean gap.
    k = max(1, n // 10)
    f = median(sv[:k])
    if f < 0.25 * med:
        thr = 3.0 * f
        return [v > thr for v in vs]
    return [True] * n


def rolling_median(vals, k=5):
    """Centered rolling median; edges use the available window."""
    n = len(vals)
    h = k // 2
    out = []
    for i in range(n):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > n:
            hi = n
        out.append(median(vals[lo:hi]))
    return out


def _percentile(sorted_vals, q):
    """Linear-interpolation percentile of an already sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _diff_sigma(vals):
    """Robust noise sigma from successive differences (drift-insensitive).

    For white noise, median(|diff|) / 0.6745 / sqrt(2) estimates sigma;
    a slow drift contributes almost nothing to the differences.
    """
    if len(vals) < 3:
        return 0.0
    diffs = sorted(abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1))
    mad = median(diffs)
    if mad <= 0:
        return 0.0
    return mad / 0.6745 / 1.4142135623730951


def classify(ts, vs):
    """Return (label, onset_time or None)."""
    act = detect_active(ts, vs)
    ats = [t for t, a in zip(ts, act) if a]
    avs = [v for v, a in zip(vs, act) if a]
    n = len(ats)
    if n == 0:
        return "insufficient_data", None
    # Rule A: fewer than 15 active readings.
    if n < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    sm = rolling_median(avs, 5)
    sigma = _diff_sigma(avs)
    if sigma <= 0:
        sigma = 0.02 * median(avs)

    W = 8
    # Trailing 8-reading medians, and a prefix maximum of the sustained
    # level over 16 consecutive readings: sustained[k] is the lower of
    # two adjacent 8-medians, so a brief transient can never set it.
    m8 = [median(avs[k:min(n, k + W)]) for k in range(n)]
    sustained = []
    best = 0.0
    for k in range(n):
        if k + W < n:
            s = m8[k] if m8[k] < m8[k + W] else m8[k + W]
            if s > best:
                best = s
        sustained.append(best)

    def is_return(i, post_med):
        """True when post_med merely returns to an earlier sustained level.

        The earlier level must have held for 16 consecutive readings
        (the lower of two adjacent 8-medians, via the sustained prefix
        maximum), so a brief restart transient or a few wander peaks
        never qualify -- only a recurring operating level does. The
        5% margin covers the noise in a median of 8; a genuine return
        sits at the earlier level, while a new step clears it.
        """
        if i - 2 * W < 0:
            return False
        return post_med <= 1.05 * sustained[i - 2 * W]

    def confirmed(i):
        """The confirmed-change requirements at candidate index i."""
        if i < 6 or n - i < 7:
            return False
        if ats[i - 1] - ats[0] < 10.0:
            return False
        if ats[-1] - ats[i] < 14.0:
            return False
        return True

    def post_side_fails(i):
        """True when only the post side of confirmation fails at i."""
        if i < 6 or ats[i - 1] - ats[0] < 10.0:
            return False
        return n - i < 7 or ats[-1] - ats[i] < 14.0

    # Big-change path: when the end level is far above the early
    # baseline, the baseline's low-frequency wander can be as large as
    # a small step, so the window scan fires on the wander. Walk back
    # from the midpoint crossing instead: from where the smoothed
    # series first reaches halfway between baseline and end level,
    # step back while it stays above its own recent local level.
    onset_idx = None
    level = None
    b_early = median(avs[:min(15, n)])
    b_far = median(avs[max(0, n - max(5, n // 4)):])
    if b_far > b_early * 1.4:
        mid = (b_early + b_far) / 2.0
        j0 = None
        for j in range(n):
            if sm[j] >= mid:
                j0 = j
                break
        if j0 is not None:
            j = j0
            while j > 0:
                loc = median(avs[max(0, j - 10):j]) if j >= 3 else b_early
                if sm[j] > loc * 1.08:
                    j -= 1
                else:
                    break
            cand = min(j + 1, j0)
            lvl = (median(avs[max(0, cand - 10):cand])
                   if cand >= 3 else b_early)
            post = sm[cand:]
            frac = (sum(1 for x in post if x >= lvl * 1.15) / len(post)
                    if post else 0.0)
            # The departure must persist to the end (a recurring level
            # that later drops back is not a change) and meet the
            # confirmed-change requirements.
            if confirmed(cand) and frac >= 0.7:
                onset_idx = cand
                level = lvl

    region = None
    tail_departure = False

    # Primary scan: nearby-window level shift, persistent afterwards.
    for i in range(6, n - 1):
        pre = avs[max(0, i - W):i]
        post = avs[i:min(n, i + W)]
        if len(post) < 2:
            continue
        pre_med = median(pre)
        post_med = median(post)
        if post_med - pre_med <= max(0.10 * pre_med, 1.5 * sigma):
            continue
        if is_return(i, post_med):
            continue
        if confirmed(i):
            # Persistence: the level after the post window must still
            # be up, else this was a brief transient, not a change.
            nxt = avs[i + W:min(n, i + 2 * W)]
            if len(nxt) >= 3 and median(nxt) <= pre_med * 1.08:
                continue
            region = i
            break
        if post_side_fails(i):
            # A clear departure confined to the tail (rule C), unless
            # the pre/post windows are split by a long sampling gap
            # (then it is drift across the gap, not a departure).
            if i > 0 and ats[i] - ats[i - 1] <= 14.0:
                tail_departure = True

    # Secondary scan: short spike the window test can miss. The smoothed
    # series must clear the early baseline by a wide margin for a run
    # spanning >= 2 days or >= 6 readings.
    if region is None:
        m0 = min(15, n)
        head = sorted(avs[:m0])
        b0 = median(head)
        p25 = _percentile(head, 0.25)
        sig0 = (b0 - p25) / 0.6745
        if sig0 <= 0:
            sig0 = sigma
        thr = b0 + max(3.0 * sig0, 0.25 * b0)
        j = 0
        while j < n:
            if sm[j] <= thr:
                j += 1
                continue
            # All smoothed readings above thr within the next 14 days
            # (a single noise dip must not split the run).
            hi_idx = [k for k in range(j, n)
                      if ats[k] <= ats[j] + 14.0 and sm[k] > thr]
            run = len(hi_idx)
            span = ats[hi_idx[-1]] - ats[hi_idx[0]] if run > 0 else 0.0
            if run >= 3 and (span >= 1.5 or run >= 6):
                if confirmed(j):
                    region = j
                    break
                if post_side_fails(j):
                    if j > 0 and ats[j] - ats[j - 1] <= 14.0:
                        tail_departure = True
            j = hi_idx[-1] + 1 if hi_idx else j + 1

    if region is None and onset_idx is None:
        if tail_departure:
            return "insufficient_data", None
        return "no_change", None

    if onset_idx is None:
        # Refine the onset: first persistently elevated reading near the
        # region, against the pre-change level (the 8 readings immediately
        # before the region, so a nearby operating level is the baseline,
        # not a much earlier lower block).
        lo = max(0, region - 8)
        hi = region
        level = median(avs[lo:hi])
        cross = level * 1.08
        cand_idx = None
        for j in range(region, n):
            if avs[j] <= cross:
                continue
            nxt = avs[j:min(n, j + 5)]
            if len(nxt) >= 3 and median(nxt) <= cross:
                continue
            cand_idx = j
            break
        if cand_idx is None:
            cand_idx = region
        # Walk back over immediately preceding elevated readings.
        steps = 0
        while cand_idx > 0 and steps < 20 and avs[cand_idx - 1] > cross:
            cand_idx -= 1
            steps += 1
        if not confirmed(cand_idx):
            cand_idx = region
        onset_idx = cand_idx

    onset_t = ats[onset_idx]
    post_span = ats[-1] - onset_t

    # Shape from the smoothed series against the pre-change level.
    tail = avs[max(0, n - max(5, n // 4)):]
    b1 = median(tail)
    peak = max(sm[onset_idx:])
    peak_rise = peak - level
    end_rise = b1 - level
    big = max(2.5 * sigma, 0.10 * level)
    if peak_rise > big and end_rise < 0.5 * peak_rise:
        # Rose a lot, then came back (at least half the way).
        return "spike_recovery", onset_t
    if end_rise > big:
        # Rose and stayed up: step or sustained rise. The step finishes
        # its rise quickly; the sustained rise keeps climbing.
        target = level + 0.9 * end_rise
        t90 = None
        for j in range(onset_idx, n):
            if sm[j] >= target:
                t90 = ats[j]
                break
        if t90 is None:
            t90 = ats[-1]
        rise_dur = t90 - onset_t
        if rise_dur / post_span < 0.35:
            return "step_stable", onset_t
        return "sustained_rise", onset_t
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out))
            f.write("\n")


if __name__ == "__main__":
    main()
