#!/usr/bin/env python3
"""
power_compare.py - compare a crank power meter against a smart trainer using
two exported FIT files (or CSVs), and estimate accuracy and lag.

Needs only numpy, pandas, scipy and matplotlib. FIT files are decoded by a
small built-in reader (no fitparse / fitdecode needed).

BASIC USE
    python3 power_compare.py --ref trainer.fit --test crank.fit

  --ref   the file you are comparing AGAINST (the trainer)
  --test  the file being checked (the crank power meter)

DIFFERENT TIMEZONES OR CLOCKS (--align)
  If the two files' timestamps differ by hours (timezone set differently, or a
  clock that is simply wrong), add --align. It first matches the shape of the
  two power traces (highs and lows together) to find the big offset, then runs
  the normal fine lag estimate on what is left. Both pairs are aligned
  separately when you also use --swap-ref / --swap-test.

SEPARATING CLOCK OFFSET FROM REAL LAG (recommended for the lag question)
  Two head units never have exactly the same clock, so a single pair of files
  gives "clock offset + device lag" combined. To split them, do the ride twice,
  swapping which head unit records which device, and pass the second pair too:

    python3 power_compare.py --ref trainer_A.fit --test crank_B.fit \
                             --swap-ref trainer_B.fit --swap-test crank_A.fit

  (Session 1: head unit A records the trainer, head unit B the crank.
   Session 2: A records the crank, B the trainer.)
  The average of the two shifts is the lag of the crank relative to the
  trainer; half the difference is the clock offset between the head units.

CSV input: columns timestamp (ISO text or epoch seconds), power, cadence.

OUTPUT (in --outdir, default ./power_compare_out)
  summary.txt, windows.csv, power_compare.png
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys

import numpy as np
import pandas as pd

FIT_EPOCH = 631065600  # 1989-12-31 00:00:00 UTC, in Unix seconds


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _decode_fit(path: str) -> pd.DataFrame:
    """Minimal FIT decoder: returns t (Unix s), power (W), cadence (rpm)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 12 or data[8:12] != b".FIT":
        raise ValueError(f"{path}: not a FIT file")
    hsize = data[0]
    dsize = struct.unpack_from("<I", data, 4)[0]
    end = min(len(data), hsize + dsize)
    pos = hsize
    defs: dict[int, tuple] = {}
    last_ts: int | None = None
    rows = []
    try:
        while pos < end:
            hdr = data[pos]
            pos += 1
            compressed = bool(hdr & 0x80)

            if not compressed and (hdr & 0x40):  # definition message
                local = hdr & 0x0F
                has_dev = bool(hdr & 0x20)
                endian = "big" if data[pos + 1] == 1 else "little"
                gmn = int.from_bytes(data[pos + 2:pos + 4], endian)
                nfields = data[pos + 4]
                pos += 5
                fields = []
                for _ in range(nfields):
                    fields.append((data[pos], data[pos + 1]))
                    pos += 3
                dev_size = 0
                if has_dev:
                    nd = data[pos]
                    pos += 1
                    for _ in range(nd):
                        dev_size += data[pos + 1]
                        pos += 3
                defs[local] = (gmn, endian, fields, dev_size)
                continue

            if compressed:
                local = (hdr >> 5) & 0x03
                off = hdr & 0x1F
            else:
                local = hdr & 0x0F
                off = None
            d = defs.get(local)
            if d is None:
                raise ValueError("data message before its definition")
            gmn, endian, fields, dev_size = d

            ts = None
            if off is not None and last_ts is not None:
                base = last_ts & ~0x1F
                ts = base + off if off >= (last_ts & 0x1F) else base + off + 0x20
                last_ts = ts
            power = cad = None
            for num, size in fields:
                raw = data[pos:pos + size]
                pos += size
                if size not in (1, 2, 4):
                    continue
                val = int.from_bytes(raw, endian)
                invalid = val == (1 << (8 * size)) - 1
                if num == 253 and size == 4 and val >= 0x10000000:
                    ts = last_ts = val
                elif gmn == 20 and not invalid:
                    if num == 7:
                        power = val
                    elif num == 4:
                        cad = val
            pos += dev_size

            if gmn == 20 and ts is not None and (power is not None or cad is not None):
                rows.append((ts + FIT_EPOCH, power, cad))
    except (IndexError, ValueError, struct.error) as exc:
        print(f"warning: {path}: stopped reading early ({exc})", file=sys.stderr)

    df = pd.DataFrame(rows, columns=["t", "power", "cadence"], dtype=float)
    if df.empty:
        raise ValueError(f"{path}: no power/cadence records found")
    return df


def _load_csv(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    tcol = next((c for c in ("timestamp", "time", "t") if c in raw.columns), None)
    if tcol is None or "power" not in raw.columns:
        raise ValueError(f"{path}: CSV needs 'timestamp' and 'power' columns")
    if pd.api.types.is_numeric_dtype(raw[tcol]):
        t = raw[tcol].astype(float)
    else:
        t = pd.to_datetime(raw[tcol], utc=True).astype("int64") / 1e9
    return pd.DataFrame({
        "t": t,
        "power": pd.to_numeric(raw["power"], errors="coerce"),
        "cadence": pd.to_numeric(raw["cadence"], errors="coerce")
        if "cadence" in raw.columns else np.nan,
    })


def load_activity(path: str) -> pd.DataFrame:
    df = _load_csv(path) if path.lower().endswith(".csv") else _decode_fit(path)
    df = (df.dropna(subset=["t"]).drop_duplicates("t", keep="last")
            .sort_values("t").reset_index(drop=True))
    return df


# --------------------------------------------------------------------------
# Resampling and lag
# --------------------------------------------------------------------------
def resample(df: pd.DataFrame, col: str, grid: np.ndarray, max_gap: float) -> np.ndarray:
    """Linear interpolation onto grid; NaN where samples are further apart than max_gap."""
    ok = df[col].notna().values
    t = df["t"].values[ok]
    y = df[col].values[ok]
    if len(t) < 2:
        return np.full(grid.shape, np.nan)
    out = np.interp(grid, t, y, left=np.nan, right=np.nan)
    idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    out[(t[idx] - t[idx - 1]) > max_gap] = np.nan
    return out


def estimate_shift(ref: pd.DataFrame, test: pd.DataFrame, max_lag: float, dt: float = 0.1):
    """
    Shift (s) such that test(t) ~ ref(t - shift): positive = test timestamps
    are later than the matching ref samples. Includes any clock offset.
    Returns (shift, lags, r, r_peak).
    """
    t0 = max(ref["t"].min(), test["t"].min()) + max_lag
    t1 = min(ref["t"].max(), test["t"].max()) - max_lag
    if t1 - t0 < 120:
        raise ValueError("Files overlap by less than ~2 minutes (plus search window); "
                         "check they cover the same ride, or reduce --max-lag.")
    grid = np.arange(t0 - max_lag, t1 + max_lag, dt)
    a = resample(ref, "power", grid, 5.0)
    b = resample(test, "power", grid, 5.0)
    a = np.where(np.isnan(a), np.nanmean(a), a)
    b = np.where(np.isnan(b), np.nanmean(b), b)
    a -= a.mean()
    b -= b.mean()
    K = int(round(max_lag / dt))
    n = len(a)
    ks = np.arange(-K, K + 1)
    r = np.empty(len(ks))
    for i, k in enumerate(ks):
        if k >= 0:
            x, y = b[k:], a[:n - k]
        else:
            x, y = b[:n + k], a[-k:]
        den = np.linalg.norm(x) * np.linalg.norm(y)
        r[i] = float(np.dot(x, y) / den) if den > 0 else 0.0
    i = int(np.argmax(r))
    delta = 0.0
    if 0 < i < len(r) - 1:
        den = r[i - 1] - 2 * r[i] + r[i + 1]
        if den != 0:
            delta = 0.5 * (r[i - 1] - r[i + 1]) / den
    shift = (ks[i] + delta) * dt
    return shift, ks * dt, r, float(r[i])


def coarse_align(ref: pd.DataFrame, test: pd.DataFrame, max_offset: float):
    """
    Find a large timestamp offset (e.g. a timezone or wrong-clock difference of
    hours) by matching the shape of the two power traces, highs and lows together.
    Uses an overlap-normalised cross-correlation at 1 Hz over every possible
    offset. Returns (shift_seconds, correlation); same sign convention as
    estimate_shift (positive = test stamped later than ref).
    """
    from scipy.signal import correlate, correlation_lags

    def series(df):
        t0 = math.ceil(df["t"].min())
        grid = np.arange(t0, math.floor(df["t"].max()) + 1, 1.0)
        y = resample(df, "power", grid, 5.0)
        y = np.where(np.isnan(y), np.nanmean(y), y)
        return t0, y - y.mean()

    t_r0, a = series(ref)
    t_t0, b = series(test)
    na, nb = len(a), len(b)
    d = correlation_lags(nb, na, mode="full")           # d = j - i (test index minus ref index)
    c = correlate(b, a, mode="full", method="fft")
    lo = np.maximum(0, -d)
    hi = np.minimum(na, nb - d)
    n_ov = hi - lo
    min_ov = max(120, int(0.5 * min(na, nb)))
    ok = n_ov >= min_ov
    ca = np.concatenate([[0.0], np.cumsum(a ** 2)])
    cb = np.concatenate([[0.0], np.cumsum(b ** 2)])
    ok &= (hi > lo)
    lo_c, hi_c = np.clip(lo, 0, na), np.clip(hi, 0, na)
    ea = ca[hi_c] - ca[lo_c]
    jlo, jhi = np.clip(lo + d, 0, nb), np.clip(hi + d, 0, nb)
    eb = cb[jhi] - cb[jlo]
    shift_s = d + t_t0 - t_r0                              # seconds
    ok &= (np.abs(shift_s) <= max_offset) & (ea > 0) & (eb > 0)
    if not ok.any():
        raise ValueError("--align: no offset within --max-offset-h gives enough overlap")
    r = np.full(len(d), -np.inf)
    r[ok] = c[ok] / np.sqrt(ea[ok] * eb[ok])
    i = int(np.argmax(r))
    return float(shift_s[i]), float(r[i])


# --------------------------------------------------------------------------
# Accuracy analysis
# --------------------------------------------------------------------------
def aligned_series(ref, test, shift):
    tg = np.arange(math.ceil(ref["t"].min()), math.floor(ref["t"].max()) + 1, 1.0)
    p_ref = resample(ref, "power", tg, 3.0)
    p_test = resample(test, "power", tg + shift, 3.0)
    c_ref = resample(ref, "cadence", tg, 3.0)
    c_test = resample(test, "cadence", tg + shift, 3.0)
    cad = np.nanmean(np.vstack([c_ref, c_test]), axis=0) if (
        np.isfinite(c_ref).any() or np.isfinite(c_test).any()) else np.full(tg.shape, np.nan)
    return tg, p_ref, p_test, cad


def build_windows(tg, p_ref, p_test, cad, window, cv_max, min_power, min_cad):
    rows = []
    for s in range(0, len(tg) - window + 1, window):
        a, b, c = p_ref[s:s + window], p_test[s:s + window], cad[s:s + window]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 0.9 * window:
            continue
        ma, mb = a[ok].mean(), b[ok].mean()
        if ma < min_power or mb <= 0:
            continue
        cva, cvb = a[ok].std() / ma, b[ok].std() / mb
        if max(cva, cvb) > cv_max:
            continue
        mc = np.nanmean(c) if np.isfinite(c).any() else np.nan
        if np.isfinite(mc) and mc < min_cad:
            continue
        rows.append(dict(start_s=tg[s] - tg[0], elapsed_min=(tg[s] - tg[0]) / 60.0,
                         ref_w=ma, test_w=mb, ratio=mb / ma, cadence=mc,
                         cv_ref=cva, cv_test=cvb))
    return pd.DataFrame(rows)


def peak_table(p_ref, p_test, durations=(1, 5, 10, 20)):
    out = []
    for d in durations:
        pr = pd.Series(p_ref).rolling(d, min_periods=d).mean().max()
        pt = pd.Series(p_test).rolling(d, min_periods=d).mean().max()
        out.append((d, pr, pt, pt / pr if pr and np.isfinite(pr) and pr > 0 else np.nan))
    return out


def _pct(x):
    return (x - 1.0) * 100.0


def analyse(ref, test, shift, args, lines):
    from scipy import stats

    tg, p_ref, p_test, cad = aligned_series(ref, test, shift)
    w = build_windows(tg, p_ref, p_test, cad, args.window, args.cv, args.min_power, args.min_cadence)

    lines.append("")
    lines.append("=== ACCURACY (steady-state windows) ===")
    lines.append(f"Windows: {args.window}s, coefficient of variation <= {args.cv:.0%}, "
                 f"mean power >= {args.min_power:.0f} W")
    if len(w) < 3:
        lines.append(f"Only {len(w)} usable window(s). Do longer steady blocks "
                     "(3-5 min each) or relax --cv / --window.")
        return w, (tg, p_ref, p_test, cad)

    lines.append(f"Usable windows: {len(w)}  (power range {w.ref_w.min():.0f}-{w.ref_w.max():.0f} W)")
    med = w.ratio.median()
    wtd = w.test_w.sum() / w.ref_w.sum()
    lines.append(f"Crank vs trainer, median window ratio: {med:.4f}  ({_pct(med):+.2f}%)")
    lines.append(f"Crank vs trainer, power-weighted ratio: {wtd:.4f}  ({_pct(wtd):+.2f}%)")
    lines.append(f"Window-to-window scatter (1 SD of ratio): {w.ratio.std() * 100:.2f}%  "
                 f"(IQR {_pct(w.ratio.quantile(.25)):+.2f}% to {_pct(w.ratio.quantile(.75)):+.2f}%)")

    # linearity
    if w.ref_w.max() - w.ref_w.min() >= 50 and len(w) >= 4:
        sl, ic, lo, hi = stats.theilslopes(w.test_w.values, w.ref_w.values)
        lines.append("")
        lines.append(f"Linearity fit (robust): crank = {sl:.4f} x trainer + {ic:+.1f} W")
        for p in (100, 200, 300, 400, 500, 700):
            if w.ref_w.min() * 0.9 <= p <= w.ref_w.max() * 1.1:
                lines.append(f"   at {p:>3d} W trainer -> crank reads {(sl * p + ic) / p:.4f} "
                             f"({_pct((sl * p + ic) / p):+.2f}%)")
        if abs(sl / med - 1) > 0.01:
            lines.append("   Slope differs from the overall ratio by >1%: the error changes with "
                         "power level, which a constant drivetrain loss would not do.")
        else:
            lines.append("   Slope matches the overall ratio: the difference is a constant "
                         "scale factor, not a power-dependent error.")

    # by power
    lines.append("")
    lines.append("By trainer power:")
    edges = [0, 100, 150, 200, 250, 300, 350, 400, 500, 600, 800, 1e5]
    w["pbin"] = pd.cut(w.ref_w, edges)
    for b, g in w.groupby("pbin", observed=True):
        if len(g):
            lines.append(f"   {str(b):>14s} W  n={len(g):>3d}  median ratio {g.ratio.median():.4f} "
                         f"({_pct(g.ratio.median()):+.2f}%)")

    # by cadence
    if w.cadence.notna().sum() >= 4:
        lines.append("")
        lines.append("By cadence (confounded with power level unless you held power constant):")
        cedges = list(range(0, 181, 20))
        w["cbin"] = pd.cut(w.cadence, cedges)
        for b, g in w.groupby("cbin", observed=True):
            if len(g):
                lines.append(f"   {str(b):>12s} rpm  n={len(g):>3d}  median ratio "
                             f"{g.ratio.median():.4f} ({_pct(g.ratio.median()):+.2f}%)")

    # drift
    if len(w) >= 6 and w.elapsed_min.max() - w.elapsed_min.min() >= 15:
        sl, ic, _, _ = stats.theilslopes(w.ratio.values, w.elapsed_min.values)
        lines.append("")
        lines.append(f"Drift over the session: {sl * 10 * 100:+.2f}% per 10 min "
                     "(zero-offset or temperature drift shows up here, mostly at low power)")

    # peaks
    lines.append("")
    lines.append("=== PEAK POWER (whole file, after alignment) ===")
    lines.append("   duration   trainer     crank    ratio")
    for d, pr, pt, ratio in peak_table(p_ref, p_test):
        lines.append(f"   {d:>4d} s   {pr:>7.0f} W {pt:>7.0f} W   {ratio:.3f}")
    lines.append("   (1 s peaks are smeared by per-revolution averaging and 1 Hz recording, "
                 "and by the trainer's own smoothing; differences are larger here than in steady state.)")
    return w, (tg, p_ref, p_test, cad)


# --------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------
def make_plot(path, tg, p_ref, p_test, w, lags, r, shift):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#257de0", "#f47230"
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True})
    fig, ax = plt.subplots(3, 2, figsize=(12, 11), facecolor="white")
    ax = ax.ravel()
    mins = (tg - tg[0]) / 60.0

    ax[0].plot(mins, p_ref, color=BLUE, lw=1, label="Trainer (reference)")
    ax[0].plot(mins, p_test, color=ORANGE, lw=1, label="Crank (test), time-aligned")
    ax[0].set(title="Power, aligned", xlabel="Elapsed (min)", ylabel="Power (W)")
    ax[0].legend(frameon=False, loc="upper right")

    ax[1].plot(lags, r, color=BLUE, lw=1.5)
    ax[1].axvline(shift, color=ORANGE, lw=1.5, ls="--")
    ax[1].set(title=f"Fine alignment (peak at {shift:+.2f} s after any --align)", xlabel="Residual shift of crank vs trainer (s)",
              ylabel="Correlation")

    if len(w):
        lim = max(w.ref_w.max(), w.test_w.max()) * 1.05
        ax[2].plot([0, lim], [0, lim], color=MUTED, lw=1, ls=":", label="1:1")
        ax[2].scatter(w.ref_w, w.test_w, s=28, color=ORANGE, edgecolor="white", linewidth=1)
        ax[2].set(title="Steady-state window means", xlabel="Trainer (W)", ylabel="Crank (W)",
                  xlim=(0, lim), ylim=(0, lim))
        ax[2].legend(frameon=False, loc="upper left")

        ax[3].axhline(1.0, color=MUTED, lw=1, ls=":")
        ax[3].scatter(w.ref_w, w.ratio, s=28, color=ORANGE, edgecolor="white", linewidth=1)
        ax[3].set(title="Ratio vs power (crank / trainer)", xlabel="Trainer (W)", ylabel="Ratio")

        if w.cadence.notna().any():
            ax[4].axhline(1.0, color=MUTED, lw=1, ls=":")
            ax[4].scatter(w.cadence, w.ratio, s=28, color=ORANGE, edgecolor="white", linewidth=1)
        ax[4].set(title="Ratio vs cadence", xlabel="Cadence (rpm)", ylabel="Ratio")

        ax[5].axhline(1.0, color=MUTED, lw=1, ls=":")
        ax[5].scatter(w.elapsed_min, w.ratio, s=28, color=ORANGE, edgecolor="white", linewidth=1)
        ax[5].set(title="Ratio vs time (drift)", xlabel="Elapsed (min)", ylabel="Ratio")
    else:
        for a in ax[2:]:
            a.text(0.5, 0.5, "No usable steady-state windows", ha="center", va="center",
                   transform=a.transAxes, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def find_shift(ref, test, args, lines, label=""):
    """Optional coarse alignment, then fine lag. Returns (total, fine, coarse, lags, r, rmax)."""
    coarse = 0.0
    if args.align:
        coarse, rc = coarse_align(ref, test, args.max_offset_h * 3600.0)
        hours = coarse / 3600.0
        lines.append(f"{label}Coarse alignment: crank timestamps are {coarse:+.0f} s ({hours:+.2f} h) "
                     f"from the trainer's (correlation {rc:.3f})")
        near = round(hours * 2) / 2
        if abs(coarse) > 60 and abs(coarse - near * 3600) < 15:
            lines.append(f"   That is within 15 s of {near:+.1f} h, which looks like a timezone/local-time "
                         f"setting; the remaining {coarse - near * 3600:+.1f} s is clock offset plus lag.")
        if rc < 0.7:
            lines.append("   WARNING: weak match. Check both files cover the same ride.")
        test = test.assign(t=test["t"] - coarse)
    try:
        fine, lags, r, rmax = estimate_shift(ref, test, args.max_lag)
    except ValueError as exc:
        if not args.align:
            raise ValueError(f"{exc} If the two devices have different timezones or clocks, "
                             "run again with --align.") from None
        raise
    return coarse + fine, fine, coarse, lags, r, rmax


def describe(df, name, lines):
    dts = np.diff(df["t"].values)
    med = float(np.median(dts)) if len(dts) else float("nan")
    dur = (df["t"].max() - df["t"].min()) / 60
    lines.append(f"{name}: {len(df)} records, {dur:.1f} min, median sample interval {med:.2f} s, "
                 f"power present {df.power.notna().mean():.0%}")
    if med > 1.5:
        lines.append(f"   WARNING: {name} is recorded slower than 1 Hz. Set the head unit to "
                     "1-second recording (not smart recording), or lag estimates will be coarse.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="trainer file (reference)")
    ap.add_argument("--test", required=True, help="crank power meter file (being tested)")
    ap.add_argument("--swap-ref", help="session 2 trainer file (head units swapped)")
    ap.add_argument("--swap-test", help="session 2 crank file (head units swapped)")
    ap.add_argument("--align", action="store_true",
                    help="first align the files by matching the power traces' highs and lows; "
                         "use when the devices' timestamps differ by more than ~30 s (timezones, wrong clock)")
    ap.add_argument("--max-offset-h", type=float, default=26.0,
                    help="largest offset --align will consider, in hours (default 26)")
    ap.add_argument("--max-lag", type=float, default=30.0, help="fine search +/- this many seconds (default 30)")
    ap.add_argument("--window", type=int, default=30, help="steady window length in s (default 30)")
    ap.add_argument("--cv", type=float, default=0.08, help="max power variation within a window (default 0.08)")
    ap.add_argument("--min-power", type=float, default=60.0)
    ap.add_argument("--min-cadence", type=float, default=30.0)
    ap.add_argument("--outdir", default="power_compare_out")
    args = ap.parse_args()
    if bool(args.swap_ref) != bool(args.swap_test):
        ap.error("--swap-ref and --swap-test must be given together")

    os.makedirs(args.outdir, exist_ok=True)
    lines = ["POWER METER COMPARISON", "======================"]
    ref, test = load_activity(args.ref), load_activity(args.test)
    describe(ref, "Trainer", lines)
    describe(test, "Crank  ", lines)

    lines += ["", "=== TIMING ==="]
    shift, fine, coarse, lags, r, rmax = find_shift(ref, test, args, lines)
    lines.append(f"Best alignment: crank timestamps are {shift:+.2f} s relative to trainer "
                 f"(fine-alignment correlation {rmax:.3f})")
    lines.append("   Positive = crank data arrives/is stamped later. This number is timezone (if any) "
                 "+ clock offset + device lag, all combined.")
    if rmax < 0.8:
        lines.append("   WARNING: low correlation. Are these files from the same session?")
    if abs(abs(shift) - args.max_lag) < 0.5:
        lines.append("   WARNING: peak is at the edge of the search range; increase --max-lag.")

    if args.swap_ref:
        ref2, test2 = load_activity(args.swap_ref), load_activity(args.swap_test)
        shift2, _, _, _, _, rmax2 = find_shift(ref2, test2, args, lines, "Swapped session: ")
        lag = (shift + shift2) / 2
        clk = (shift - shift2) / 2
        lines += ["",
                  f"Swapped session total shift: {shift2:+.2f} s (correlation {rmax2:.3f})",
                  f"Crank lag relative to trainer (clock offset cancelled): {lag:+.2f} s",
                  f"Timestamp offset between head units (timezone + clock; unit recording the crank in session 1 minus the one recording the trainer): {clk:+.2f} s",
                  "   Assumes the head units add the same delay to either sensor type, and that "
                  "the lag is the same in both sessions."]
    else:
        lines.append("   To separate the two, repeat with the head units swapped and use "
                     "--swap-ref / --swap-test.")

    w, (tg, p_ref, p_test, cad) = analyse(ref, test, shift, args, lines)
    lines += ["", "Reading the numbers: a crank meter usually reads a little above a rear-wheel "
              "trainer because of drivetrain loss, so look first at whether the ratio is constant "
              "across power, cadence and time. Nominal specs are +/-1% (crank) and +/-2% (trainer), "
              "so differences within about 3% are not distinguishable without a third reference."]

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write(text + "\n")
    if len(w):
        w.drop(columns=[c for c in ("pbin", "cbin") if c in w.columns]).to_csv(
            os.path.join(args.outdir, "windows.csv"), index=False)
    make_plot(os.path.join(args.outdir, "power_compare.png"), tg, p_ref, p_test, w, lags, r, fine)
    print(f"\nWrote summary.txt, windows.csv and power_compare.png to {args.outdir}/")


if __name__ == "__main__":
    main()
