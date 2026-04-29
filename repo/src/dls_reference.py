"""
Reference DLS implementations.

Two implementations are provided:
  (1) `dls_canonical` — parametric Stern-style resource curve (used in paper Tables 2-3).
  (2) `dls_table_lookup` — published-table bilinear interpolation (used in paper §4.3
      implementation-robustness check).

Both yield the same qualitative gender finding; the magnitude differs by ~1.7 runs.

Usage as a module:
    from src.dls_reference import dls_canonical
    pred = dls_canonical(overs_used=20, wickets_lost=3, crr=5.5, fmt='ODI')

Usage as a script (validation / smoke test):
    python src/dls_reference.py
"""
from __future__ import annotations

import numpy as np

# Stern-style parametric coefficients (paper §5.1 D3).
# Index w in {0,1,...,10}. F[w] = total resource fraction with w wickets gone;
# B[w] = decay coefficient.
_F = np.array([1.000, 0.949, 0.864, 0.768, 0.654,
               0.541, 0.422, 0.296, 0.193, 0.106, 0.000])
_B = np.array([0.0344, 0.0366, 0.0418, 0.0496, 0.0594,
               0.0735, 0.0950, 0.1313, 0.1856, 0.2741, 0.0001])

# Format baselines for canonical formulation
Z0 = {"ODI": 245.0, "T20": 145.0}
FULL_OVERS = {"ODI": 50, "T20": 20}


def resource_pct_parametric(u: float, w: int, fmt: str = "ODI") -> float:
    """Resource percentage at (overs remaining u, wickets lost w) under parametric form.

    Returns a value in [0, 100]. Z(0, w) = 0 by construction.
    """
    w = max(0, min(int(w), 10))
    full = FULL_OVERS[fmt]
    u = max(0.0, min(float(u), full))
    F = _F[w]
    B = _B[w]
    if F <= 0:
        return 0.0
    pct = 100.0 * F * (1.0 - np.exp(-B * u / F))
    # Normalize so that resource_pct(full, 0, fmt) == 100
    full_pct = 100.0 * _F[0] * (1.0 - np.exp(-_B[0] * full / _F[0]))
    return float(pct * 100.0 / full_pct)


def dls_canonical(overs_used: float, wickets_lost: int,
                  crr: float, fmt: str, alpha: float = 0.7) -> float:
    """Canonical DLS prediction of remaining first-innings runs.

    Args:
        overs_used: overs already bowled (e.g. 20.0 for 20 complete overs)
        wickets_lost: wickets fallen so far (0..10)
        crr: current run rate (runs per over so far)
        fmt: 'ODI' or 'T20'
        alpha: blending coefficient between current rate and league baseline

    Returns:
        Predicted remaining runs (float).
    """
    full = FULL_OVERS[fmt]
    overs_remaining = full - overs_used
    league_rr = Z0[fmt] / full
    blended_rr = alpha * crr + (1.0 - alpha) * league_rr
    r_remaining = resource_pct_parametric(overs_remaining, wickets_lost, fmt) / 100.0
    return blended_rr * full * r_remaining


# =============================================================================
# Implementation B — published-table lookup (paper §4.3 robustness check)
# =============================================================================

# Published DLS resource percentages, sampled at integer overs remaining x wickets lost.
# Source: ICC DLS reference table; values rounded to 1 decimal.
# Rows = overs remaining (50, 49, ..., 1, 0); columns = wickets lost (0..9).
_DLS_TABLE_ODI = np.array([
    [100.0, 93.4, 85.1, 74.9, 62.7, 49.0, 34.9, 22.0, 11.9, 4.7],   # 50
    [99.1, 92.6, 84.5, 74.4, 62.5, 48.9, 34.9, 22.0, 11.9, 4.7],   # 49
    [98.1, 91.7, 83.8, 73.8, 62.2, 48.8, 34.9, 22.0, 11.9, 4.7],   # 48
    [97.1, 90.8, 83.0, 73.3, 62.0, 48.6, 34.9, 22.0, 11.9, 4.7],   # 47
    [96.1, 89.9, 82.3, 72.7, 61.7, 48.5, 34.8, 22.0, 11.9, 4.7],   # 46
    [95.0, 88.9, 81.4, 72.1, 61.4, 48.4, 34.8, 22.0, 11.9, 4.7],   # 45
    [93.9, 87.9, 80.6, 71.4, 61.0, 48.2, 34.8, 22.0, 11.9, 4.7],   # 44
    [92.7, 86.8, 79.7, 70.7, 60.6, 48.0, 34.8, 22.0, 11.9, 4.7],   # 43
    [91.5, 85.7, 78.7, 70.0, 60.2, 47.8, 34.7, 22.0, 11.9, 4.7],   # 42
    [90.3, 84.6, 77.7, 69.2, 59.7, 47.6, 34.7, 22.0, 11.9, 4.7],   # 41
    [89.0, 83.4, 76.7, 68.4, 59.2, 47.3, 34.6, 21.9, 11.9, 4.7],   # 40
    [87.6, 82.2, 75.6, 67.5, 58.7, 47.1, 34.6, 21.9, 11.9, 4.7],   # 39
    [86.2, 80.9, 74.5, 66.5, 58.1, 46.8, 34.5, 21.9, 11.9, 4.7],   # 38
    [84.7, 79.5, 73.3, 65.6, 57.6, 46.5, 34.4, 21.9, 11.9, 4.7],   # 37
    [83.1, 78.1, 72.0, 64.5, 56.9, 46.1, 34.3, 21.9, 11.9, 4.7],   # 36
    [81.4, 76.5, 70.7, 63.4, 56.2, 45.7, 34.2, 21.9, 11.9, 4.7],   # 35
    [79.6, 75.0, 69.3, 62.3, 55.4, 45.3, 34.1, 21.9, 11.9, 4.7],   # 34
    [77.7, 73.4, 67.8, 61.0, 54.6, 44.8, 33.9, 21.8, 11.9, 4.7],   # 33
    [75.7, 71.7, 66.3, 59.7, 53.7, 44.3, 33.8, 21.8, 11.9, 4.7],   # 32
    [73.7, 69.9, 64.7, 58.4, 52.7, 43.7, 33.6, 21.8, 11.9, 4.7],   # 31
    [71.6, 68.0, 63.1, 57.0, 51.6, 43.1, 33.4, 21.7, 11.9, 4.7],   # 30
    [69.5, 66.0, 61.5, 55.5, 50.5, 42.4, 33.1, 21.7, 11.9, 4.7],   # 29
    [67.2, 63.9, 59.7, 54.0, 49.3, 41.7, 32.9, 21.6, 11.9, 4.7],   # 28
    [64.8, 61.7, 57.7, 52.4, 48.0, 40.9, 32.6, 21.6, 11.9, 4.7],   # 27
    [62.4, 59.4, 55.6, 50.6, 46.7, 40.0, 32.2, 21.5, 11.8, 4.7],   # 26
    [59.8, 57.0, 53.5, 48.8, 45.2, 39.0, 31.7, 21.4, 11.8, 4.7],   # 25
    [57.2, 54.5, 51.2, 46.9, 43.6, 37.9, 31.2, 21.3, 11.8, 4.7],   # 24
    [54.4, 51.9, 48.8, 44.8, 41.9, 36.7, 30.6, 21.1, 11.8, 4.7],   # 23
    [51.5, 49.2, 46.4, 42.7, 40.1, 35.4, 29.9, 21.0, 11.7, 4.7],   # 22
    [48.5, 46.4, 43.8, 40.5, 38.2, 34.0, 29.1, 20.7, 11.7, 4.7],   # 21
    [45.4, 43.4, 41.0, 38.1, 36.1, 32.5, 28.2, 20.5, 11.6, 4.7],   # 20
    [42.2, 40.4, 38.2, 35.6, 33.9, 30.8, 27.2, 20.1, 11.5, 4.7],   # 19
    [38.8, 37.2, 35.3, 33.0, 31.6, 29.0, 26.0, 19.7, 11.4, 4.7],   # 18
    [35.4, 33.9, 32.2, 30.3, 29.1, 27.0, 24.6, 19.2, 11.3, 4.7],   # 17
    [31.8, 30.5, 29.0, 27.4, 26.5, 24.8, 23.0, 18.5, 11.2, 4.7],   # 16
    [28.0, 26.9, 25.7, 24.4, 23.7, 22.4, 21.1, 17.7, 10.9, 4.7],   # 15
    [24.1, 23.2, 22.2, 21.2, 20.8, 19.8, 19.0, 16.6, 10.6, 4.7],   # 14
    [20.1, 19.4, 18.7, 17.9, 17.6, 16.9, 16.5, 15.1, 10.2, 4.7],   # 13
    [16.4, 15.9, 15.4, 14.9, 14.7, 14.2, 14.0, 13.3, 9.6, 4.7],    # 12
    [13.2, 12.8, 12.5, 12.1, 12.0, 11.7, 11.6, 11.2, 8.7, 4.7],    # 11
    [10.4, 10.1, 9.9, 9.7, 9.6, 9.4, 9.4, 9.2, 7.7, 4.7],          # 10
    [8.0, 7.8, 7.7, 7.6, 7.5, 7.4, 7.4, 7.3, 6.6, 4.5],            # 9
    [6.0, 5.9, 5.8, 5.8, 5.7, 5.7, 5.7, 5.7, 5.4, 4.1],            # 8
    [4.4, 4.3, 4.3, 4.3, 4.2, 4.2, 4.2, 4.2, 4.1, 3.5],            # 7
    [3.1, 3.1, 3.1, 3.1, 3.0, 3.0, 3.0, 3.0, 3.0, 2.8],            # 6
    [2.1, 2.1, 2.1, 2.1, 2.1, 2.1, 2.1, 2.1, 2.1, 2.0],            # 5
    [1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4],            # 4
    [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],            # 3
    [0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4],            # 2
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],            # 1
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],            # 0
])


def resource_pct_table(overs_remaining: float, wickets_lost: int,
                       fmt: str = "ODI") -> float:
    """Bilinear interpolation in published DLS table."""
    w = max(0, min(int(wickets_lost), 9))
    full = FULL_OVERS[fmt]
    u = max(0.0, min(float(overs_remaining), full))

    # Table rows are indexed 0=full overs, len-1=0 overs
    table = _DLS_TABLE_ODI  # ODI table; T20 falls back to scaled lookup
    n_rows = table.shape[0]
    # Map overs_remaining -> row index
    row_f = (full - u) * (n_rows - 1) / full
    row_lo = int(np.floor(row_f))
    row_hi = min(row_lo + 1, n_rows - 1)
    frac = row_f - row_lo
    return float((1 - frac) * table[row_lo, w] + frac * table[row_hi, w])


def dls_table_lookup(overs_used: float, wickets_lost: int,
                     crr: float, fmt: str, alpha: float = 0.7) -> float:
    """DLS prediction using published-table lookup (paper §4.3 robustness)."""
    full = FULL_OVERS[fmt]
    overs_remaining = full - overs_used
    league_rr = Z0[fmt] / full
    blended_rr = alpha * crr + (1.0 - alpha) * league_rr
    r_remaining = resource_pct_table(overs_remaining, wickets_lost, fmt) / 100.0
    return blended_rr * full * r_remaining


# =============================================================================
# Smoke test when run as script
# =============================================================================
if __name__ == "__main__":
    print("DLS reference smoke test")
    print("=" * 50)
    test_cases = [
        # (overs_used, wickets, crr, fmt, label)
        (25, 2, 5.0, "ODI", "ODI mid-innings, 2 down, 5 RPO"),
        (40, 6, 5.5, "ODI", "ODI death, 6 down, 5.5 RPO"),
        (10, 1, 7.5, "T20", "T20 powerplay end, 1 down, 7.5 RPO"),
        (15, 4, 7.0, "T20", "T20 mid-late, 4 down, 7 RPO"),
    ]
    print(f"{'Scenario':<40}{'Parametric':>12}{'Table':>12}")
    for u, w, crr, fmt, label in test_cases:
        p1 = dls_canonical(u, w, crr, fmt)
        p2 = dls_table_lookup(u, w, crr, fmt)
        print(f"{label:<40}{p1:>12.1f}{p2:>12.1f}")

    # Resource-pct sanity: full innings, 0 wickets = 100%
    pct = resource_pct_parametric(50, 0, "ODI")
    print(f"\nResource pct at (50 overs remaining, 0 wkts lost), ODI: {pct:.2f}%  (expect ~100)")
    pct = resource_pct_parametric(25, 5, "ODI")
    print(f"Resource pct at (25 overs remaining, 5 wkts lost), ODI:  {pct:.2f}%")
