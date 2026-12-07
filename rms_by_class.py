"""RMS of the clean synthetic signals, by class (manuscript Table 9).

Usage:  python3 rms_by_class.py [--n-per-class 200] [--seed 20251021]
"""
import argparse
import numpy as np
from pqclass.signals import generate_dataset, CLASS_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-class", type=int, default=200)
ap.add_argument("--seed", type=int, default=20251021)
a = ap.parse_args()

X, y, groups, snr = generate_dataset(a.n_per_class, a.seed)
clean = np.array([s is None or (isinstance(s, float) and np.isnan(s)) for s in snr]) \
    if snr.dtype == object else np.isnan(snr)
print(f"{'class':15s} {'mean':>6s} {'sd':>6s}  range")
for c in CLASS_NAMES:
    m = clean & (y == c)
    r = np.sqrt(np.mean(X[m] ** 2, axis=1))
    print(f"{c:15s} {r.mean():6.3f} {r.std(ddof=1):6.3f}  {r.min():.3f}-{r.max():.3f}")
