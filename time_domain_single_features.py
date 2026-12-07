"""Accuracy at 30 dB of each time-domain feature alone and of all three
together, multilayer perceptron, grouped 5-fold CV (manuscript Section
'Effect of fixing the signal amplitude').

Usage:  python3 time_domain_single_features.py [--n-per-class 200] [--seed 20251021]
"""
import argparse
from pqclass.signals import generate_dataset, SNR_LEVELS
from pqclass.features import extract_time, TIME_FEATURE_NAMES
from pqclass.evaluate import make_classifiers, cross_validate, accuracy_by_snr

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-class", type=int, default=200)
ap.add_argument("--seed", type=int, default=20251021)
a = ap.parse_args()

X, y, groups, snr = generate_dataset(a.n_per_class, a.seed)
Ft = extract_time(X)
clf = make_classifiers(a.seed)["Multilayer perceptron"]
sets = [("all three", [0, 1, 2])] + [(n, [i]) for i, n in enumerate(TIME_FEATURE_NAMES)]
for label, cols in sets:
    r = cross_validate(clf, Ft[:, cols], y, groups, snr, grouped=True, seed=a.seed)
    m, s = accuracy_by_snr(r, SNR_LEVELS)[30.0]
    print(f"{label:14s} 30 dB accuracy = {100*m:.2f} +/- {100*s:.2f} %")
