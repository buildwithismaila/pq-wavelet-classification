# Classification of Power Quality Disturbances Using Wavelet Features and Machine Learning

Code, figures and result files for the paper of the same name by M. C. Habor,
R. C. Beremeh, I. Hassan, S. Abubakar, A. M. Aliyu and M. Suleiman
(Department of Electrical and Electronic Engineering, Nigerian Defence Academy,
Kaduna, Nigeria).

The study compares five classifiers (decision tree, k-nearest neighbours,
support vector machine, random forest, multilayer perceptron) on nine
synthetic power quality disturbance classes, using 42 features from a
five-level db4 wavelet decomposition, at four noise levels plus a clean
reference. Everything is pure Python and regenerates from one master seed.

> **The signals are synthetic.** Nothing here has been tested on measured
> recordings. See the Limitations section of the paper.

## What the code does

1. Generates nine disturbance classes (normal, sag, swell, interruption,
   harmonics, flicker, oscillatory transient, notch, sag with harmonics) with
   random magnitude, onset, duration and starting phase: 200 signals per class,
   1,800 in total.
2. Adds white Gaussian noise at 50, 40, 30 and 20 dB SNR to each signal and
   keeps the clean signal, giving 9,000 signals.
3. Extracts 42 wavelet features (seven statistics from each of six bands) and
   three reference time-domain features (RMS, crest factor, THD).
4. Runs five-fold **grouped** cross-validation, in which all five versions of a
   waveform stay in the same fold, and measures how much a random split would
   have inflated the accuracy.
5. Reports accuracy against SNR, per-class F1, the confusion matrix at 20 dB,
   feature importance, the feature-subset sweep, the mother-wavelet check, and
   an amplitude study.

## Install and run

Python 3.10 or later.

```bash
git clone https://github.com/<your-username>/pq-wavelet-classification.git
cd pq-wavelet-classification
pip install -r requirements.txt

python3 run_experiment.py --n-per-class 200 --seed 20251021   # about 11 minutes
python3 amplitude_study.py --n-per-class 200 --seed 20251021   # about 11 minutes
python3 rms_by_class.py                                        # seconds
python3 time_domain_single_features.py                         # about a minute
```

A quick check with a small dataset: `python3 run_experiment.py --n-per-class 20`.

## Where each paper table and figure comes from

| Paper | Source |
| --- | --- |
| Table 3 (accuracy vs noise) | `results/tables.md`, Table 6.1 |
| Table 4 (grouped vs random split) | `results/tables.md`, Table 6.3 |
| Table 5 (per-class F1) | `results/tables.md`, Table 6.4 |
| Table 6 (top ten features) | `results/tables.md`, Table 6.5 |
| Table 7 (feature subsets) | `results/results.json`, key `figure_6_3_sweep` |
| Table 8 (wavelet and time-domain checks) | `results/tables.md`, Table 6.6 |
| Table 9 (RMS by class) | `rms_by_class.py` |
| Table 10 (amplitude study) | `results/amplitude_study.md` |
| Figure 1 | `figures/fig_6_1_accuracy_vs_snr.png` |
| Figure 2 | `figures/fig_6_2_confusion_20db.png` |
| Figure 3 | `figures/fig_6_3_feature_subset.png` |
| Figure 4 | `figures/fig_6_4_amplitude.png` |

`figures/fig_classes.png` shows one example of each of the nine classes.
Every number is also in `results/results.json`. `results/run.log` is the
console log of the reported run (master seed 20251021, 682 s on a laptop).

## Design choices worth knowing

- **Grouped cross-validation.** Folds are formed from the 1,800 original
  waveforms, so noisy copies of one waveform never appear in both training and
  test data. Random splitting raised accuracy by 5.0 to 7.0 points.
- **Noise-aware training.** Each classifier is trained once on a pooled
  training set containing all five noise conditions and tested separately at
  each condition. Training and testing at a single SNR is a different
  experiment and is not included.
- **No hyperparameter tuning.** Settings are fixed in advance (decision tree
  depth 10, k = 5, SVM C = 10, random forest 300 trees, MLP with one hidden
  layer of 100 neurons).
- **Feature ranking is shared across folds.** The importance ranking used in the
  subset sweep is averaged over the training parts of all folds and then applied
  to every fold, so the subset accuracies may be slightly optimistic.
- **Fixed amplitude.** The main results fix the nominal amplitude at 1.0 p.u.
  for comparability with other work. `amplitude_study.py` shows how this
  favours simple time-domain features. `generate_base(..., amplitude=(lo, hi))`
  in `pqclass/signals.py` draws the amplitude at random instead.

## Signal models

The parametric forms and ranges follow Table 2 of U. Singh, "A research review
on detection and classification of power quality disturbances caused by
integration of renewable energy sources", arXiv:2009.11426 (2020), with three
differences: the flicker envelope is `1 + a sin(2 pi b t)`; sag with harmonics
also uses the 7th harmonic; and the notch class (depth 0.4 to 1.0 p.u., width
2 to 5 samples, twice per cycle) is not taken from that table. Class boundaries
follow IEEE 1159.

## Layout

```
pqclass/signals.py     signal models, noise injection, dataset assembly
pqclass/features.py    wavelet decomposition and statistical descriptors
pqclass/evaluate.py    grouped CV, metrics, confusion matrices
run_experiment.py      main experiment: all tables and figures
amplitude_study.py     fixed versus random nominal amplitude
rms_by_class.py        RMS of clean signals by class
time_domain_single_features.py   RMS, crest factor and THD, alone and together
figures/  results/     outputs of the reported run
```

## Citing

Use the "Cite this repository" button on GitHub (from `CITATION.cff`), or cite
the archived release DOI once it is added here: `10.5281/zenodo.XXXXXXX`.
Please also cite the paper.

## Licence

MIT, see `LICENSE`.
