"""
Train and fairly evaluate a cheap baseline on the table made by extract_cues.py.

  python train_baseline.py clips/cues.csv                       # foul versus the other labels (offside)
  python train_baseline.py clips/cues.csv --positive offside    # the other way round

Needs: pip install scikit-learn numpy      (no GPU; runs in seconds)

What it does
  * Splits by MATCH: every clip of a match is either all in training or all in testing, because clips
    from one match look alike and a clip-level split would flatter the numbers. (With few matches it
    holds out one match at a time.)
  * Compares four things on exactly the same splits, so the numbers can be put side by side:
        1. always guess the most common label
        2. the current rule-based categories (player down / contact -> foul, everything else -> not)
        3. logistic regression on the cues
        4. a small boosted-tree model on the cues
  * Reports each one's balanced accuracy, F1 for the positive label and AUC, with a 95% interval that
    resamples whole matches (wide when there are few matches - that is the honest answer).
  * Writes folds.csv with the split of every clip. Give the SAME folds to any later model (e.g. the
    VideoMAE fine-tune) so it is judged on the same held-out matches.
"""
import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cue_features import FEATURE_NAMES


# ------------------------------------------------------------------------ data
def to_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def load(path, wanted_labels):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["label"] in wanted_labels]
    return rows


# ----------------------------------------------------------------------- models
def make_logreg():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000))


def make_boosted(seed):
    kwargs = dict(max_depth=3, learning_rate=0.08, max_iter=150, min_samples_leaf=5, random_state=seed)
    try:
        return HistGradientBoostingClassifier(class_weight="balanced", **kwargs)
    except TypeError:                                    # older scikit-learn without class_weight
        return HistGradientBoostingClassifier(**kwargs)


def out_of_fold(make, X, y, splits):
    """Probability of the positive label for every clip, each predicted by a model that never saw its match."""
    p = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(set(y[tr])) < 2:                          # only one label in training: nothing to learn
            p[te] = float(y[tr][0])
            continue
        model = make()
        model.fit(X[tr], y[tr])
        p[te] = model.predict_proba(X[te])[:, 1]
    return p


def scores(y, pred, prob):
    s = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "f1_positive": f1_score(y, pred, zero_division=0)}
    s["auc"] = roc_auc_score(y, prob) if len(set(y)) == 2 and len(set(prob)) > 1 else float("nan")
    return s


def match_bootstrap(y, pred, groups, n_boot, seed):
    """95% interval of balanced accuracy, resampling whole matches."""
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in names}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(names, len(names))])
        if len(set(y[idx])) == 2:
            vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 50 else (float("nan"),) * 2


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Cheap baseline on the cues around the whistle.")
    ap.add_argument("cues_csv")
    ap.add_argument("--labels", default="foul,offside", help="labels to use (comma separated)")
    ap.add_argument("--positive", default="foul", help="the label the model should detect; the others count as 'not'")
    ap.add_argument("--out-dir", default=None, help="where to write the results (default: next to the cues file)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000, help="resamples for the interval (0 = skip)")
    a = ap.parse_args()

    wanted = [s.strip() for s in a.labels.split(",") if s.strip()]
    rows = load(a.cues_csv, wanted)
    if not rows:
        sys.exit(f"No rows with labels {wanted} in {a.cues_csv}.")
    y = np.array([int(r["label"] == a.positive) for r in rows])
    groups = np.array([r["match"] for r in rows])
    X = np.array([[to_float(r.get(f)) for f in FEATURE_NAMES] for r in rows])
    keep = ~np.all(np.isnan(X), axis=0)                  # a feature that is missing everywhere carries nothing
    names = [f for f, k in zip(FEATURE_NAMES, keep) if k]
    X = X[:, keep]

    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    print(f"{len(rows)} clips from {len(set(groups))} matches: {n_pos} '{a.positive}' vs {n_neg} others "
          f"({', '.join(f'{k} {v}' for k, v in Counter(r['label'] for r in rows).items())})")
    if min(n_pos, n_neg) < 3:
        sys.exit("Fewer than 3 clips of one class: nothing can be evaluated yet. Label more clips.")
    if min(n_pos, n_neg) < 30:
        half = 1.96 * np.sqrt(0.25 / min(n_pos, n_neg))
        print(f"WARNING: only {min(n_pos, n_neg)} clips in the smaller class. Even a perfect measurement "
              f"would be uncertain by about +/-{half:.0%}; treat these numbers as a first look.")

    # splits: whole matches held out
    n_groups = len(set(groups))
    if n_groups >= 2:
        splitter = LeaveOneGroupOut() if n_groups <= 8 else GroupKFold(n_splits=5)
        splits = list(splitter.split(X, y, groups))
        how = f"leave one match out ({n_groups} matches)" if n_groups <= 8 else "5 folds of whole matches"
    else:
        k = int(min(5, n_pos, n_neg))
        splits = list(StratifiedKFold(k, shuffle=True, random_state=a.seed).split(X, y))
        how = f"{k} random folds"
        print("WARNING: all clips are in ONE match folder, so the split mixes clips of the same match. "
              "The numbers will be too optimistic. Put each match in its own sub-folder.")
    fold_of = np.zeros(len(y), int)
    for k, (_, te) in enumerate(splits):
        fold_of[te] = k
    print(f"Evaluation: {how}\n")

    rule = np.array([to_float(r.get("rule_foul")) for r in rows])
    have_rule = not np.any(np.isnan(rule))
    majority = int(n_pos >= n_neg)
    probs = {"always the most common label": np.full(len(y), float(majority))}
    if have_rule and a.positive == "foul":
        probs["current rules (player down / contact = foul)"] = rule
    probs["logistic regression on the cues"] = out_of_fold(make_logreg, X, y, splits)
    probs["boosted trees on the cues"] = out_of_fold(lambda: make_boosted(a.seed), X, y, splits)

    table, preds = [], {}
    print(f"{'model':46s} {'balanced acc':>12s} {'95% interval':>15s} {'F1 ' + a.positive:>10s} {'AUC':>6s}")
    for name, p in probs.items():
        pred = (p >= 0.5).astype(int)
        preds[name] = pred
        s = scores(y, pred, p)
        lo, hi = match_bootstrap(y, pred, groups, a.bootstrap, a.seed) if a.bootstrap and n_groups >= 4 else (float("nan"),) * 2
        ci = f"{lo:.2f} - {hi:.2f}" if lo == lo else "n/a"
        print(f"{name:46s} {s['balanced_accuracy']:12.2f} {ci:>15s} {s['f1_positive']:10.2f} {s['auc']:6.2f}")
        table.append(dict(model=name, **{k: round(v, 4) for k, v in s.items()}, ci_low=round(lo, 4), ci_high=round(hi, 4)))
    if n_groups < 4:
        print("\n(No interval: fewer than 4 matches, so there is nothing to resample. More matches are needed to say how sure we are.)")

    # which cues the logistic model leans on (fit on everything; for reading, not for evaluation)
    try:
        pipe = make_logreg().fit(X, y)
        cols = list(pipe[0].get_feature_names_out(names))
        coef = pipe[-1].coef_[0]
        order = np.argsort(-np.abs(coef))[:8]
        print(f"\nCues the logistic model leans on most (+ means toward '{a.positive}'):")
        for i in order:
            print(f"  {cols[i]:22s} {coef[i]:+.2f}")
    except Exception as exc:                              # reading the weights is a bonus, never fatal
        print(f"\n(Could not list the cue weights: {exc})")

    # per-match spread of the best cue model, so you can see how much it varies
    best = max((k for k in probs if "cues" in k), key=lambda k: balanced_accuracy_score(y, preds[k]))
    print(f"\nPer match, {best}:")
    for g in sorted(set(groups)):
        m = groups == g
        print(f"  {g:20s} {int(m.sum()):3d} clips   accuracy {accuracy_score(y[m], preds[best][m]):.2f}")

    out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.cues_csv)), "baseline")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(os.path.join(out_dir, "folds.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "match", "label", "fold"])
        for r, f in zip(rows, fold_of):
            w.writerow([r["clip"], r["match"], r["label"], int(f)])
    names_p = list(probs)
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "match", "label", "fold", "is_" + a.positive] + [f"p[{n}]" for n in names_p])
        for i, r in enumerate(rows):
            w.writerow([r["clip"], r["match"], r["label"], int(fold_of[i]), int(y[i])] + [f"{probs[n][i]:.3f}" for n in names_p])

    s = scores(y, preds[best], probs[best])
    print(f"\nTo beat: {best}, balanced accuracy {s['balanced_accuracy']:.2f}.")
    print(f"Any later model (e.g. VideoMAE) must be evaluated on the same splits ({os.path.join(out_dir, 'folds.csv')}) "
          "and has to beat this by more than the interval above to be worth its cost.")
    print(f"Results written to {out_dir}/")


if __name__ == "__main__":
    main()
