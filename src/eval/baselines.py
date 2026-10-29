"""Classical baselines with trial-independent 5-fold CV (manual §8.2).

Feature sets (clip level):
  acoustic  - pitch/intensity/pause/speech-rate stats from extract_acoustic
  visual    - OpenFace 3.0 emotion probabilities, AU mean/max, gaze std, face fraction
  av        - acoustic + visual
  text      - TF-IDF of the transcript (unigrams+bigrams), fitted on the training fold only
  gestures  - the dataset's HUMAN MUMIN gesture annotations (an upper-reference, not automatic)
Models: logistic regression, RBF SVM, gradient boosting, all with fixed default
hyperparameters (no tuning, so the validation split is not used here).
Out-of-fold predictions from the 5 test folds are pooled into one 121-clip evaluation.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.eval.metrics import report
from src.utils.io import ROOT, load_config, load_json, path, save_json
from src.utils.seed import set_seed

ACOUSTIC_KEYS = ["f0_mean", "f0_std", "f0_min", "f0_max", "intensity_db", "voiced_frac",
                 "n_pauses", "pause_s", "speech_rate_wps"]


def acoustic_features(cid: str, cfg: dict) -> dict:
    d = load_json(path(cfg["paths"]["acoustic_dir"]) / f"{cid}.json")
    c = d["clip"]
    feats = {f"ac_{k}": c.get(k) for k in ACOUSTIC_KEYS}
    feats["ac_pauses_per_s"] = c["n_pauses"] / d["duration_s"]
    w = pd.DataFrame(d["windows"])
    feats["ac_win_f0_mean_std"] = w["f0_mean"].std()      # how much pitch moves between windows
    feats["ac_win_intensity_std"] = w["intensity_db"].std()
    return feats


def visual_features(cid: str, cfg: dict) -> dict:
    c = load_json(path(cfg["paths"]["visual_dir"]) / f"{cid}.json")["clip"]
    feats = {"vi_face_frac": c["face_frac"]}
    for group in ("emotion_probs", "au_mean", "au_max"):
        for k, v in c.get(group, {}).items():
            feats[f"vi_{group}_{k}"] = v
    for i, v in enumerate(c.get("gaze_std", [])):
        feats[f"vi_gaze_std_{i}"] = v
    return feats


def gesture_features(cfg: dict) -> pd.DataFrame:
    p = path(cfg["paths"]["rltd_root"]) / "Annotation" / "All_Gestures_Deceptive and Truthful.csv"
    g = pd.read_csv(p)
    g["clip_id"] = g["id"].str.replace(".mp4", "", regex=False)
    return g.drop(columns=["id", "class"]).set_index("clip_id")


def models(seed: int) -> dict:
    tab = lambda clf: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
    return {
        "logreg": tab(LogisticRegression(max_iter=2000, random_state=seed)),
        "svm_rbf": tab(SVC(random_state=seed)),
        "gboost": make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(random_state=seed)),
    }


def run_cv(X, y, groups, folds, model_fn, text=None) -> np.ndarray:
    pred = pd.Series(index=y.index, dtype=float)
    for f in folds:
        tr = f["train"] + f["val"]  # no tuning, so val is simply extra training data here
        te = f["test"]
        if text is not None:
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            Xtr, Xte = vec.fit_transform(text[tr]), vec.transform(text[te])
        else:
            Xtr, Xte = X.loc[tr].values, X.loc[te].values
        m = model_fn()
        m.fit(Xtr, y[tr])
        pred[te] = m.predict(Xte)
    return pred.astype(int)


def majority(y, folds) -> pd.Series:
    pred = pd.Series(index=y.index, dtype=int)
    for f in folds:
        tr = f["train"] + f["val"]
        pred[f["test"]] = int(y[tr].mean() >= 0.5)
    return pred


if __name__ == "__main__":
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    df = pd.read_csv(path(cfg["paths"]["manifest"])).set_index("clip_id")
    folds = load_json(path(cfg["paths"]["splits"]))
    y, groups = df["label"], df["group_id"]

    ac = pd.DataFrame({c: acoustic_features(c, cfg) for c in df.index}).T.astype(float)
    vi = pd.DataFrame({c: visual_features(c, cfg) for c in df.index}).T.astype(float)
    feature_sets = {"acoustic": ac, "visual": vi, "av": ac.join(vi), "gestures (human)": gesture_features(cfg).loc[df.index]}

    results = {"majority": report(y, majority(y, folds), groups, seed)}
    preds = {"majority": majority(y, folds)}
    for fs_name, X in feature_sets.items():
        for m_name in models(seed):
            key = f"{fs_name} | {m_name}"
            preds[key] = run_cv(X, y, groups, folds, lambda: models(seed)[m_name])
            results[key] = report(y, preds[key], groups, seed)
    for m_name in ("logreg", "svm_rbf"):
        key = f"text tfidf | {m_name}"
        preds[key] = run_cv(None, y, groups, folds, lambda: models(seed)[m_name].steps[-1][1], text=df["transcript"])
        results[key] = report(y, preds[key], groups, seed)

    out = path(cfg["paths"]["outputs"]) / "baselines"
    save_json(results, out / "metrics.json")
    pd.DataFrame(preds).assign(label=y, group_id=groups).to_csv(out / "predictions.csv")

    lines = ["| features \\| model | ACC | 95% CI (trial bootstrap) | macro-F1 | 95% CI |", "|---|---|---|---|---|"]
    for k, r in results.items():
        lines.append(f"| {k} | {r['acc']:.3f} | [{r['acc_ci'][0]:.2f}, {r['acc_ci'][1]:.2f}] | "
                     f"{r['macro_f1']:.3f} | [{r['macro_f1_ci'][0]:.2f}, {r['macro_f1_ci'][1]:.2f}] |")
    table = "\n".join(lines)
    print(table)
    (out / "table.md").write_text(table + "\n", encoding="utf-8")
