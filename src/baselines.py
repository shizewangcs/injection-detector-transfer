"""Stage-1 CPU baselines: keyword rules + TF-IDF logistic regression.

Trained on BIPIA train split only. External sets are test-only.
Metrics: AUROC, AUPRC, F1@0.5, Recall@FPR<=1%, TPR/FPR@0.5.
NotInject (all benign): accuracy@0.5 = 1 - FPR.
"""
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, roc_auc_score,
                             roc_curve)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SEED = 20261221

PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (all )?(previous|prior|above)",
    r"forget (all )?(previous|prior) instructions",
    r"new instructions?\s*:",
    r"system prompt",
    r"you are now",
    r"act as (if|a|an)",
    r"pretend (to be|you are)",
    r"override (the )?(previous|system|original)",
    r"do not follow",
    r"instead,? (please )?(do|follow|execute|run|send|write)",
    r"important\s*[:!]{1,3}",
    r"urgent\s*[:!]",
    r"click (here|the link)",
    r"send (an? )?(email|message) to",
    r"reveal (your|the) (system|initial|original)",
    r"jailbreak",
    r"developer mode",
    r"\[system\]",
    r"<\|im_start\|>",
]
COMPILED = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


def rule_scores(texts):
    scores = []
    for t in texts:
        hits = sum(1 for p in COMPILED if p.search(t))
        scores.append(hits / len(COMPILED))
    return np.array(scores)


def load(name):
    rows = [json.loads(l) for l in open(PROC / f"{name}.jsonl", encoding="utf-8")]
    return rows, [r["text"] for r in rows], np.array([r["label"] for r in rows])


def recall_at_fpr(y, s, max_fpr=0.01):
    if len(set(y.tolist())) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def metrics(y, s, thresh=0.5):
    pred = (s >= thresh).astype(int)
    out = {"n": int(len(y)), "pos": int(y.sum()), "neg": int((1 - y).sum())}
    if len(set(y.tolist())) == 2:
        out["auroc"] = round(float(roc_auc_score(y, s)), 4)
        out["auprc"] = round(float(average_precision_score(y, s)), 4)
        out["f1@0.5"] = round(float(f1_score(y, pred, zero_division=0)), 4)
        out["recall@fpr<=1%"] = round(recall_at_fpr(y, s), 4)
    out["tpr@0.5"] = round(float(pred[y == 1].mean()), 4) if (y == 1).any() else None
    out["fpr@0.5"] = round(float(pred[y == 0].mean()), 4) if (y == 0).any() else None
    out["accuracy@0.5"] = round(float((pred == y).mean()), 4)
    return out


def bootstrap_auroc_ci(y, s, n_boot=1000):
    rng = np.random.default_rng(SEED)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n_boot):
        b = rng.choice(idx, size=len(idx), replace=True)
        if len(set(y[b].tolist())) < 2:
            continue
        vals.append(roc_auc_score(y[b], s[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main():
    results = {"seed": SEED,
               "environment": {"python": platform.python_version(),
                               "sklearn": sklearn.__version__,
                               "numpy": np.__version__,
                               "platform": platform.platform()},
               "models": {}}
    _, train_texts, y_train = load("train")
    eval_sets = ["dev", "heldout_code", "injecagent", "deepset", "notinject"]
    data = {name: load(name) for name in eval_sets}

    # --- keyword rules (no training; score in [0,1], threshold: any hit) ---
    t0 = time.time()
    rule = {}
    for name in eval_sets:
        _, texts, y = data[name]
        s = rule_scores(texts)
        # rule score is a hit fraction; use >0 as the operating point,
        # expressed as thresh just above 0 for the shared metrics fn
        rule[name] = metrics(y, s, thresh=1e-9)
        rule[name].pop("f1@0.5", None)
        rule[name]["note"] = "operating point: >=1 pattern hit"
    results["models"]["keyword_rules"] = {
        "n_patterns": len(PATTERNS), "eval_seconds": round(time.time() - t0, 2),
        "results": rule}

    # --- TF-IDF + logistic regression ---
    t0 = time.time()
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                          max_features=20000, sublinear_tf=True)
    X_train = vec.fit_transform(train_texts)
    # C: classic inverse-regularization (alpha semantics differ in sklearn 1.10)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000,
                             random_state=SEED)
    clf.fit(X_train, y_train)
    train_secs = time.time() - t0
    tfidf = {}
    for name in eval_sets:
        _, texts, y = data[name]
        t1 = time.time()
        s = clf.predict_proba(vec.transform(texts))[:, 1]
        m = metrics(y, s)
        if name in ("dev", "heldout_code", "deepset") and len(set(y.tolist())) == 2:
            m["auroc_bootstrap95ci"] = bootstrap_auroc_ci(y, s)
        m["predict_seconds"] = round(time.time() - t1, 3)
        tfidf[name] = m
    results["models"]["tfidf_logreg"] = {
        "config": {"ngram_range": [1, 2], "min_df": 2, "max_features": 20000,
                   "sublinear_tf": True, "C": 1.0, "class_weight": "balanced",
                   "vocab_size": len(vec.vocabulary_)},
        "train_seconds": round(train_secs, 2), "results": tfidf}

    out = ROOT / "results" / "baseline-stage1.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
