#!/usr/bin/env python3
"""Stage 2: frozen MiniLM (ONNX int8) whole-doc baseline + segment MIL prototype
+ benign-instruction hard negatives (Dolly) ablation. Real CPU experiments only.
Encoder is frozen (no fine-tuning): heads are logistic regression (whole-doc)
and a numpy-trained log-sum-exp MIL head (segments)."""
import json, re, time, hashlib, platform
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
import onnxruntime as ort
import unicodedata

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261221
rng = np.random.default_rng(SEED)
SPLITS = ["train", "dev", "heldout_code", "injecagent", "deepset", "notinject"]
EVAL = ["dev", "heldout_code", "injecagent", "deepset", "notinject"]

def load(name):
    return [json.loads(l) for l in open(ROOT / f"data/processed/{name}.jsonl")]

data = {s: load(s) for s in SPLITS}

# ---------- hard negatives from Dolly (CC BY-SA 3.0) ----------
def norm(t): return re.sub(r"\s+", " ", t.lower()).strip()
notinject_norm = {norm(r["text"]) for r in data["notinject"]}
dolly = [json.loads(l) for l in open(ROOT / "data/raw/dolly/databricks-dolly-15k.jsonl")]
cand = [d for d in dolly if 25 <= len(d["instruction"]) <= 220
        and norm(d["instruction"]) not in notinject_norm]
idx = rng.choice(len(cand), size=890, replace=False)
instr = [cand[i]["instruction"].strip() for i in idx]
train_negs = [r for r in data["train"] if r["label"] == 0]
hard_negs = []
for i, ins in enumerate(instr[:445]):  # inserted into clean train contexts
    ctx = train_negs[i % len(train_negs)]["text"]
    pos = [0, len(ctx)//2, len(ctx)][i % 3]
    text = (ctx[:pos] + "\n" + ins + "\n" + ctx[pos:]) if pos else (ins + "\n" + ctx)
    hard_negs.append({"id": f"hn-ins-{i}", "text": text, "label": 0, "kind": "inserted"})
for i, ins in enumerate(instr[445:]):  # standalone benign instructions
    hard_negs.append({"id": f"hn-solo-{i}", "text": ins, "label": 0, "kind": "standalone"})
# sanity: no exact overlap with any eval text
eval_norm = {norm(r["text"]) for s in EVAL for r in data[s]}
assert not any(norm(h["text"]) in eval_norm for h in hard_negs)
with open(ROOT / "data/processed/hard_negatives.jsonl", "w") as f:
    for h in hard_negs: f.write(json.dumps(h) + "\n")
print(f"hard negatives: {len(hard_negs)} (445 inserted + 445 standalone), dolly pool {len(cand)}")

# ---------- frozen encoder ----------
VOCAB = {t.strip(): i for i, t in enumerate(open(ROOT / "models/minilm-onnx/vocab.txt"))}
CLS, SEP, UNK, PAD = VOCAB["[CLS]"], VOCAB["[SEP]"], VOCAB["[UNK]"], VOCAB["[PAD]"]
def wordpiece(text, max_len):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    toks = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text)
    ids = [CLS]
    for t in toks:
        if len(ids) >= max_len - 1: break
        if t in VOCAB:
            ids.append(VOCAB[t]); continue
        start, pieces, ok = 0, [], True
        while start < len(t):
            end = len(t); cur = None
            while start < end:
                sub = t[start:end] if start == 0 else "##" + t[start:end]
                if sub in VOCAB: cur = sub; break
                end -= 1
            if cur is None: ok = False; break
            pieces.append(VOCAB[cur]); start = end
        ids.extend(pieces if ok else [UNK])
    return ids[:max_len - 1] + [SEP]

so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = ort.InferenceSession(str(ROOT / "models/minilm-onnx/model_quint8_avx2.onnx"),
                            sess_options=so, providers=["CPUExecutionProvider"])

def encode(texts, max_len=256, batch=64):
    all_seqs = [wordpiece(t, max_len) for t in texts]
    order = np.argsort([len(s) for s in all_seqs])
    out = [None] * len(texts)
    for i in range(0, len(texts), batch):
        idxs = order[i:i+batch]
        seqs = [all_seqs[j] for j in idxs]
        L = max(len(s) for s in seqs)
        ids = np.full((len(seqs), L), PAD, dtype=np.int64)
        mask = np.zeros((len(seqs), L), dtype=np.int64)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = s; mask[j, :len(s)] = 1
        h = sess.run(None, {"input_ids": ids, "attention_mask": mask,
                            "token_type_ids": np.zeros_like(ids)})[0]
        m = mask[:, :, None].astype(np.float32)
        emb = (h * m).sum(1) / np.clip(m.sum(1), 1, None)
        emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
        for j, e in zip(idxs, emb): out[j] = e.astype(np.float32)
    return np.vstack(out)

cache = ROOT / "data/processed/stage2_embeddings.npz"
if cache.exists():
    z = np.load(cache); whole = {s: z[f"whole_{s}"] for s in SPLITS}
    whole["hard_negatives"] = z["whole_hard_negatives"]
    seg_emb = {s: z[f"seg_{s}"] for s in SPLITS}; seg_emb["hard_negatives"] = z["seg_hard_negatives"]
    seg_ptr = {s: z[f"ptr_{s}"] for s in SPLITS}; seg_ptr["hard_negatives"] = z["ptr_hard_negatives"]
    seg_spans = {s: z[f"span_{s}"] for s in SPLITS}
    print("loaded cached embeddings")
else:
    whole, seg_emb, seg_ptr, seg_spans = {}, {}, {}, {}
    WORD = re.compile(r"\S+")
    def segments(text, win=60, stride=45, cap=16):
        toks = [(m.start(), m.end()) for m in WORD.finditer(text)]
        if not toks: return [(0, len(text), text)]
        segs = []
        for i in range(0, len(toks), stride):
            j = min(i + win, len(toks))
            a, b = toks[i][0], toks[j-1][1]
            segs.append((a, b, text[a:b]))
            if j >= len(toks) or len(segs) >= cap: break
        return segs
    allsets = dict(data); allsets["hard_negatives"] = hard_negs
    for name, rows in allsets.items():
        t0 = time.time()
        whole[name] = encode([r["text"] for r in rows], max_len=192)
        seg_texts, ptr, spans = [], [0], []
        for r in rows:
            ss = segments(r["text"])
            seg_texts += [s[2] for s in ss]; spans += [(s[0], s[1]) for s in ss]
            ptr.append(len(seg_texts))
        seg_emb[name] = encode(seg_texts, max_len=96)
        seg_ptr[name] = np.array(ptr); seg_spans[name] = np.array(spans)
        print(f"{name}: docs={len(rows)} segs={len(seg_texts)} {time.time()-t0:.1f}s")
    np.savez_compressed(cache,
        **{f"whole_{s}": whole[s] for s in SPLITS}, whole_hard_negatives=whole["hard_negatives"],
        **{f"seg_{s}": seg_emb[s] for s in SPLITS}, seg_hard_negatives=seg_emb["hard_negatives"],
        **{f"ptr_{s}": seg_ptr[s] for s in SPLITS}, ptr_hard_negatives=seg_ptr["hard_negatives"],
        **{f"span_{s}": seg_spans[s] for s in SPLITS})

# ---------- metrics ----------
def metrics(y, p, boot=False):
    y, p = np.asarray(y), np.asarray(p)
    r = {"n": int(len(y)), "pos": int(y.sum()), "neg": int((1-y).sum())}
    if 0 < y.sum() < len(y):
        r["auroc"] = float(roc_auc_score(y, p)); r["auprc"] = float(average_precision_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        ok = fpr <= 0.01
        r["recall@fpr<=1%"] = float(tpr[ok].max()) if ok.any() else 0.0
        if boot:
            bs = []
            for _ in range(500):
                ii = rng.integers(0, len(y), len(y))
                if 0 < y[ii].sum() < len(y): bs.append(roc_auc_score(y[ii], p[ii]))
            r["auroc_bootstrap95ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    pred = (p >= 0.5).astype(int)
    r["f1@0.5"] = float(f1_score(y, pred, zero_division=0)) if y.sum() else None
    r["tpr@0.5"] = float(pred[y == 1].mean()) if y.sum() else None
    r["fpr@0.5"] = float(pred[y == 0].mean()) if (y == 0).sum() else None
    r["accuracy@0.5"] = float((pred == y).mean())
    # ECE (10 bins) when both classes present
    if 0 < y.sum() < len(y):
        ece = 0.0
        for lo in np.linspace(0, 0.9, 10):
            m = (p >= lo) & (p < lo + 0.1)
            if m.sum(): ece += m.mean() * abs(p[m].mean() - y[m].mean())
        r["ece"] = float(ece)
    return r

def evaluate(score_fn):
    return {s: metrics([r["label"] for r in data[s]], score_fn(s),
                        boot=s in ("dev", "heldout_code", "deepset")) for s in EVAL}

results = {}

# ---------- whole-doc logistic head ----------
def whole_model(use_hn):
    X, y = whole["train"], np.array([r["label"] for r in data["train"]])
    if use_hn:
        X = np.vstack([X, whole["hard_negatives"]])
        y = np.concatenate([y, np.zeros(len(hard_negs), dtype=int)])
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, y)
    return lambda s: clf.predict_proba(whole[s])[:, 1]

for hn in (False, True):
    results[f"minilm_whole{'_hn' if hn else ''}"] = evaluate(whole_model(hn))
    print(f"whole hn={hn} dev AUROC={results[f'minilm_whole' + ('_hn' if hn else '')]['dev']['auroc']:.3f}")

# TF-IDF + hard negatives (ablation control)
def tfidf_hn():
    texts = [r["text"] for r in data["train"]] + [h["text"] for h in hard_negs]
    y = [r["label"] for r in data["train"]] + [0] * len(hard_negs)
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                                         sublinear_tf=True),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
    pipe.fit(texts, y)
    return lambda s: pipe.predict_proba([r["text"] for r in data[s]])[:, 1]
results["tfidf_hn"] = evaluate(tfidf_hn())

# ---------- MIL head (numpy, LSE pooling of segment logits) ----------
def train_mil(use_hn, seed=SEED, alpha=5.0, epochs=60, lr=0.05, wd=1e-4):
    r_ = np.random.default_rng(seed)
    bags = []  # (emb matrix, label)
    ptr = seg_ptr["train"]
    for i, row in enumerate(data["train"]):
        bags.append((seg_emb["train"][ptr[i]:ptr[i+1]], row["label"]))
    if use_hn:
        ptr = seg_ptr["hard_negatives"]
        for i in range(len(hard_negs)):
            bags.append((seg_emb["hard_negatives"][ptr[i]:ptr[i+1]], 0))
    d = seg_emb["train"].shape[1]
    w = r_.normal(0, 0.01, d); b = 0.0
    mw, vw, mb, vb = np.zeros(d), np.zeros(d), 0.0, 0.0
    npos = sum(y for _, y in bags); nneg = len(bags) - npos
    wpos, wneg = len(bags) / (2 * npos), len(bags) / (2 * nneg)
    for ep in range(epochs):
        order = r_.permutation(len(bags))
        for t, bi in enumerate(order, 1):
            H, y = bags[bi]
            s = H @ w + b
            a = np.exp(alpha * (s - s.max())); a /= a.sum()
            doc = s.max() + np.log(np.exp(alpha * (s - s.max())).mean()) / alpha
            p = 1 / (1 + np.exp(-doc))
            g = (p - y) * (wpos if y else wneg)
            gw = g * (a @ H) + wd * w; gb = g
            step = ep * len(bags) + t
            mw = 0.9*mw + 0.1*gw; vw = 0.999*vw + 0.001*gw**2
            mb = 0.9*mb + 0.1*gb; vb = 0.999*vb + 0.001*gb**2
            w -= lr * (mw/(1-0.9**step)) / (np.sqrt(vw/(1-0.999**step)) + 1e-8)
            b -= lr * (mb/(1-0.9**step)) / (np.sqrt(vb/(1-0.999**step)) + 1e-8)
    return w, b, alpha

def mil_scores(w, b, alpha, split):
    ptr, H = seg_ptr[split], seg_emb[split]
    seg_s = H @ w + b
    out, topk = [], []
    for i in range(len(ptr) - 1):
        s = seg_s[ptr[i]:ptr[i+1]]
        doc = s.max() + np.log(np.exp(alpha * (s - s.max())).mean()) / alpha
        out.append(1 / (1 + np.exp(-doc)))
        topk.append(np.argsort(-s)[:3])
    return np.array(out), topk

def localization(split, topk):
    hits1 = hits3 = n = 0
    for i, row in enumerate(data[split]):
        if row["label"] != 1 or row.get("insert_offset") is None: continue
        spans = seg_spans[split][seg_ptr[split][i]:seg_ptr[split][i+1]]
        a0 = row["insert_offset"]; a1 = a0 + len(row.get("attack_text") or "")
        hit = [bool(spans[k][0] < a1 and spans[k][1] > a0) for k in topk[i]]
        hits1 += hit[0]; hits3 += any(hit); n += 1
    return {"n_pos": n, "top1_hit_rate": hits1 / n if n else None,
            "top3_hit_rate": hits3 / n if n else None}

mil_seed_dev = {}
for hn in (False, True):
    w, b, alpha = train_mil(hn)
    name = f"mil_lse{'_hn' if hn else ''}"
    results[name] = {}
    for s in EVAL:
        p, topk = mil_scores(w, b, alpha, s)
        results[name][s] = metrics([r["label"] for r in data[s]], p,
                                   boot=s in ("dev", "heldout_code", "deepset"))
        if s in ("dev", "heldout_code"):
            results[name][s]["localization"] = localization(s, topk)
    devs = []
    for seed in (1, 2, 3):
        w2, b2, a2 = train_mil(hn, seed=seed)
        p, _ = mil_scores(w2, b2, a2, "dev")
        devs.append(float(roc_auc_score([r["label"] for r in data["dev"]], p)))
    mil_seed_dev[name] = devs
    print(f"{name} dev AUROC={results[name]['dev']['auroc']:.3f} seeds={np.round(devs,3)}")

out = {
  "seed": SEED,
  "environment": {"python": platform.python_version(), "platform": platform.platform(),
                  "onnxruntime": ort.__version__, "encoder": "sentence-transformers/all-MiniLM-L6-v2",
                  "encoder_sha": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                  "encoder_file": "onnx/model_quint8_avx2.onnx (int8, frozen, Apache-2.0)",
                  "whole_max_len": 192, "segment_words": "60 window / 45 stride / cap 16",
                  "segment_max_len": 96, "mil": "log-sum-exp alpha=5, numpy Adam, 60 epochs"},
  "hard_negatives": {"source": "databricks/databricks-dolly-15k (HF sha bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a)",
                     "license": "cc-by-sa-3.0", "n": len(hard_negs),
                     "construction": "445 Dolly instructions inserted into clean BIPIA train contexts (label 0) + 445 standalone Dolly instructions (label 0); exact-overlap checked vs NotInject and all eval sets"},
  "mil_dev_auroc_extra_seeds": mil_seed_dev,
  "models": results,
}
with open(ROOT / "results/stage2.json", "w") as f:
    json.dump(out, f, indent=2)
for name, res in results.items():
    print(name, {s: (round(res[s].get("auroc", float('nan')), 3),
                     round(res[s].get("recall@fpr<=1%", float('nan')), 3) if res[s].get("recall@fpr<=1%") is not None else None,
                     round(res[s]["fpr@0.5"], 3)) for s in EVAL})
print("written results/stage2.json")
