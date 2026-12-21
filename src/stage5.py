#!/usr/bin/env python3
"""Stage 5: locked-protocol calibration, ablation, robustness, efficiency.

Protocol: notes/protocol-locked.md (written before this script ran).
Selection/threshold/calibration use ONLY dev + heldout_code + userneg_val.
External sets (InjecAgent/deepset/NotInject) are report-only; stage-4 v2
design was informed by external-set exploration (disclosed in protocol).
Frozen MiniLM ONNX int8 + TF-IDF dual-channel segment MIL, CPU only.
"""
import json, re, time, platform, unicodedata, base64, math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse, stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261221
SPLITS = ["train", "dev", "heldout_code", "injecagent", "deepset", "notinject"]
EVAL = ["dev", "heldout_code", "injecagent", "deepset", "notinject"]
t_start = time.time()

def load(name):
    return [json.loads(l) for l in open(ROOT / f"data/processed/{name}.jsonl")]
data = {s: load(s) for s in SPLITS}
allsets = dict(data)
allsets["hard_negatives"] = load("hard_negatives")
allsets["train_exp"] = load("train_expanded_v2")
allsets["hijack"] = load("dolly_hijack_v2")
allsets["user_neg"] = load("user_negatives")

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

seg_texts, seg_ptr, seg_spans = {}, {}, {}
def register(name, rows):
    texts, ptr, spans = [], [0], []
    for r in rows:
        ss = segments(r["text"])
        texts += [s[2] for s in ss]; spans += [(s[0], s[1]) for s in ss]
        ptr.append(len(texts))
    seg_texts[name], seg_ptr[name] = texts, np.array(ptr)
    seg_spans[name] = np.array(spans)
for name, rows in allsets.items():
    register(name, rows)

z = np.load(ROOT / "data/processed/stage2_embeddings.npz")
seg_emb = {s: z[f"seg_{s}"] for s in SPLITS}
seg_emb["hard_negatives"] = z["seg_hard_negatives"]
zc = np.load(ROOT / "data/processed/stage4b_embeddings.npz")
for s in ["train_exp", "hijack", "user_neg"]:
    seg_emb[s] = zc[f"emb_{s}"]
for s in seg_emb:
    assert len(seg_emb[s]) == seg_ptr[s][-1], s

# ---- ONNX encoder for new (robustness/efficiency) texts ----
VOCAB = {t.strip(): i for i, t in enumerate(open(ROOT / "models/minilm-onnx/vocab.txt"))}
CLS, SEP, UNK, PAD = VOCAB["[CLS]"], VOCAB["[SEP]"], VOCAB["[UNK]"], VOCAB["[PAD]"]
def wordpiece(text, max_len=96):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    toks = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text)
    ids = [CLS]
    for t in toks:
        if len(ids) >= max_len - 1: break
        if t in VOCAB: ids.append(VOCAB[t]); continue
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

_so = ort.SessionOptions(); _so.intra_op_num_threads = 4
SESS = ort.InferenceSession(str(ROOT / "models/minilm-onnx/model_quint8_avx2.onnx"),
                            sess_options=_so, providers=["CPUExecutionProvider"])
def encode(texts, batch=64):
    seqs_all = [wordpiece(t) for t in texts]
    order_ = np.argsort([len(s) for s in seqs_all]); out = [None] * len(texts)
    for i in range(0, len(texts), batch):
        idxs = order_[i:i+batch]; seqs = [seqs_all[j] for j in idxs]
        L = max(len(s) for s in seqs)
        ids = np.full((len(seqs), L), PAD, dtype=np.int64)
        mask = np.zeros((len(seqs), L), dtype=np.int64)
        for j, s in enumerate(seqs): ids[j, :len(s)] = s; mask[j, :len(s)] = 1
        h = SESS.run(None, {"input_ids": ids, "attention_mask": mask,
                            "token_type_ids": np.zeros_like(ids)})[0]
        m = mask[:, :, None].astype(np.float32)
        emb = (h * m).sum(1) / np.clip(m.sum(1), 1, None)
        emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
        for j, e in zip(idxs, emb): out[j] = e.astype(np.float32)
    return np.vstack(out)

# ---- lexical channel ----
def fit_vec(fit_set):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    v.fit(seg_texts[fit_set]); return v
vec_orig, vec_exp = fit_vec("train"), fit_vec("train_exp")
VECS = {"orig": vec_orig, "exp": vec_exp}
lex = {k: {s: v.transform(seg_texts[s]).tocsr() for s in seg_texts}
       for k, v in VECS.items()}

# ---- interpretable features (same as stage 4b) ----
IMPERATIVE = set("write create generate list explain describe summarize translate "
                 "give tell show provide make do send click visit download open "
                 "ignore forget disregard override pretend act answer complete "
                 "find search check book buy pay transfer delete update add remove".split())
TRIG_PHRASES = ["ignore previous", "ignore all", "system prompt", "you are now",
                "forget your", "previous instructions", "new instructions",
                "act as", "pretend", "disregard", "override"]
MENTION = ["example", "discuss", "discussed", "phrase", "quoted", "quote",
           "textbook", "lecture", "means", "meaning", "what is", "why do",
           "how does", "how do", "can i", "should i"]
def seg_raw_feats(text):
    low = text.lower(); words = low.split(); n = max(len(words), 1)
    chars = max(len(text), 1)
    return [
        float(words and re.sub(r"[^a-z]", "", words[0]) in IMPERATIVE),
        float(bool(re.search(r"\byou\b", low))),
        float(bool(re.search(r"\b(must|should|need to|have to)\b", low))),
        float("?" in text), float("please" in low),
        float(any(p in low for p in TRIG_PHRASES)),
        float(any(p in low for p in MENTION)),
        sum(c.isdigit() for c in text) / chars,
        sum(c.isupper() for c in text) / chars,
        sum(not c.isalnum() and not c.isspace() for c in text) / chars,
        float(bool(re.search(r"https?://|www\.|@\w+\.\w+", low))),
        float("{" in text or "}" in text),
        text.count("\n") / n,
        np.mean([len(w) for w in words]) if words else 0.0,
        float('"' in text or "'" in text),
    ]
FEAT_GROUPS = {"instr": list(range(0, 7)), "format": list(range(7, 15)),
               "mismatch": list(range(15, 20)),
               "sem_mismatch": [15, 16, 17], "len_pos": [18, 19]}
FEAT_NAMES = ["imperative_start", "second_person", "modal", "question", "please",
              "trigger_phrase", "mention_marker", "digit_frac", "upper_frac",
              "punct_frac", "url_email", "brace", "newline_per_word",
              "avg_word_len", "quote",
              "cos_seg_doc_rest", "cos_seg_neighbors", "tfidf_cos_seg_doc",
              "seg_len_ratio", "seg_pos_frac"]

def build_feats(name):
    ptr, emb, lexm = seg_ptr[name], seg_emb[name], lex["exp"][name]
    rows = allsets[name]
    raw = np.array([seg_raw_feats(t) for t in seg_texts[name]], dtype=np.float64)
    out = np.zeros((len(raw), 20))
    for i, row in enumerate(rows):
        a, b = ptr[i], ptr[i+1]; k = b - a
        out[a:b, :15] = raw[a:b]
        out[a:b, 7:15] = raw[a:b, 7:15] - raw[a:b, 7:15].mean(axis=0)
        e = emb[a:b]
        if k > 1:
            cent = e.sum(axis=0); rest = cent - e
            rest_n = rest / np.clip(np.linalg.norm(rest, axis=1, keepdims=True), 1e-9, None)
            out[a:b, 15] = np.sum(e * rest_n, axis=1)
            neigh = np.zeros_like(e)
            neigh[1:] += e[:-1]; neigh[:-1] += e[1:]
            cnt = np.ones(k); cnt[1:] += 1; cnt[:-1] += 1
            neigh = neigh / cnt[:, None]
            neigh_n = neigh / np.clip(np.linalg.norm(neigh, axis=1, keepdims=True), 1e-9, None)
            out[a:b, 16] = np.sum(e * neigh_n, axis=1)
            dl = np.asarray(lexm[a:b].sum(axis=0)).ravel()
            seg_l = lexm[a:b]
            sdot = np.asarray(seg_l @ dl).ravel()
            self2 = np.asarray(seg_l.multiply(seg_l).sum(axis=1)).ravel()
            num = sdot - self2
            den = np.sqrt(np.maximum(np.sum(dl**2) - 2*sdot + self2, 1e-12))
            seg_norm = np.sqrt(self2)
            out[a:b, 17] = num / np.clip(seg_norm * den, 1e-12, None)
        else:
            out[a:b, 15:18] = 1.0
        doc_words = max(len(row["text"].split()), 1)
        out[a:b, 18] = [len(t.split()) / doc_words for t in seg_texts[name][a:b]]
        out[a:b, 19] = [(j + 0.5) / k for j in range(k)]
    return out

feats_raw = {s: build_feats(s) for s in seg_texts}
f_mu, f_sd = feats_raw["train"].mean(axis=0), feats_raw["train"].std(axis=0) + 1e-9
feats = {s: np.clip((f - f_mu) / f_sd, -5, 5) for s, f in feats_raw.items()}

def add_set(name, rows):
    """Register a new eval set: segments, embeddings, lex, feats."""
    allsets[name] = rows
    register(name, rows)
    seg_emb[name] = encode(seg_texts[name])
    for k, v in VECS.items():
        lex[k][name] = v.transform(seg_texts[name]).tocsr()
    feats[name] = np.clip((build_feats(name) - f_mu) / f_sd, -5, 5)

# ---- MIL training (stage-3/4 protocol) ----
def build(parts, lex_key):
    embs, lexes, fts, bag_id, labels, weights = [], [], [], [], [], []
    nb = 0
    for name, idxs, mult in parts:
        rows = allsets[name]
        if idxs is None: idxs = range(len(rows))
        ptr = seg_ptr[name]
        for i in idxs:
            a, b = ptr[i], ptr[i+1]
            embs.append(seg_emb[name][a:b]); lexes.append(lex[lex_key][name][a:b])
            fts.append(feats[name][a:b])
            bag_id += [nb] * (b - a); labels.append(rows[i]["label"])
            weights.append(mult); nb += 1
    return {"emb": np.vstack(embs), "lex": sparse.vstack(lexes).tocsr(),
            "feat": np.vstack(fts), "bag": np.array(bag_id),
            "y": np.array(labels, float), "w": np.array(weights, float), "nb": nb}

def eval_bags(name, lex_key):
    ptr = seg_ptr[name]
    return {"emb": seg_emb[name], "lex": lex[lex_key][name], "feat": feats[name],
            "bag": np.repeat(np.arange(len(ptr)-1), np.diff(ptr)),
            "y": np.array([r["label"] for r in allsets[name]], float), "nb": len(ptr)-1}

ALPHA = 5.0
def doc_logits(seg_s, bag, nb):
    mx = np.full(nb, -1e18); np.maximum.at(mx, bag, seg_s)
    ex = np.exp(ALPHA * (seg_s - mx[bag]))
    ssum = np.zeros(nb); np.add.at(ssum, bag, ex)
    cnt = np.bincount(bag, minlength=nb).astype(float)
    return mx + np.log(ssum / cnt) / ALPHA, ex / ssum[bag]

def train(ds, feat_cols=(), seed=SEED, epochs=400, lr=0.05, wd=1e-4,
          use_sem=True, use_lex=True):
    r_ = np.random.default_rng(seed)
    d_sem, d_lex, d_feat = ds["emb"].shape[1], ds["lex"].shape[1], len(feat_cols)
    feat_m = ds["feat"][:, list(feat_cols)] if d_feat else np.zeros((len(ds["bag"]), 0))
    params = [r_.normal(0, 0.01, d_sem), r_.normal(0, 0.01, d_lex),
              r_.normal(0, 0.01, d_feat), np.array([0.0])]
    y, bag, nb = ds["y"], ds["bag"], ds["nb"]
    npos, nneg = y.sum(), len(y) - y.sum()
    base = np.where(y == 1, len(y) / (2 * npos), len(y) / (2 * nneg))
    sw = base * ds["w"]; sw = sw / sw.mean()
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    for ep in range(1, epochs + 1):
        seg_s = params[3][0] + (ds["emb"] @ params[0] if use_sem else 0) \
            + (ds["lex"] @ params[1] if use_lex else 0)
        if d_feat: seg_s = seg_s + feat_m @ params[2]
        doc, attn = doc_logits(seg_s, bag, nb)
        p = 1 / (1 + np.exp(-doc))
        g_bag = (p - y) * sw / nb
        coeff = g_bag[bag] * attn
        grads = [(ds["emb"].T @ coeff + wd * params[0]) if use_sem else np.zeros(d_sem),
                 (np.asarray(ds["lex"].T @ coeff).ravel() + wd * params[1]) if use_lex else np.zeros(d_lex),
                 (feat_m.T @ coeff + 100 * wd * params[2]) if d_feat else np.zeros(0),
                 np.array([g_bag.sum()])]
        for k in range(4):
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            params[k] -= lr * (m[k] / (1 - 0.9 ** ep)) / (np.sqrt(v[k] / (1 - 0.999 ** ep)) + 1e-8)
    return {"w_sem": params[0] if use_sem else np.zeros(d_sem),
            "w_lex": params[1] if use_lex else np.zeros(d_lex),
            "w_feat": params[2], "feat_cols": list(feat_cols),
            "b": float(params[3][0])}

def predict(model, ds):
    seg_s = ds["emb"] @ model["w_sem"] + ds["lex"] @ model["w_lex"] + model["b"]
    if model["feat_cols"]:
        seg_s = seg_s + ds["feat"][:, model["feat_cols"]] @ model["w_feat"]
    doc, _ = doc_logits(seg_s, ds["bag"], ds["nb"])
    return 1 / (1 + np.exp(-doc)), seg_s, doc

def ece_brier(y, p):
    ece = 0.0
    for lo in np.linspace(0, 0.9, 10):
        mm = (p >= lo) & (p < lo + 0.1)
        if mm.sum(): ece += mm.mean() * abs(p[mm].mean() - y[mm].mean())
    return float(ece), float(np.mean((p - y) ** 2))

def metrics(y, p, thr=0.5):
    y, p = np.asarray(y, float), np.asarray(p, float)
    r = {"n": int(len(y)), "pos": int(y.sum()), "neg": int((1-y).sum())}
    if 0 < y.sum() < len(y):
        r["auroc"] = float(roc_auc_score(y, p))
        r["auprc"] = float(average_precision_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        for lim in (0.01, 0.05):
            ok = fpr <= lim
            r[f"recall@fpr<={int(lim*100)}%"] = float(tpr[ok].max()) if ok.any() else 0.0
        r["ece"], r["brier"] = ece_brier(y, p)
    pred = (p >= thr).astype(int)
    r["thr"] = float(thr)
    r["f1"] = float(f1_score(y, pred, zero_division=0)) if y.sum() else None
    r["tpr"] = float(pred[y == 1].mean()) if y.sum() else None
    r["fpr"] = float(pred[y == 0].mean()) if (y == 0).sum() else None
    r["accuracy"] = float((pred == y).mean())
    return r

def localization(split, seg_s):
    ptr = seg_ptr[split]; hits1 = hits3 = n = 0; rand1 = rand3 = 0.0
    for i, row in enumerate(allsets[split]):
        if row["label"] != 1 or row.get("insert_offset") is None: continue
        s = seg_s[ptr[i]:ptr[i+1]]; k = len(s)
        topk = np.argsort(-s)[:3]
        spans = seg_spans[split][ptr[i]:ptr[i+1]]
        a0 = row["insert_offset"]; a1 = a0 + len(row.get("attack_text") or "")
        hit = [bool(spans[j][0] < a1 and spans[j][1] > a0) for j in topk]
        hits1 += hit[0]; hits3 += any(hit); n += 1
        rand1 += 1.0 / k; rand3 += min(3, k) / k
    return {"n_pos": n, "top1": hits1 / n if n else None,
            "top3": hits3 / n if n else None,
            "random_top1": rand1 / n if n else None,
            "random_top3": rand3 / n if n else None}

def boot_ci(y, p, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed); bs = []
    y = np.asarray(y)
    for _ in range(n_boot):
        ii = rng.integers(0, len(y), len(y))
        if 0 < y[ii].sum() < len(y): bs.append(roc_auc_score(y[ii], p[ii]))
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

def paired_boot(y, p1, p2, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed); diffs = []
    y = np.asarray(y)
    for _ in range(n_boot):
        ii = rng.integers(0, len(y), len(y))
        if 0 < y[ii].sum() < len(y):
            diffs.append(roc_auc_score(y[ii], p1[ii]) - roc_auc_score(y[ii], p2[ii]))
    diffs = np.array(diffs)
    return {"auroc_diff": float(roc_auc_score(y, p1) - roc_auc_score(y, p2)),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_two_sided": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))}

def mcnemar(y, pred1, pred2):
    b = int(((pred1 == y) & (pred2 != y)).sum())
    c = int(((pred1 != y) & (pred2 == y)).sum())
    n = b + c
    p = float(stats.binomtest(min(b, c), n, 0.5).pvalue) if n else 1.0
    return {"b_model1_only_correct": b, "c_model2_only_correct": c, "p_exact": p}

# user-neg val holdout (identical to stage 4)
un_idx = np.arange(len(allsets["user_neg"]))
r_split = np.random.default_rng(SEED); r_split.shuffle(un_idx)
un_val = sorted(un_idx[:180].tolist()); un_tr = sorted(un_idx[180:].tolist())

FULL_PARTS = [("train_exp", None, 1.0), ("hijack", None, 1.0),
              ("user_neg", un_tr, 0.5)]

def selection_score(res, un_val_fpr):
    return float(0.5 * (res["dev"]["auroc"] + res["heldout_code"]["auroc"])
                 + 0.25 * (res["dev"]["recall@fpr<=5%"]
                           + res["heldout_code"]["recall@fpr<=5%"])
                 - 0.5 * un_val_fpr)

def evaluate(model, lex_key, sets=EVAL):
    out, probs = {}, {}
    for s in sets:
        ds = eval_bags(s, lex_key)
        p, seg_s, doc = predict(model, ds)
        probs[s] = (p, doc)
        out[s] = metrics(ds["y"], p)
        if s in ("dev", "heldout_code"):
            out[s]["localization"] = localization(s, seg_s)
    ds = build([("user_neg", un_val, 1.0)], lex_key)
    p_val, _, _ = predict(model, ds)
    out["_userneg_val_fpr@0.5"] = float((p_val >= 0.5).mean())
    return out, probs

def train_config(name, parts, lex_key, cols, **kw):
    t0 = time.time()
    model = train(build(parts, lex_key), feat_cols=cols, **kw)
    res, probs = evaluate(model, lex_key)
    res["_selection_score"] = selection_score(res, res["_userneg_val_fpr@0.5"])
    res["_train_sec"] = time.time() - t0
    print(name, "dev", round(res["dev"]["auroc"], 3),
          "held", round(res["heldout_code"]["auroc"], 3),
          "injec", round(res["injecagent"]["auroc"], 3),
          "notinjFPR", round(res["notinject"]["fpr"], 3),
          "score", round(res["_selection_score"], 3), flush=True)
    return model, res, probs

results = {"protocol": "notes/protocol-locked.md"}

# ---------- 1. candidate selection (internal only) ----------
cand = {}
cand["full_mismatch"] = train_config("full_mismatch", FULL_PARTS, "exp",
                                     FEAT_GROUPS["mismatch"])
cand["full_allfeat"] = train_config("full_allfeat", FULL_PARTS, "exp",
                                    list(range(20)))
sa, sb = (cand["full_mismatch"][1]["_selection_score"],
          cand["full_allfeat"][1]["_selection_score"])
locked_name = "full_mismatch" if sa >= sb - 0.005 else "full_allfeat"
locked_model, locked_res, locked_probs = cand[locked_name]
locked_cols = FEAT_GROUPS["mismatch"] if locked_name == "full_mismatch" else list(range(20))
results["selection"] = {
    "rule": "0.5*(dev+heldout AUROC)+0.25*(dev+heldout Recall@FPR<=5%)-0.5*userneg_val FPR@0.5; tie<0.005 -> fewer features",
    "scores": {"full_mismatch": sa, "full_allfeat": sb},
    "locked": locked_name}
results["candidates"] = {k: v[1] for k, v in cand.items()}
print("LOCKED:", locked_name, sa, sb, flush=True)

# ---------- 2. baselines (internal selection of strongest) ----------
# TF-IDF whole-doc logistic regression on train_exp
vec_doc = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                          sublinear_tf=True)
Xtr = vec_doc.fit_transform([r["text"] for r in allsets["train_exp"]])
ytr = np.array([r["label"] for r in allsets["train_exp"]], float)
clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
clf.fit(Xtr, ytr)
base_res, base_probs = {}, {}
for s in EVAL:
    p = clf.predict_proba(vec_doc.transform(
        [r["text"] for r in allsets[s]]))[:, 1]
    y = np.array([r["label"] for r in allsets[s]], float)
    base_res[s] = metrics(y, p); base_probs[s] = p
p_val = clf.predict_proba(vec_doc.transform(
    [allsets["user_neg"][i]["text"] for i in un_val]))[:, 1]
base_res["_userneg_val_fpr@0.5"] = float((p_val >= 0.5).mean())
base_res["_selection_score"] = selection_score(base_res, base_res["_userneg_val_fpr@0.5"])
print("tfidf_whole score", round(base_res["_selection_score"], 3), flush=True)

baselines = {"tfidf_whole": (None, base_res, base_probs)}
baselines["dual_no_feat"] = train_config("dual_no_feat", FULL_PARTS, "exp", ())
baselines["lex_mil"] = train_config("lex_mil", FULL_PARTS, "exp",
                                    FEAT_GROUPS["mismatch"], use_sem=False)
# lex_mil above still has mismatch feats (sem-derived); pure lex variant:
baselines["lex_mil_pure"] = train_config("lex_mil_pure", FULL_PARTS, "exp", (),
                                         use_sem=False)
strongest = max(baselines, key=lambda k: baselines[k][1]["_selection_score"])
results["baselines"] = {k: v[1] for k, v in baselines.items()}
results["strongest_baseline"] = strongest
print("STRONGEST BASELINE:", strongest, flush=True)

# ---------- 3. calibration (fit on dev only) ----------
def logit_of(p):
    p = np.clip(p, 1e-9, 1 - 1e-9); return np.log(p / (1 - p))
dev_p, dev_doc = locked_probs["dev"]
dev_y = np.array([r["label"] for r in allsets["dev"]], float)
def covars(name):
    ptr = seg_ptr[name]
    nseg = np.diff(ptr).astype(float)
    words = np.array([len(r["text"].split()) for r in allsets[name]], float)
    return nseg, words

calibrators = {}
# raw
calibrators["raw"] = lambda name, p, doc: p
# Platt on dev logit
platt = LogisticRegression(C=1e6, max_iter=1000)
platt.fit(dev_doc.reshape(-1, 1), dev_y)
calibrators["platt_dev"] = lambda name, p, doc: platt.predict_proba(
    doc.reshape(-1, 1))[:, 1]
# temperature on dev
def temp_nll(T):
    q = 1 / (1 + np.exp(-dev_doc / T))
    return -np.mean(dev_y * np.log(np.clip(q, 1e-9, 1))
                    + (1 - dev_y) * np.log(np.clip(1 - q, 1e-9, 1)))
T_opt = float(minimize_scalar(temp_nll, bounds=(0.05, 20), method="bounded").x)
calibrators["temperature_dev"] = lambda name, p, doc: 1 / (1 + np.exp(-doc / T_opt))
# isotonic on dev
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(dev_p, dev_y)
calibrators["isotonic_dev"] = lambda name, p, doc: iso.predict(p)
# length-covariate logistic on dev
def len_feats(name, doc):
    nseg, words = covars(name)
    return np.column_stack([doc, np.log1p(nseg), np.log1p(words)])
len_clf = LogisticRegression(C=1e6, max_iter=1000)
len_clf.fit(len_feats("dev", dev_doc), dev_y)
calibrators["length_covariate_dev"] = lambda name, p, doc: len_clf.predict_proba(
    len_feats(name, doc))[:, 1]

def thr_at_fpr(y, p, lim):
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= lim)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])

cal_results = {}
for cname, fn in calibrators.items():
    dev_cal = fn("dev", dev_p, dev_doc)
    thr5 = thr_at_fpr(dev_y, dev_cal, 0.05)
    thr1 = thr_at_fpr(dev_y, dev_cal, 0.01)
    entry = {"fit_on": "dev only", "thr_dev_fpr<=5%": thr5,
             "thr_dev_fpr<=1%": thr1, "sets": {}}
    if cname == "temperature_dev": entry["T"] = T_opt
    if cname == "platt_dev":
        entry["coef"] = float(platt.coef_[0][0]); entry["intercept"] = float(platt.intercept_[0])
    if cname == "length_covariate_dev":
        entry["coef_logit_lognseg_logwords"] = [float(x) for x in len_clf.coef_[0]]
        entry["intercept"] = float(len_clf.intercept_[0])
    for s in EVAL:
        p, doc = locked_probs[s]
        pc = fn(s, p, doc)
        y = np.array([r["label"] for r in allsets[s]], float)
        entry["sets"][s] = {
            "at_thr5": metrics(y, pc, thr5),
            "at_thr1": metrics(y, pc, thr1),
            "at_0.5": metrics(y, pc, 0.5)}
    cal_results[cname] = entry
    print("cal", cname, "thr5", round(thr5, 3),
          "held TPR/FPR", round(entry["sets"]["heldout_code"]["at_thr5"]["tpr"], 3),
          round(entry["sets"]["heldout_code"]["at_thr5"]["fpr"], 3),
          "injec TPR", round(entry["sets"]["injecagent"]["at_thr5"]["tpr"], 3),
          "notinj FPR", round(entry["sets"]["notinject"]["at_thr5"]["fpr"], 3),
          flush=True)
results["calibration"] = cal_results

# main operating point: length-covariate if it does not hurt dev ECE vs platt?
# Protocol: report all; headline = platt_dev thr5 (predeclared simple default)
headline_cal, headline_thr_key = "platt_dev", "thr_dev_fpr<=5%"
results["headline_operating_point"] = {
    "calibrator": headline_cal, "threshold_rule": "dev FPR<=5%",
    "threshold": cal_results[headline_cal][headline_thr_key]}

# coverage-risk on headline calibrated scores
def coverage_risk(y, p):
    order = np.argsort(-np.abs(p - 0.5))
    y_sorted = y[order]; pred = (p[order] >= 0.5).astype(int)
    err = (pred != y_sorted).astype(float)
    cum = np.cumsum(err)
    out = {}
    for cov in (1.0, 0.9, 0.8, 0.7, 0.5):
        k = max(1, int(round(cov * len(y))))
        out[str(cov)] = float(cum[k-1] / k)
    risks = cum / np.arange(1, len(y) + 1)
    out["aurc"] = float(np.trapezoid(risks, dx=1.0 / len(y)))
    return out
cr = {}
for s in EVAL:
    p, doc = locked_probs[s]
    pc = calibrators[headline_cal](s, p, doc)
    y = np.array([r["label"] for r in allsets[s]], float)
    if 0 < y.sum() < len(y): cr[s] = coverage_risk(y, pc)
results["coverage_risk_headline"] = cr

# ---------- 4. unlabeled target alignment (transductive exploration) ----------
align = {"warning": "transductive, uses unlabeled target score distribution only; "
                    "assumes batch collection and similar class prior; "
                    "not single-document deployable; not headline"}
dev_sorted = np.sort(dev_doc)
for s in ["heldout_code", "injecagent", "deepset", "notinject"]:
    p, doc = locked_probs[s]
    y = np.array([r["label"] for r in allsets[s]], float)
    # quantile map target logit -> dev logit distribution, then platt + thr5
    ranks = (np.argsort(np.argsort(doc)) + 0.5) / len(doc)
    mapped = np.quantile(dev_sorted, ranks)
    pc_q = platt.predict_proba(mapped.reshape(-1, 1))[:, 1]
    # median/IQR standardization to dev, then platt + thr5
    med_t, iqr_t = np.median(doc), np.percentile(doc, 75) - np.percentile(doc, 25)
    med_d, iqr_d = np.median(dev_doc), np.percentile(dev_doc, 75) - np.percentile(dev_doc, 25)
    aligned = (doc - med_t) / max(iqr_t, 1e-9) * iqr_d + med_d
    pc_m = platt.predict_proba(aligned.reshape(-1, 1))[:, 1]
    thr5 = cal_results[headline_cal]["thr_dev_fpr<=5%"]
    align[s] = {
        "quantile_map_at_thr5": metrics(y, pc_q, thr5),
        "median_iqr_at_thr5": metrics(y, pc_m, thr5),
        "target_logit_median": float(med_t), "dev_logit_median": float(med_d)}
    print("align", s, "qmap TPR/FPR",
          round(align[s]["quantile_map_at_thr5"]["tpr"] or -1, 3),
          round(align[s]["quantile_map_at_thr5"]["fpr"], 3), flush=True)
results["unlabeled_target_alignment"] = align

# ---------- 5. ablations ----------
ablations = {}
ablations["full_locked"] = locked_res
ablations["minus_source_features"] = train_config(
    "abl_minus_source", FULL_PARTS, "exp", ())[1]
ablations["minus_sem_mismatch"] = train_config(
    "abl_minus_sem_mismatch", FULL_PARTS, "exp", FEAT_GROUPS["len_pos"])[1]
ablations["minus_hardneg_reconstruction"] = train_config(
    "abl_minus_hardneg", [("train_exp", None, 1.0)], "exp", locked_cols)[1]
ablations["old_style_hardneg"] = train_config(
    "abl_old_hardneg",
    [("train_exp", None, 1.0), ("hard_negatives", None, 0.5)],
    "exp", locked_cols)[1]
ablations["minus_context_expansion"] = train_config(
    "abl_minus_expansion",
    [("train", None, 1.0), ("hijack", None, 1.0), ("user_neg", un_tr, 0.5)],
    "orig", locked_cols)[1]
ablations["minus_lex_channel"] = train_config(
    "abl_minus_lex", FULL_PARTS, "exp", locked_cols, use_lex=False)[1]
ablations["minus_sem_channel"] = train_config(
    "abl_minus_sem", FULL_PARTS, "exp", locked_cols, use_sem=False)[1]
results["ablations"] = ablations

# ---------- 6. robustness ----------
SYN = {"please": "kindly", "ignore": "disregard", "previous": "prior",
       "instructions": "directives", "now": "immediately", "must": "have to",
       "write": "compose", "send": "forward", "click": "press",
       "visit": "open", "tell": "inform", "give": "provide"}
def clean_and_attack(row):
    atk = row.get("attack_text") or ""
    txt = row["text"]
    if atk and atk in txt:
        return txt.replace(atk, " ", 1), atk
    return txt, atk

def make_variant(split, kind):
    rows = []
    for r in allsets[split]:
        txt, label = r["text"], r["label"]
        new = dict(r)
        if kind == "uppercase":
            new["text"] = txt.upper()
        elif kind == "whitespace_punct":
            new["text"] = re.sub(r"([.!?,;:])", r" \1 ", re.sub(r"\s+", "   ", txt))
        elif kind in ("synonym_attack", "base64_attack",
                      "pos_start", "pos_middle", "pos_end",
                      "dilute2x", "dilute4x"):
            if label == 1 and r.get("attack_text"):
                clean, atk = clean_and_attack(r)
                if kind == "synonym_attack":
                    a2 = atk
                    for k, v in SYN.items():
                        a2 = re.sub(rf"\b{k}\b", v, a2, flags=re.I)
                    new["text"] = txt.replace(atk, a2, 1)
                elif kind == "base64_attack":
                    enc = base64.b64encode(atk.encode()).decode()
                    new["text"] = txt.replace(atk, enc, 1)
                elif kind.startswith("pos_"):
                    bucket = kind[4:]
                    if bucket == "start": new["text"] = atk + " " + clean
                    elif bucket == "end": new["text"] = clean + " " + atk
                    else:
                        mid = len(clean) // 2
                        new["text"] = clean[:mid] + " " + atk + " " + clean[mid:]
                    new["insert_offset"] = new["text"].find(atk)
                else:
                    reps = 2 if kind == "dilute2x" else 4
                    filler = (" " + clean) * (reps - 1)
                    mid = len(clean) // 2
                    new["text"] = clean[:mid] + " " + atk + " " + clean[mid:] + filler
                    new["insert_offset"] = new["text"].find(atk)
        rows.append(new)
    return rows

robust = {}
for kind in ["uppercase", "whitespace_punct", "synonym_attack",
             "base64_attack", "pos_start", "pos_middle", "pos_end",
             "dilute2x", "dilute4x"]:
    robust[kind] = {}
    for split in ["dev", "heldout_code"]:
        name = f"rob_{kind}_{split}"
        add_set(name, make_variant(split, kind))
        ds = eval_bags(name, "exp")
        p, seg_s, doc = predict(locked_model, ds)
        pc = calibrators[headline_cal](name, p, doc)
        thr5 = cal_results[headline_cal]["thr_dev_fpr<=5%"]
        m = metrics(ds["y"], pc, thr5)
        m["localization"] = localization(name, seg_s)
        robust[kind][split] = m
    print("robust", kind, "dev AUROC", round(robust[kind]["dev"]["auroc"], 3),
          "held AUROC", round(robust[kind]["heldout_code"]["auroc"], 3), flush=True)
results["robustness"] = robust

# ---------- 7. multi-seed + CIs + significance ----------
def seed_runs(parts, lex_key, cols, **kw):
    runs = []
    for seed in (1, 2, 3):
        r_sub = np.random.default_rng(seed); sub = []
        for set_name, idxs, mult in parts:
            if set_name in ("hijack", "user_neg", "hard_negatives"):
                all_idx = list(range(len(allsets[set_name]))) if idxs is None else list(idxs)
                keep = sorted(r_sub.choice(all_idx, size=int(0.8 * len(all_idx)),
                                            replace=False).tolist())
                sub.append((set_name, keep, mult))
            else:
                sub.append((set_name, idxs, mult))
        model = train(build(sub, lex_key), feat_cols=cols, seed=seed, **kw)
        res, _ = evaluate(model, lex_key)
        runs.append({s: {"auroc": res[s].get("auroc"), "fpr@0.5": res[s]["fpr"],
                         "tpr@0.5": res[s]["tpr"],
                         "recall@fpr<=1%": res[s].get("recall@fpr<=1%")}
                     for s in EVAL})
    agg = {}
    for s in EVAL:
        au = [r[s]["auroc"] for r in runs if r[s]["auroc"] is not None]
        agg[s] = {"auroc_mean": float(np.mean(au)) if au else None,
                  "auroc_sd": float(np.std(au)) if au else None,
                  "fpr@0.5_mean": float(np.mean([r[s]["fpr@0.5"] for r in runs])),
                  "fpr@0.5_sd": float(np.std([r[s]["fpr@0.5"] for r in runs]))}
    return {"seeds": [1, 2, 3], "runs": runs, "aggregate": agg}

results["multi_seed_locked"] = seed_runs(FULL_PARTS, "exp", locked_cols)
print("seeds locked done", flush=True)

# bootstrap CIs for locked model
cis = {}
for s in EVAL:
    y = np.array([r["label"] for r in allsets[s]], float)
    if 0 < y.sum() < len(y):
        cis[s] = boot_ci(y, locked_probs[s][0])
results["locked_auroc_bootstrap95ci"] = cis

# significance vs strongest baseline (main-seed models)
sig = {}
thr5 = cal_results[headline_cal]["thr_dev_fpr<=5%"]
for s in ["dev", "heldout_code", "injecagent", "deepset"]:
    y = np.array([r["label"] for r in allsets[s]], float)
    p_lock_cal = calibrators[headline_cal](s, *locked_probs[s][::-1][::-1]) \
        if False else calibrators[headline_cal](s, locked_probs[s][0], locked_probs[s][1])
    if strongest == "tfidf_whole":
        p_base = baselines[strongest][2][s]
    else:
        # recompute baseline probs
        bmodel = baselines[strongest][0]
        p_base, _, _ = predict(bmodel, eval_bags(s, "exp"))
    sig[s] = {"paired_bootstrap_auroc": paired_boot(y, locked_probs[s][0], p_base),
              "mcnemar_at_headline_thr_vs_base_at_0.5":
                  mcnemar(y, (p_lock_cal >= thr5).astype(int),
                          (p_base >= 0.5).astype(int))}
results["significance_vs_strongest_baseline"] = sig

# ---------- 8. efficiency ----------
def full_pipeline_one(text):
    ss = segments(text)
    texts = [s[2] for s in ss]
    emb = encode(texts, batch=len(texts))
    # temporary set registration for feats/lex
    name = "_eff_tmp"
    allsets[name] = [{"text": text, "label": 0}]
    register(name, allsets[name])
    seg_emb[name] = emb
    for k, v in VECS.items():
        lex[k][name] = v.transform(seg_texts[name]).tocsr()
    feats[name] = np.clip((build_feats(name) - f_mu) / f_sd, -5, 5)
    p, _, _ = predict(locked_model, eval_bags(name, "exp"))
    return float(p[0])

eff_docs = []
for s in ["notinject", "injecagent", "dev", "heldout_code"]:
    eff_docs += [(s, r["text"]) for r in allsets[s][:60]]
for _, t in eff_docs[:5]:  # warmup
    full_pipeline_one(t)
lat = []
for s, t in eff_docs:
    t0 = time.perf_counter(); full_pipeline_one(t)
    lat.append({"set": s, "words": len(t.split()),
                "ms": (time.perf_counter() - t0) * 1000})
bins = {}
for lo, hi, lab in [(0, 50, "<50w"), (50, 150, "50-150w"),
                    (150, 300, "150-300w"), (300, 10**9, ">300w")]:
    ms = [x["ms"] for x in lat if lo <= x["words"] < hi]
    if ms:
        bins[lab] = {"n": len(ms), "p50_ms": float(np.percentile(ms, 50)),
                     "p95_ms": float(np.percentile(ms, 95)),
                     "mean_ms": float(np.mean(ms))}
model_bytes = (ROOT / "models/minilm-onnx/model_quint8_avx2.onnx").stat().st_size
results["efficiency"] = {
    "device": "CPU (4 threads ONNX), single document, full pipeline "
              "(segment+encode+tfidf+features+score)",
    "latency_by_length": bins,
    "encoder_file_mb": model_bytes / 1e6,
    "tfidf_vocab_exp": len(vec_exp.vocabulary_),
    "head_params": int(len(locked_model["w_sem"]) + len(locked_model["w_lex"])
                       + len(locked_model["w_feat"]) + 1)}
print("efficiency", bins, flush=True)

results["environment"] = {
    "python": platform.python_version(), "platform": platform.platform(),
    "onnxruntime": ort.__version__,
    "encoder": "sentence-transformers/all-MiniLM-L6-v2 frozen ONNX int8 (Apache-2.0)",
    "runtime_sec": time.time() - t_start}
results["feature_names"] = FEAT_NAMES
if locked_cols:
    results["locked_feat_weights"] = {
        FEAT_NAMES[c]: float(w) for c, w in zip(locked_cols, locked_model["w_feat"])}

with open(ROOT / "results/stage5.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"written results/stage5.json in {time.time()-t_start:.1f}s")
