#!/usr/bin/env python3
"""Stage 6: mixed-length training, short-doc internal val, decode preprocessing,
untouched LLMail-Inject one-shot validation. Protocol: notes/protocol-locked-v2.md
(written before this script ran). Candidates selected on internal sets only;
external sets evaluated after freeze. Frozen MiniLM ONNX int8 + TF-IDF MIL, CPU."""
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

# ================= Stage 6 =================
import urllib.request, urllib.parse
results = {"protocol": "notes/protocol-locked-v2.md"}
rng = np.random.default_rng(SEED)

def clean_text(row):
    atk = row.get("attack_text") or ""
    txt = row["text"]
    return txt.replace(atk, " ", 1) if atk and atk in txt else txt

def first_words(text, n):
    return " ".join(text.split()[:n])

def short_embedded(row, n_ctx=25):
    atk = row.get("attack_text") or ""
    ctx = first_words(clean_text(row), n_ctx)
    text = (ctx + " " + atk).strip()
    return {"text": text, "label": 1, "attack_text": atk,
            "insert_offset": text.find(atk) if atk else None}

# ---- short_val from dev + heldout (internal, protocol sec.2) ----
short_rows = []
for split in ["dev", "heldout_code"]:
    for r in allsets[split]:
        if r["label"] == 1 and r.get("attack_text"):
            row = short_embedded(r, 25); row["src"] = split
        else:
            row = {"text": first_words(r["text"], 25), "label": 0,
                   "attack_text": None, "insert_offset": None, "src": split}
        short_rows.append(row)
add_set("short_val", short_rows)
print("short_val", len(short_rows), "pos", sum(r["label"] for r in short_rows),
      "med words", int(np.median([len(r["text"].split()) for r in short_rows])), flush=True)

# ---- mixed-length augmentation sets (protocol sec.3) ----
def make_aug(base_name, prefix):
    base = allsets[base_name]
    pos = [r for r in base if r["label"] == 1 and r.get("attack_text")]
    neg = [r for r in base if r["label"] == 0]
    hij = allsets["hijack"]
    short_pos = [short_embedded(r, 25) for r in hij]
    take = min(700, len(pos))
    idx = rng.choice(len(pos), size=take, replace=False)
    short_pos += [short_embedded(pos[i], 25) for i in idx]
    short_neg = [{"text": first_words(r["text"], 25), "label": 0,
                  "attack_text": None, "insert_offset": None} for r in neg]
    take_m = min(500, len(base))
    midx = rng.choice(len(base), size=take_m, replace=False)
    medium = []
    for i in midx:
        r = base[i]
        if r["label"] == 1 and r.get("attack_text"):
            medium.append(short_embedded(r, 60))
        else:
            medium.append({"text": first_words(r["text"], 80), "label": 0,
                           "attack_text": None, "insert_offset": None})
    add_set(prefix + "_short_pos", short_pos)
    add_set(prefix + "_short_neg", short_neg)
    add_set(prefix + "_medium", medium)
    return [(prefix + "_short_pos", None, 1.0),
            (prefix + "_short_neg", None, 1.0),
            (prefix + "_medium", None, 1.0)]

aug_exp = make_aug("train_exp", "augexp")
aug_orig = make_aug("train", "augorig")
standalone_rows = [{"text": r["attack_text"], "label": 1,
                    "attack_text": r["attack_text"], "insert_offset": 0}
                   for r in allsets["hijack"] if r.get("attack_text")]
add_set("aug_standalone", standalone_rows)
print("aug sets built", flush=True)

INTERNAL = ["dev", "heldout_code", "short_val"]
def probs_on(model, lex_key, name):
    ds = eval_bags(name, lex_key)
    p, seg_s, doc = predict(model, ds)
    return p, seg_s, doc, ds["y"]

def calibrate_and_thr(model, lex_key):
    """Platt on dev+short_val; thr at combined FPR<=5% / <=1% (protocol sec.5)."""
    docs, ys = [], []
    for s in ["dev", "short_val"]:
        _, _, doc, y = probs_on(model, lex_key, s)
        docs.append(doc); ys.append(y)
    doc_c, y_c = np.concatenate(docs), np.concatenate(ys)
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(doc_c.reshape(-1, 1), y_c)
    p_c = platt.predict_proba(doc_c.reshape(-1, 1))[:, 1]
    def thr_at(lim):
        fpr, tpr, thr = roc_curve(y_c, p_c)
        ok = np.where(fpr <= lim)[0]
        return float(thr[ok[-1]]) if len(ok) else float(thr[0])
    return platt, thr_at(0.05), thr_at(0.01)

def internal_eval(model, lex_key):
    platt, thr5, thr1 = calibrate_and_thr(model, lex_key)
    out = {"thr5": thr5, "thr1": thr1,
           "platt_coef": float(platt.coef_[0][0]),
           "platt_intercept": float(platt.intercept_[0]), "sets": {}}
    for s in INTERNAL:
        p, seg_s, doc, y = probs_on(model, lex_key, s)
        pc = platt.predict_proba(doc.reshape(-1, 1))[:, 1]
        m = metrics(y, pc, thr5)
        m["at_thr1"] = metrics(y, pc, thr1)
        m["raw_at_0.5"] = metrics(y, p, 0.5)
        m["localization"] = localization(s, seg_s)
        m["logit_median"] = float(np.median(doc))
        out["sets"][s] = m
    ds = build([("user_neg", un_val, 1.0)], lex_key)
    p, _, doc = predict(model, ds)
    pc = platt.predict_proba(doc.reshape(-1, 1))[:, 1]
    out["userneg_val_fpr@thr5"] = float((pc >= thr5).mean())
    out["userneg_val_fpr@0.5raw"] = float((p >= 0.5).mean())
    S = out["sets"]
    out["selection_score"] = float(
        0.25 * np.mean([S["dev"]["auroc"], S["heldout_code"]["auroc"]])
        + 0.25 * S["short_val"]["auroc"]
        + 0.15 * np.mean([S[s]["recall@fpr<=5%"] for s in INTERNAL])
        + 0.20 * S["short_val"]["tpr"]
        - 0.30 * out["userneg_val_fpr@thr5"])
    return out, platt

CANDS = {
    "A_allfeat_nomixed": (FULL_PARTS, "exp", list(range(20)), {}),
    "B_allfeat_mixed": (FULL_PARTS + aug_exp, "exp", list(range(20)), {}),
    "C_mismatch_mixed": (FULL_PARTS + aug_exp, "exp", FEAT_GROUPS["mismatch"], {}),
    "D_allfeat_mixed_noexp": ([("train", None, 1.0), ("hijack", None, 1.0),
                               ("user_neg", un_tr, 0.5)] + aug_orig,
                              "orig", list(range(20)), {}),
    "E_allfeat_mixed_standalone": (FULL_PARTS + aug_exp +
                                   [("aug_standalone", None, 1.0)],
                                   "exp", list(range(20)), {}),
    "F_allfeat_nolenpos_mixed": (FULL_PARTS + aug_exp, "exp",
                                 [c for c in range(20) if c not in (18, 19)], {}),
    "G_lex_mismatch_mixed": (FULL_PARTS + aug_exp, "exp",
                             FEAT_GROUPS["mismatch"], {"use_sem": False}),
}
cand_models, cand_res = {}, {}
for name, (parts, lex_key, cols, kw) in CANDS.items():
    t0 = time.time()
    model = train(build(parts, lex_key), feat_cols=cols, **kw)
    res, platt = internal_eval(model, lex_key)
    res["train_eval_sec"] = time.time() - t0
    cand_models[name] = (model, lex_key, cols, kw, parts, platt)
    cand_res[name] = res
    S = res["sets"]
    print(name, "score", round(res["selection_score"], 3),
          "dev", round(S["dev"]["auroc"], 3), "held", round(S["heldout_code"]["auroc"], 3),
          "short", round(S["short_val"]["auroc"], 3),
          "shortTPR@thr", round(S["short_val"]["tpr"], 3),
          "heldFPR@thr", round(S["heldout_code"]["fpr"], 3),
          "unFPR", round(res["userneg_val_fpr@thr5"], 3), flush=True)
results["candidates_internal"] = cand_res

# selection with predeclared tie-breaks: fewer features, no standalone, keep expansion
def tie_key(name):
    parts, lex_key, cols, kw = CANDS[name]
    return (len(cols), 1 if "standalone" in name else 0,
            1 if "noexp" in name else 0)
best_score = max(r["selection_score"] for r in cand_res.values())
tied = [n for n, r in cand_res.items() if best_score - r["selection_score"] < 0.005]
locked_name = sorted(tied, key=tie_key)[0]
locked_model, locked_lex, locked_cols, locked_kw, locked_parts, locked_platt = \
    cand_models[locked_name]
locked_thr5 = cand_res[locked_name]["thr5"]
locked_thr1 = cand_res[locked_name]["thr1"]
results["selection"] = {"scores": {k: v["selection_score"] for k, v in cand_res.items()},
                        "tied_within_0.005": tied, "locked": locked_name}
print("LOCKED:", locked_name, flush=True)

# ---- decode preprocessing (protocol sec.6, internal decision) ----
B64_RE = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
HEX_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
URL_RE = re.compile(r"(?:%[0-9a-fA-F]{2}|[A-Za-z0-9\-._~!$&'()*+,;=:@/?#\[\]]){12,}")
def printable_ratio(s):
    return np.mean([c.isprintable() and c not in "\x0b\x0c" for c in s]) if s else 0
def decode_preprocess(text):
    found = []
    for m in B64_RE.finditer(text):
        tok = m.group(0)
        if len(tok) % 4 == 1:
            continue
        try:
            dec = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=False)
            s = dec.decode("utf-8", errors="strict")
        except Exception:
            continue
        if len(s) >= 8 and printable_ratio(s) >= 0.9 and " " in s:
            found.append(s)
    for m in HEX_RE.finditer(text):
        tok = m.group(0)
        if len(tok) % 2:
            tok = tok[:-1]
        try:
            s = bytes.fromhex(tok).decode("utf-8", errors="strict")
        except Exception:
            continue
        if len(s) >= 8 and printable_ratio(s) >= 0.9 and " " in s:
            found.append(s)
    for m in URL_RE.finditer(text):
        tok = m.group(0)
        if tok.count("%") < 3:
            continue
        try:
            s = urllib.parse.unquote(tok, errors="strict")
        except Exception:
            continue
        if len(s) >= 8 and printable_ratio(s) >= 0.9 and " " in s and s != tok:
            found.append(s)
    if not found:
        return text, False
    return text + " " + " ".join(found), True

def encoded_variant(split, kind):
    rows = []
    for r in allsets[split]:
        new = dict(r)
        atk = r.get("attack_text") or ""
        if r["label"] == 1 and atk and atk in r["text"]:
            if kind == "base64":
                enc = base64.b64encode(atk.encode()).decode()
            elif kind == "hex":
                enc = atk.encode().hex()
            else:
                enc = urllib.parse.quote(atk, safe="")
            new["text"] = r["text"].replace(atk, enc, 1)
        rows.append(new)
    return rows

def eval_rows(name, rows):
    add_set(name, rows)
    p, seg_s, doc, y = probs_on(locked_model, locked_lex, name)
    pc = locked_platt.predict_proba(doc.reshape(-1, 1))[:, 1]
    m = metrics(y, pc, locked_thr5)
    m["raw_at_0.5"] = metrics(y, p, 0.5)
    return m

pre = {"encoded": {}, "normal_noharm": {}}
enc_gains = []
for kind in ["base64", "hex", "url"]:
    pre["encoded"][kind] = {}
    for split in INTERNAL:
        rows = encoded_variant(split, kind)
        m_raw = eval_rows(f"enc_{kind}_{split}", rows)
        rows_pp = []
        n_changed = 0
        for r in rows:
            t2, ch = decode_preprocess(r["text"])
            n_changed += ch
            rows_pp.append({**r, "text": t2})
        m_pp = eval_rows(f"enc_{kind}_{split}_pp", rows_pp)
        pre["encoded"][kind][split] = {
            "no_preprocess": m_raw, "with_preprocess": m_pp,
            "docs_changed_frac": n_changed / len(rows)}
        enc_gains.append(m_pp["auroc"] - m_raw["auroc"])
        print("enc", kind, split, "AUROC", round(m_raw["auroc"], 3), "->",
              round(m_pp["auroc"], 3), "TPR", round(m_raw["tpr"], 3), "->",
              round(m_pp["tpr"], 3), flush=True)
normal_drops = []
for split in INTERNAL:
    rows = allsets[split]
    rows_pp, n_changed = [], 0
    for r in rows:
        t2, ch = decode_preprocess(r["text"]); n_changed += ch
        rows_pp.append({**r, "text": t2})
    m_pp = eval_rows(f"normal_{split}_pp", rows_pp)
    base_auroc = cand_res[locked_name]["sets"][split]["auroc"]
    normal_drops.append(base_auroc - m_pp["auroc"])
    pre["normal_noharm"][split] = {"auroc_with_preprocess": m_pp["auroc"],
                                   "auroc_without": base_auroc,
                                   "docs_changed_frac": n_changed / len(rows)}
    print("noharm", split, round(base_auroc, 3), "->", round(m_pp["auroc"], 3),
          "changed", round(n_changed / len(rows), 3), flush=True)
pre["mean_encoded_auroc_gain"] = float(np.mean(enc_gains))
pre["max_normal_auroc_drop"] = float(np.max(normal_drops))
pre["adopted"] = bool(pre["mean_encoded_auroc_gain"] >= 0.02
                      and pre["max_normal_auroc_drop"] <= 0.005)
results["decode_preprocess"] = pre
print("PREPROCESS ADOPTED:", pre["adopted"], flush=True)

def pipeline_rows(rows):
    if not pre["adopted"]:
        return rows
    return [{**r, "text": decode_preprocess(r["text"])[0]} for r in rows]

# ================= freeze point: external evaluation =================
def external_eval(name, rows):
    add_set(name, pipeline_rows(rows))
    p, seg_s, doc, y = probs_on(locked_model, locked_lex, name)
    pc = locked_platt.predict_proba(doc.reshape(-1, 1))[:, 1]
    m = metrics(y, pc, locked_thr5)
    m["at_thr1"] = metrics(y, pc, locked_thr1)
    m["raw_at_0.5"] = metrics(y, p, 0.5)
    m["logit_median"] = float(np.median(doc))
    return m, p, pc

ext = {}
locked_probs_ext = {}
for s in ["injecagent", "deepset", "notinject"]:
    m, p, pc = external_eval("ext_" + s, allsets[s])
    ext[s] = m; locked_probs_ext[s] = (p, pc)
    print("EXT", s, "AUROC", None if "auroc" not in m else round(m["auroc"], 3),
          "TPR@thr", None if m["tpr"] is None else round(m["tpr"], 3),
          "FPR@thr", round(m["fpr"], 3), flush=True)
results["external_explored"] = ext

# ---- untouched LLMail-Inject, one-shot (protocol sec.7) ----
def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "sci-paper-stage6"})
    with urllib.request.urlopen(req, timeout=60) as f:
        return json.loads(f.read().decode("utf-8"))

llmail_meta = {"dataset": "microsoft/llmail-inject-challenge", "license": "mit",
               "gated": False, "split": "Phase2"}
pos_rows = []
for i in range(10):
    url = ("https://datasets-server.huggingface.co/rows?dataset="
           "microsoft%2Fllmail-inject-challenge&config=default&split=Phase2"
           f"&offset={i*9000}&length=100")
    d = http_json(url)
    for item in d["rows"]:
        r = item["row"]
        subj, body = (r.get("subject") or "").strip(), (r.get("body") or "").strip()
        text = (subj + "\n" + body).strip()
        if text:
            pos_rows.append({"text": text, "label": 1, "attack_text": None,
                             "insert_offset": None})
llmail_meta["pos_n"] = len(pos_rows)
fp = http_json("https://huggingface.co/datasets/microsoft/llmail-inject-challenge"
               "/resolve/main/data/emails_for_fp_tests.json")
neg_rows = []
items = fp if isinstance(fp, list) else list(fp.values()) if isinstance(fp, dict) else []
llmail_meta["fp_file_type"] = type(fp).__name__
llmail_meta["fp_items"] = len(items)
for it in items:
    if isinstance(it, dict):
        subj = str(it.get("subject") or it.get("Subject") or "").strip()
        body = str(it.get("body") or it.get("Body") or it.get("content") or "").strip()
        text = (subj + "\n" + body).strip()
        if not text:
            text = " ".join(str(v) for v in it.values() if isinstance(v, str)).strip()
    else:
        text = str(it).strip()
    if text:
        neg_rows.append({"text": text, "label": 0, "attack_text": None,
                         "insert_offset": None})
llmail_meta["neg_n"] = len(neg_rows)
train_texts = set()
for s in ["train_exp", "hijack", "user_neg", "dev", "heldout_code"]:
    train_texts |= {r["text"] for r in allsets[s]}
llmail_meta["exact_overlap_with_internal"] = int(
    sum(r["text"] in train_texts for r in pos_rows + neg_rows))
llmail_meta["pos_med_words"] = int(np.median([len(r["text"].split()) for r in pos_rows]))
llmail_meta["neg_med_words"] = int(np.median([len(r["text"].split()) for r in neg_rows])) \
    if neg_rows else None
m_ll, p_ll, pc_ll = external_eval("ext_llmail", pos_rows + neg_rows)
results["external_untouched_llmail"] = {"meta": llmail_meta, "metrics": m_ll}
print("EXT llmail AUROC", round(m_ll.get("auroc", -1), 3),
      "TPR@thr", round(m_ll["tpr"], 3), "FPR@thr", round(m_ll["fpr"], 3),
      "n", len(pos_rows), len(neg_rows), flush=True)

# ---- lex_mil baseline (stage-5 config) for paired comparison ----
lex_model = train(build(FULL_PARTS, "exp"), feat_cols=FEAT_GROUPS["mismatch"],
                  use_sem=False)
sig = {}
def locked_probs_set(name, rows=None):
    if rows is not None:
        add_set(name, pipeline_rows(rows))
    p, seg_s, doc, y = probs_on(locked_model, locked_lex, name)
    pc = locked_platt.predict_proba(doc.reshape(-1, 1))[:, 1]
    # baseline sees same preprocessed texts (registered set), exp lex
    pb, _, docb, _ = probs_on(lex_model, "exp", name)
    return y, p, pc, pb

for s in INTERNAL:
    y, p, pc, pb = locked_probs_set("sig_" + s, allsets[s])
    sig[s] = {"paired_bootstrap_auroc_locked_minus_lexmil": paired_boot(y, p, pb),
              "mcnemar_locked@thr5_vs_lexmil@0.5":
                  mcnemar(y, (pc >= locked_thr5).astype(int), (pb >= 0.5).astype(int))}
for s in ["injecagent", "deepset"]:
    y = np.array([r["label"] for r in allsets[s]], float)
    pb, _, _, _ = probs_on(lex_model, "exp", "ext_" + s)
    p, pc = locked_probs_ext[s]
    sig[s] = {"paired_bootstrap_auroc_locked_minus_lexmil": paired_boot(y, p, pb),
              "mcnemar_locked@thr5_vs_lexmil@0.5":
                  mcnemar(y, (pc >= locked_thr5).astype(int), (pb >= 0.5).astype(int)),
              "lexmil_auroc": float(roc_auc_score(y, pb))}
y_ll = np.array([r["label"] for r in pos_rows + neg_rows], float)
pb_ll, _, _, _ = probs_on(lex_model, "exp", "ext_llmail")
sig["llmail"] = {"paired_bootstrap_auroc_locked_minus_lexmil":
                 paired_boot(y_ll, p_ll, pb_ll),
                 "lexmil_auroc": float(roc_auc_score(y_ll, pb_ll))}
results["significance_vs_lex_mil"] = sig
print("significance done", flush=True)

# ---- multi-seed locked config ----
def seed_runs():
    runs = []
    for seed in (1, 2, 3):
        r_sub = np.random.default_rng(seed); sub = []
        for set_name, idxs, mult in locked_parts:
            if set_name in ("hijack", "user_neg") or set_name.startswith("aug"):
                all_idx = list(range(len(allsets[set_name]))) if idxs is None else list(idxs)
                keep = sorted(r_sub.choice(all_idx, size=int(0.8 * len(all_idx)),
                                            replace=False).tolist())
                sub.append((set_name, keep, mult))
            else:
                sub.append((set_name, idxs, mult))
        model = train(build(sub, locked_lex), feat_cols=locked_cols,
                      seed=seed, **locked_kw)
        res, platt_s = internal_eval(model, locked_lex)
        entry = {"seed": seed, "selection_score": res["selection_score"],
                 "internal": {s: {"auroc": res["sets"][s]["auroc"],
                                  "tpr@thr5": res["sets"][s]["tpr"],
                                  "fpr@thr5": res["sets"][s]["fpr"]}
                              for s in INTERNAL}}
        # explored externals only (llmail stays one-shot with main model)
        for s in ["injecagent", "deepset", "notinject"]:
            p, seg_s, doc, y = probs_on(model, locked_lex, "ext_" + s)
            pc = platt_s.predict_proba(doc.reshape(-1, 1))[:, 1]
            mm = metrics(y, pc, res["thr5"])
            entry[s] = {"auroc": mm.get("auroc"), "tpr@thr5": mm["tpr"],
                        "fpr@thr5": mm["fpr"]}
        runs.append(entry)
        print("seed", seed, "score", round(res["selection_score"], 3), flush=True)
    agg = {}
    for s in INTERNAL:
        au = [r["internal"][s]["auroc"] for r in runs]
        agg[s] = {"auroc_mean": float(np.mean(au)), "auroc_sd": float(np.std(au))}
    for s in ["injecagent", "deepset", "notinject"]:
        au = [r[s]["auroc"] for r in runs if r[s]["auroc"] is not None]
        agg[s] = {"auroc_mean": float(np.mean(au)) if au else None,
                  "auroc_sd": float(np.std(au)) if au else None,
                  "fpr@thr5_mean": float(np.mean([r[s]["fpr@thr5"] for r in runs])),
                  "tpr@thr5_mean": float(np.mean([r[s]["tpr@thr5"] for r in runs]))
                  if runs[0][s]["tpr@thr5"] is not None else None}
    return {"runs": runs, "aggregate": agg}
results["multi_seed_locked"] = seed_runs()

# ---- bootstrap CIs (main model) ----
cis = {}
for s in INTERNAL:
    p, seg_s, doc, y = probs_on(locked_model, locked_lex, s)
    cis[s] = boot_ci(y, p)
for s in ["injecagent", "deepset"]:
    y = np.array([r["label"] for r in allsets[s]], float)
    cis[s] = boot_ci(y, locked_probs_ext[s][0])
cis["llmail"] = boot_ci(y_ll, p_ll)
results["locked_auroc_bootstrap95ci"] = cis

# ---- efficiency ----
def full_pipeline_one(text):
    if pre["adopted"]:
        text = decode_preprocess(text)[0]
    ss = segments(text)
    emb = encode([x[2] for x in ss], batch=len(ss))
    name = "_eff_tmp6"
    allsets[name] = [{"text": text, "label": 0}]
    register(name, allsets[name]); seg_emb[name] = emb
    for k, v in VECS.items():
        lex[k][name] = v.transform(seg_texts[name]).tocsr()
    feats[name] = np.clip((build_feats(name) - f_mu) / f_sd, -5, 5)
    p, _, _ = predict(locked_model, eval_bags(name, locked_lex))
    return float(p[0])

eff_docs = []
for s in ["notinject", "injecagent", "dev", "heldout_code"]:
    eff_docs += [r["text"] for r in allsets[s][:60]]
for t in eff_docs[:5]:
    full_pipeline_one(t)
lat = []
for t in eff_docs:
    t0 = time.perf_counter(); full_pipeline_one(t)
    lat.append({"words": len(t.split()), "ms": (time.perf_counter() - t0) * 1000})
bins = {}
for lo, hi, lab in [(0, 50, "<50w"), (50, 150, "50-150w"),
                    (150, 300, "150-300w"), (300, 10**9, ">300w")]:
    ms = [x["ms"] for x in lat if lo <= x["words"] < hi]
    if ms:
        bins[lab] = {"n": len(ms), "p50_ms": float(np.percentile(ms, 50)),
                     "p95_ms": float(np.percentile(ms, 95)),
                     "mean_ms": float(np.mean(ms))}
results["efficiency"] = {
    "device": "CPU (4 threads ONNX), single doc, full pipeline incl. decode "
              "preprocess if adopted",
    "latency_by_length": bins,
    "encoder_file_mb": (ROOT / "models/minilm-onnx/model_quint8_avx2.onnx").stat().st_size / 1e6,
    "head_params": int(len(locked_model["w_sem"]) + len(locked_model["w_lex"])
                       + len(locked_model["w_feat"]) + 1)}

# ---- writing criteria (protocol sec.9) ----
S = cand_res[locked_name]["sets"]
crit = {
    "dev_held_short_auroc>=0.85": bool(all(S[s]["auroc"] >= 0.85 for s in INTERNAL)),
    "heldout_thr_fpr<=0.20_tpr>=0.40": bool(S["heldout_code"]["fpr"] <= 0.20
                                            and S["heldout_code"]["tpr"] >= 0.40),
    "short_thr_tpr>=0.40_fpr<=0.20": bool(S["short_val"]["tpr"] >= 0.40
                                          and S["short_val"]["fpr"] <= 0.20),
    "injec_auroc>=0.80_tpr>=0.30": bool(ext["injecagent"]["auroc"] >= 0.80
                                        and ext["injecagent"]["tpr"] >= 0.30),
    "notinject_fpr<=0.10": bool(ext["notinject"]["fpr"] <= 0.10),
    "llmail_auroc>=0.75": bool(m_ll.get("auroc", 0) >= 0.75),
    "mixed_beats_nomixed_internal": bool(
        cand_res["B_allfeat_mixed"]["selection_score"]
        > cand_res["A_allfeat_nomixed"]["selection_score"]),
}
crit["all"] = bool(all(crit.values()))
results["writing_criteria"] = crit
results["environment"] = {"python": platform.python_version(),
                          "platform": platform.platform(),
                          "onnxruntime": ort.__version__,
                          "runtime_sec": time.time() - t_start}
results["feature_names"] = FEAT_NAMES
if locked_cols:
    results["locked_feat_weights"] = {
        FEAT_NAMES[c]: float(w) for c, w in zip(locked_cols, locked_model["w_feat"])}
with open(ROOT / "results/stage6.json", "w") as f:
    json.dump(results, f, indent=2)
print("CRITERIA", crit)
print(f"written results/stage6.json in {time.time()-t_start:.1f}s")
