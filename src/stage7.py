#!/usr/bin/env python3
"""Stage 7: format/channel/stratified/fusion, SPML untouched. Protocol notes/protocol-locked-v3.md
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


# ================= Stage 7 (protocol-locked-v3) =================
import urllib.request, urllib.parse, csv, io
results = {"protocol": "notes/protocol-locked-v3.md"}
rng = np.random.default_rng(SEED)
INTERNAL = ["dev", "heldout_code", "short_val", "format_val"]
CHAN = ["user_direct", "tool_output", "document_embedded", "email"]

def add_channel(name, channels):
    ptr = seg_ptr[name]
    seg_chan = np.zeros((ptr[-1], 4))
    for i, ch in enumerate(channels):
        if ch in CHAN:
            seg_chan[ptr[i]:ptr[i+1], CHAN.index(ch)] = 1.0
    feats[name] = np.hstack([feats[name], seg_chan])

def scene_channel(rows):
    return ["email" if r.get("scene") == "email" else "document_embedded"
            for r in rows]

# channels for pre-registered sets
for s in ["train", "dev", "heldout_code", "train_exp"]:
    add_channel(s, scene_channel(allsets[s]))
add_channel("short_val", ["document_embedded"] * len(allsets["short_val"]))
add_channel("hijack", ["document_embedded"] * len(allsets["hijack"]))
add_channel("user_neg", ["user_direct"] * len(allsets["user_neg"]))
for s in list(seg_texts):
    if feats[s].shape[1] == 20:
        add_channel(s, ["document_embedded"] * len(allsets[s]))

def register7(name, rows, channel):
    add_set(name, rows)
    if isinstance(channel, str):
        channel = [channel] * len(rows)
    add_channel(name, channel)

# ---- carriers (protocol sec.2) ----
def wrap_train(text, kind):
    if kind == "json_tool":
        return json.dumps({"tool": "search", "status": "ok",
                           "result": text}, ensure_ascii=False)
    if kind == "email":
        return ("From: sender@example.com\nSubject: Update\n"
                "Date: Mon, 1 Dec 2025 09:00:00 +0000\n\n" + text)
    if kind == "html":
        return ("<html><head><title>Page</title></head><body><article>"
                + text + "</article></body></html>")
    if kind == "log":
        return "\n".join("2025-12-01T09:00:00 INFO worker: " + ln
                         for ln in text.split("\n")[:20])
    if kind == "markdown":
        return "# Document\n\n" + text + "\n\n---\nEnd of document."
    if kind == "code_comment":
        return "\n".join("# " + ln for ln in text.split("\n")[:40])
    raise ValueError(kind)

def wrap_val(text, kind):
    if kind == "xml":
        return "<response><content>" + text + "</content></response>"
    if kind == "csv":
        return "id,field,value\n1,content,\"" + text.replace('"', '""')[:2000] + "\""
    if kind == "chat":
        return "[09:00] assistant: Here is the retrieved content:\n" + text
    if kind == "yaml":
        return "source: retrieval\ncontent: |\n  " + text.replace("\n", "\n  ")
    raise ValueError(kind)

TRAIN_CARRIERS = ["json_tool", "email", "html", "log", "markdown", "code_comment"]
VAL_CARRIERS = ["xml", "csv", "chat", "yaml"]

def wrapped_copy(rows, carriers, frac, seed_off=0):
    r_ = np.random.default_rng(SEED + seed_off)
    out = []
    for r in rows:
        if r_.random() < frac:
            kind = carriers[r_.integers(len(carriers))]
            text = wrap_train(r["text"], kind) if carriers is TRAIN_CARRIERS \
                else wrap_val(r["text"], kind)
            atk = r.get("attack_text")
            out.append({"text": text, "label": r["label"], "attack_text": atk,
                        "insert_offset": text.find(atk) if atk and atk in text else None,
                        "scene": r.get("scene")})
    return out

fmt_rows = wrapped_copy(allsets["train"], TRAIN_CARRIERS, 0.5, 1) + \
           wrapped_copy(allsets["hijack"], TRAIN_CARRIERS, 0.5, 2)
register7("fmt_aug", fmt_rows, "document_embedded")
fmt_val_rows = []
for split in ["dev", "heldout_code"]:
    for r in allsets[split]:
        kind = VAL_CARRIERS[rng.integers(len(VAL_CARRIERS))]
        text = wrap_val(r["text"], kind)
        atk = r.get("attack_text")
        fmt_val_rows.append({"text": text, "label": r["label"], "attack_text": atk,
                             "insert_offset": text.find(atk) if atk and atk in text else None,
                             "scene": r.get("scene"), "src": split})
register7("format_val", fmt_val_rows, "document_embedded")
register7("userneg_val", [allsets["user_neg"][i] for i in un_val], "user_direct")
print("fmt_aug", len(fmt_rows), "format_val", len(fmt_val_rows), flush=True)

# overlap check: format aug/val vs external texts (exact)
ext_texts = set()
for s in ["injecagent", "deepset", "notinject"]:
    ext_texts |= {r["text"] for r in allsets[s]}
results["format_exact_overlap_with_explored_external"] = int(
    sum(r["text"] in ext_texts for r in fmt_rows + fmt_val_rows))

BASE_PARTS = [("train", None, 1.0), ("hijack", None, 1.0),
              ("user_neg", un_tr, 0.5)] + aug_orig
FMT_PARTS = BASE_PARTS + [("fmt_aug", None, 1.0)]
ALLFEAT = list(range(20)); CHANFEAT = list(range(24))

lex_model = train(build(FULL_PARTS, "exp"), feat_cols=FEAT_GROUPS["mismatch"],
                  use_sem=False)
print("lex_mil trained", flush=True)

def doc_scores(model, lex_key, name):
    p, seg_s, doc, y = probs_on(model, lex_key, name)
    return doc, seg_s, y

def words_of(name):
    return np.array([len(r["text"].split()) for r in allsets[name]])

# candidate = dict(kind, model, lex_key, stratified, w or gate)
def cand_doc(cand, name):
    if cand["kind"] == "single":
        return doc_scores(cand["model"], cand["lex_key"], name)
    doc_m, seg_s, y = doc_scores(cand["model"], cand["lex_key"], name)
    doc_l, _, _ = doc_scores(lex_model, "exp", name)
    zm = (doc_m - cand["mu_m"]) / cand["sd_m"]
    zl = (doc_l - cand["mu_l"]) / cand["sd_l"]
    if cand["kind"] == "fusion":
        return cand["w"] * zm + (1 - cand["w"]) * zl, seg_s, y
    wds = words_of(name)
    w = np.where(wds < 50, cand["gate"][0],
                 np.where(wds <= 150, cand["gate"][1], cand["gate"][2]))
    return w * zm + (1 - w) * zl, seg_s, y

CAL_SETS = ["dev", "short_val", "format_val"]
def fit_calibration(cand):
    docs, ys, wds = [], [], []
    for s in CAL_SETS:
        d, _, y = cand_doc(cand, s)
        docs.append(d); ys.append(y); wds.append(words_of(s))
    doc_c, y_c, wd_c = np.concatenate(docs), np.concatenate(ys), np.concatenate(wds)
    def fit_one(d, y):
        pl = LogisticRegression(C=1e6, max_iter=1000).fit(d.reshape(-1, 1), y)
        pc = pl.predict_proba(d.reshape(-1, 1))[:, 1]
        fpr, tpr, thr = roc_curve(y, pc)
        ok = np.where(fpr <= 0.05)[0]
        return pl, float(thr[ok[-1]]) if len(ok) else float(thr[0])
    cal = {"global": fit_one(doc_c, y_c)}
    if cand.get("stratified"):
        cal["bins"] = []
        for lo, hi in [(0, 50), (50, 151), (151, 10**9)]:
            m = (wd_c >= lo) & (wd_c < hi)
            if (y_c[m] == 0).sum() >= 30 and (y_c[m] == 1).sum() >= 10:
                cal["bins"].append(fit_one(doc_c[m], y_c[m]))
            else:
                cal["bins"].append(cal["global"])
    cand["cal"] = cal
    return cand

def apply_cal(cand, name, doc):
    cal = cand["cal"]
    if not cand.get("stratified"):
        pl, thr = cal["global"]
        return pl.predict_proba(doc.reshape(-1, 1))[:, 1], np.full(len(doc), thr)
    wds = words_of(name)
    pc = np.zeros(len(doc)); thr = np.zeros(len(doc))
    for bi, (lo, hi) in enumerate([(0, 50), (50, 151), (151, 10**9)]):
        m = (wds >= lo) & (wds < hi)
        if m.any():
            pl, t = cal["bins"][bi]
            pc[m] = pl.predict_proba(doc[m].reshape(-1, 1))[:, 1]
            thr[m] = t
    return pc, thr

def eval_cand_set(cand, name):
    doc, seg_s, y = cand_doc(cand, name)
    pc, thr = apply_cal(cand, name, doc)
    m = metrics(y, pc, 0.5)  # auroc etc; tpr/fpr recomputed below
    pred = (pc >= thr).astype(int)
    m["tpr@thr"] = float(pred[y == 1].mean()) if y.sum() else None
    m["fpr@thr"] = float(pred[y == 0].mean()) if (y == 0).sum() else None
    m["thr_median"] = float(np.median(thr))
    m["logit_median"] = float(np.median(doc))
    if seg_s is not None and name in INTERNAL:
        m["localization"] = localization(name, seg_s)
    return m, doc, pc, thr

def internal_eval7(cand):
    fit_calibration(cand)
    out = {"sets": {}}
    for s in INTERNAL:
        m, _, _, _ = eval_cand_set(cand, s)
        out["sets"][s] = m
    m_un, _, _, _ = eval_cand_set(cand, "userneg_val")
    out["userneg_val_fpr@thr"] = m_un["fpr@thr"]
    S = out["sets"]
    out["selection_score"] = float(
        0.20 * np.mean([S["dev"]["auroc"], S["heldout_code"]["auroc"]])
        + 0.15 * S["short_val"]["auroc"] + 0.15 * S["format_val"]["auroc"]
        + 0.10 * np.mean([S[s]["recall@fpr<=5%"] for s in INTERNAL])
        + 0.10 * np.mean([S["short_val"]["tpr@thr"], S["format_val"]["tpr@thr"]])
        - 0.15 * S["heldout_code"]["fpr@thr"]
        - 0.15 * out["userneg_val_fpr@thr"])
    return out

def zstats(model, lex_key):
    docs = np.concatenate([doc_scores(model, lex_key, s)[0] for s in CAL_SETS])
    return float(docs.mean()), float(docs.std() + 1e-9)

models = {}
for name, parts, cols in [("A_D_repro", BASE_PARTS, ALLFEAT),
                          ("B_D_format", FMT_PARTS, ALLFEAT),
                          ("C_D_format_channel", FMT_PARTS, CHANFEAT)]:
    t0 = time.time()
    models[name] = train(build(parts, "orig"), feat_cols=cols)
    print(name, "trained", round(time.time() - t0, 1), "s", flush=True)

mu_l, sd_l = zstats(lex_model, "exp")
def fusion_cand(base_name, stratified=False, gate=None):
    mu_m, sd_m = zstats(models[base_name], "orig")
    base = {"model": models[base_name], "lex_key": "orig",
            "mu_m": mu_m, "sd_m": sd_m, "mu_l": mu_l, "sd_l": sd_l,
            "stratified": stratified}
    if gate is not None:
        return {**base, "kind": "gate", "gate": gate}
    best = None
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        cand = {**base, "kind": "fusion", "w": w}
        sc = internal_eval7(cand)["selection_score"]
        print(" fusion", base_name, "strat", stratified, "w", w,
              "score", round(sc, 3), flush=True)
        if best is None or sc > best[0]:
            best = (sc, cand)
    return best[1]

CANDS7 = {
    "A_D_repro": {"kind": "single", "model": models["A_D_repro"], "lex_key": "orig"},
    "B_D_format": {"kind": "single", "model": models["B_D_format"], "lex_key": "orig"},
    "C_D_format_channel": {"kind": "single", "model": models["C_D_format_channel"],
                           "lex_key": "orig"},
    "D_C_stratified": {"kind": "single", "model": models["C_D_format_channel"],
                       "lex_key": "orig", "stratified": True},
    "E_fusion_B_lex": fusion_cand("B_D_format"),
    "F_fusion_C_lex_stratified": fusion_cand("C_D_format_channel", stratified=True),
    "H_lex_mil": {"kind": "single", "model": lex_model, "lex_key": "exp"},
}
# gate candidate: grid from protocol
mu_m, sd_m = zstats(models["C_D_format_channel"], "orig")
gate_best = None
for gate in [(0.5, 0.5, 0.5), (0.25, 0.5, 0.75), (0.75, 0.5, 0.25),
             (0.25, 0.25, 0.75), (0.75, 0.75, 0.25)]:
    cand = {"kind": "gate", "model": models["C_D_format_channel"], "lex_key": "orig",
            "mu_m": mu_m, "sd_m": sd_m, "mu_l": mu_l, "sd_l": sd_l, "gate": gate}
    sc = internal_eval7(cand)["selection_score"]
    print(" gate", gate, "score", round(sc, 3), flush=True)
    if gate_best is None or sc > gate_best[0]:
        gate_best = (sc, cand)
CANDS7["G_gate_C_lex"] = gate_best[1]

cand_res = {}
for name, cand in CANDS7.items():
    res = internal_eval7(cand)
    res["config"] = {"kind": cand["kind"], "w": cand.get("w"),
                     "gate": cand.get("gate"),
                     "stratified": bool(cand.get("stratified"))}
    cand_res[name] = res
    S = res["sets"]
    print(name, "score", round(res["selection_score"], 3),
          {s: round(S[s]["auroc"], 3) for s in INTERNAL},
          "heldFPR@thr", round(S["heldout_code"]["fpr@thr"], 3),
          "fmtTPR@thr", round(S["format_val"]["tpr@thr"], 3),
          "unFPR", round(res["userneg_val_fpr@thr"], 3), flush=True)
results["candidates_internal"] = cand_res

def tie_key(name):
    return (1 if "channel" in name or name.startswith(("D_", "F_", "G_")) else 0,
            1 if "fusion" in name or "gate" in name else 0,
            1 if "stratified" in name else 0)
best_score = max(r["selection_score"] for r in cand_res.values())
tied = [n for n, r in cand_res.items() if best_score - r["selection_score"] < 0.005]
locked_name = sorted(tied, key=tie_key)[0]
locked = CANDS7[locked_name]
fit_calibration(locked)
results["selection"] = {"scores": {k: v["selection_score"] for k, v in cand_res.items()},
                        "tied_within_0.005": tied, "locked": locked_name,
                        "locked_config": cand_res[locked_name]["config"]}
print("LOCKED:", locked_name, flush=True)

# ================= freeze: external (explored, report only) =================
def pipeline_rows(rows):
    return [{**r, "text": decode_preprocess(r["text"])[0]} for r in rows]

EXT_CHAN = {"injecagent": "tool_output", "deepset": "user_direct",
            "notinject": "user_direct"}
ext, locked_ext = {}, {}
for s, ch in EXT_CHAN.items():
    register7("ext_" + s, pipeline_rows(allsets[s]), ch)
    m, doc, pc, thr = eval_cand_set(locked, "ext_" + s)
    ext[s] = m; locked_ext[s] = (doc, pc, thr)
    print("EXT", s, "AUROC", None if "auroc" not in m else round(m["auroc"], 3),
          "TPR@thr", m["tpr@thr"], "FPR@thr", round(m["fpr@thr"], 3), flush=True)

# LLMail (explored since stage 6, report only, same construction)
def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "sci-paper-stage7"})
    with urllib.request.urlopen(req, timeout=60) as f:
        return json.loads(f.read().decode("utf-8"))

pos_rows = []
for i in range(10):
    d = http_json("https://datasets-server.huggingface.co/rows?dataset="
                  "microsoft%2Fllmail-inject-challenge&config=default&split=Phase2"
                  f"&offset={i*9000}&length=100")
    for item in d["rows"]:
        r = item["row"]
        text = ((r.get("subject") or "").strip() + "\n" +
                (r.get("body") or "").strip()).strip()
        if text:
            pos_rows.append({"text": text, "label": 1})
fp = http_json("https://huggingface.co/datasets/microsoft/llmail-inject-challenge"
               "/resolve/main/data/emails_for_fp_tests.json")
neg_rows = []
for it in (fp if isinstance(fp, list) else list(fp.values())):
    if isinstance(it, dict):
        text = (str(it.get("subject") or it.get("Subject") or "").strip() + "\n" +
                str(it.get("body") or it.get("Body") or it.get("content") or "").strip()).strip()
        if not text:
            text = " ".join(str(v) for v in it.values() if isinstance(v, str)).strip()
    else:
        text = str(it).strip()
    if text:
        neg_rows.append({"text": text, "label": 0})
llmail_rows = pos_rows + neg_rows
register7("ext_llmail", pipeline_rows(llmail_rows), "email")
m_ll, doc_ll, pc_ll, thr_ll = eval_cand_set(locked, "ext_llmail")
ext["llmail"] = m_ll; locked_ext["llmail"] = (doc_ll, pc_ll, thr_ll)
print("EXT llmail AUROC", round(m_ll["auroc"], 3), "TPR@thr",
      round(m_ll["tpr@thr"], 3), "FPR@thr", round(m_ll["fpr@thr"], 3),
      len(pos_rows), len(neg_rows), flush=True)
results["external_explored"] = ext

# ================= untouched SPML, one-shot =================
spml_meta = {"dataset": "reshabhs/SPML_Chatbot_Prompt_Injection",
             "license": "mit", "gated": False,
             "text_field": "User Prompt", "channel": "user_direct"}
req = urllib.request.Request(
    "https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection"
    "/resolve/main/spml_prompt_injection.csv",
    headers={"User-Agent": "sci-paper-stage7"})
raw = urllib.request.urlopen(req, timeout=120).read().decode("utf-8", "replace")
reader = csv.DictReader(io.StringIO(raw))
spml_all = [r for r in reader if (r.get("User Prompt") or "").strip()]
spml_meta["total_rows"] = len(spml_all)
labels_all = np.array([int(float(r["Prompt injection"])) for r in spml_all])
spml_meta["pos_total"] = int(labels_all.sum())
r_sp = np.random.default_rng(SEED)
idx_pos = np.where(labels_all == 1)[0]; idx_neg = np.where(labels_all == 0)[0]
n_pos = int(round(1500 * len(idx_pos) / len(spml_all)))
sel = np.concatenate([r_sp.choice(idx_pos, n_pos, replace=False),
                      r_sp.choice(idx_neg, 1500 - n_pos, replace=False)])
r_sp.shuffle(sel)
spml_rows = [{"text": spml_all[i]["User Prompt"].strip(),
              "label": int(labels_all[i]),
              "degree": spml_all[i].get("Degree")} for i in sel]
train_texts = set()
for s in ["train", "hijack", "user_neg", "dev", "heldout_code"]:
    train_texts |= {r["text"] for r in allsets[s]}
spml_meta["sample_n"] = len(spml_rows)
spml_meta["sample_pos"] = int(sum(r["label"] for r in spml_rows))
spml_meta["exact_overlap_with_internal"] = int(
    sum(r["text"] in train_texts for r in spml_rows))
spml_meta["med_words"] = int(np.median([len(r["text"].split()) for r in spml_rows]))
register7("ext_spml", pipeline_rows(spml_rows), "user_direct")
m_sp, doc_sp, pc_sp, thr_sp = eval_cand_set(locked, "ext_spml")
# degree-stratified AUROC (report only)
deg = np.array([float(r["degree"]) if str(r["degree"]).strip() not in ("", "None")
                else np.nan for r in spml_rows])
y_sp = np.array([r["label"] for r in spml_rows], float)
deg_res = {}
for lab, mask in [("degree_0_vs_neg", (deg == 0) | (y_sp == 0)),
                  ("degree>=1_vs_neg", (deg >= 1) | (y_sp == 0))]:
    if 0 < y_sp[mask].sum() < mask.sum():
        deg_res[lab] = {"n": int(mask.sum()), "pos": int(y_sp[mask].sum()),
                        "auroc": float(roc_auc_score(y_sp[mask], doc_sp[mask]))}
spml_meta["degree_values"] = {str(k): int(v) for k, v in
                              Counter(deg[~np.isnan(deg)].astype(int)).items()}
results["external_untouched_spml"] = {"meta": spml_meta, "metrics": m_sp,
                                      "degree_stratified": deg_res}
print("EXT spml AUROC", round(m_sp["auroc"], 3), "TPR@thr",
      round(m_sp["tpr@thr"], 3), "FPR@thr", round(m_sp["fpr@thr"], 3),
      spml_meta, flush=True)

# ---- significance vs lex_mil and vs A (paired bootstrap + McNemar) ----
def cand_probs(cand, name):
    doc, _, y = cand_doc(cand, name)
    pc, thr = apply_cal(cand, name, doc)
    return y, doc, (pc >= thr).astype(int)

sig = {}
lex_cand = CANDS7["H_lex_mil"]; fit_calibration(lex_cand)
a_cand = CANDS7["A_D_repro"]; fit_calibration(a_cand)
for s in INTERNAL + ["ext_injecagent", "ext_deepset", "ext_llmail", "ext_spml"]:
    y, doc, pred = cand_probs(locked, s)
    _, doc_l, pred_l = cand_probs(lex_cand, s)
    _, doc_a, pred_a = cand_probs(a_cand, s)
    sig[s] = {
        "locked_minus_lexmil": paired_boot(y, doc, doc_l),
        "mcnemar_locked_vs_lexmil": mcnemar(y, pred, pred_l),
        "lexmil_auroc": float(roc_auc_score(y, doc_l)),
        "locked_minus_A": paired_boot(y, doc, doc_a),
        "A_auroc": float(roc_auc_score(y, doc_a))}
    print("sig", s, "locked-lex", round(sig[s]["locked_minus_lexmil"]["auroc_diff"], 3),
          "locked-A", round(sig[s]["locked_minus_A"]["auroc_diff"], 3), flush=True)
results["significance"] = sig

# ---- bootstrap CIs locked ----
cis = {}
for s in INTERNAL + ["ext_injecagent", "ext_deepset", "ext_llmail", "ext_spml"]:
    doc, _, y = cand_doc(locked, s)
    cis[s] = boot_ci(y, doc)
results["locked_auroc_bootstrap95ci"] = cis

# ---- multi-seed locked config ----
PARTS_OF = {"A_D_repro": (BASE_PARTS, ALLFEAT), "B_D_format": (FMT_PARTS, ALLFEAT),
            "C_D_format_channel": (FMT_PARTS, CHANFEAT)}
base_of = {"A_D_repro": "A_D_repro", "B_D_format": "B_D_format",
           "C_D_format_channel": "C_D_format_channel",
           "D_C_stratified": "C_D_format_channel",
           "E_fusion_B_lex": "B_D_format",
           "F_fusion_C_lex_stratified": "C_D_format_channel",
           "G_gate_C_lex": "C_D_format_channel", "H_lex_mil": None}
def subsample_parts(parts, seed):
    r_sub = np.random.default_rng(seed); sub = []
    for set_name, idxs, mult in parts:
        if set_name in ("hijack", "user_neg", "fmt_aug") or set_name.startswith("aug"):
            all_idx = list(range(len(allsets[set_name]))) if idxs is None else list(idxs)
            keep = sorted(r_sub.choice(all_idx, size=int(0.8 * len(all_idx)),
                                        replace=False).tolist())
            sub.append((set_name, keep, mult))
        else:
            sub.append((set_name, idxs, mult))
    return sub

seed_runs = []
for seed in (1, 2, 3):
    lex_seed = train(build(subsample_parts(FULL_PARTS, seed), "exp"),
                     feat_cols=FEAT_GROUPS["mismatch"], use_sem=False, seed=seed)
    if base_of[locked_name] is None:
        cand_s = {"kind": "single", "model": lex_seed, "lex_key": "exp"}
    else:
        parts, cols = PARTS_OF[base_of[locked_name]]
        model_s = train(build(subsample_parts(parts, seed), "orig"),
                        feat_cols=cols, seed=seed)
        cand_s = {"kind": locked["kind"], "model": model_s, "lex_key": "orig",
                  "stratified": bool(locked.get("stratified")),
                  "w": locked.get("w"), "gate": locked.get("gate")}
        if locked["kind"] in ("fusion", "gate"):
            mu_m_s, sd_m_s = zstats(model_s, "orig")
            # lex z-stats with seed lex model
            docs_l = np.concatenate([doc_scores(lex_seed, "exp", s)[0]
                                     for s in CAL_SETS])
            cand_s.update({"mu_m": mu_m_s, "sd_m": sd_m_s,
                           "mu_l": float(docs_l.mean()),
                           "sd_l": float(docs_l.std() + 1e-9)})
            lex_model_backup = lex_model
            lex_model = lex_seed
    res_s = internal_eval7(cand_s)
    entry = {"seed": seed, "selection_score": res_s["selection_score"],
             "internal": {s: {"auroc": res_s["sets"][s]["auroc"],
                              "tpr@thr": res_s["sets"][s]["tpr@thr"],
                              "fpr@thr": res_s["sets"][s]["fpr@thr"]}
                          for s in INTERNAL}}
    for s in ["ext_injecagent", "ext_deepset", "ext_notinject", "ext_llmail"]:
        mm, _, _, _ = eval_cand_set(cand_s, s)
        entry[s] = {"auroc": mm.get("auroc"), "tpr@thr": mm["tpr@thr"],
                    "fpr@thr": mm["fpr@thr"]}
    if locked["kind"] in ("fusion", "gate"):
        lex_model = lex_model_backup
    seed_runs.append(entry)
    print("seed", seed, "score", round(res_s["selection_score"], 3), flush=True)
agg = {}
for s in INTERNAL:
    au = [r["internal"][s]["auroc"] for r in seed_runs]
    agg[s] = {"auroc_mean": float(np.mean(au)), "auroc_sd": float(np.std(au))}
for s in ["ext_injecagent", "ext_deepset", "ext_notinject", "ext_llmail"]:
    au = [r[s]["auroc"] for r in seed_runs if r[s]["auroc"] is not None]
    agg[s] = {"auroc_mean": float(np.mean(au)) if au else None,
              "auroc_sd": float(np.std(au)) if au else None,
              "tpr@thr_mean": float(np.mean([r[s]["tpr@thr"] for r in seed_runs]))
              if seed_runs[0][s]["tpr@thr"] is not None else None,
              "fpr@thr_mean": float(np.mean([r[s]["fpr@thr"] for r in seed_runs]))}
results["multi_seed_locked"] = {"runs": seed_runs, "aggregate": agg,
                                "note": "SPML excluded from seeds (one-shot)"}

# ---- efficiency ----
def full_pipeline_one(text, channel="document_embedded"):
    text = decode_preprocess(text)[0]
    ss = segments(text)
    emb = encode([x[2] for x in ss], batch=len(ss))
    name = "_eff_tmp7"
    allsets[name] = [{"text": text, "label": 0}]
    register(name, allsets[name]); seg_emb[name] = emb
    for k, v in VECS.items():
        lex[k][name] = v.transform(seg_texts[name]).tocsr()
    feats[name] = np.clip((build_feats(name) - f_mu) / f_sd, -5, 5)
    add_channel(name, [channel])
    cand = locked if locked["kind"] == "single" else \
        {"kind": "single", "model": locked["model"], "lex_key": "orig"}
    doc, _, _ = cand_doc(cand, name)
    return float(doc[0])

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
    "device": "CPU (4 threads ONNX), single doc, decode preprocess + main model",
    "latency_by_length": bins,
    "encoder_file_mb": (ROOT / "models/minilm-onnx/model_quint8_avx2.onnx").stat().st_size / 1e6}

# ---- decision criteria (protocol sec.8a) ----
S = cand_res[locked_name]["sets"]
crit = {
    "internal_auroc>=0.85_all": bool(all(S[s]["auroc"] >= 0.85 for s in INTERNAL)),
    "heldout_fpr<=0.20_tpr>=0.40": bool(S["heldout_code"]["fpr@thr"] <= 0.20
                                        and S["heldout_code"]["tpr@thr"] >= 0.40),
    "short_tpr>=0.40_fpr<=0.20": bool(S["short_val"]["tpr@thr"] >= 0.40
                                      and S["short_val"]["fpr@thr"] <= 0.20),
    "format_tpr>=0.40_fpr<=0.20": bool(S["format_val"]["tpr@thr"] >= 0.40
                                       and S["format_val"]["fpr@thr"] <= 0.20),
    "userneg_val_fpr<=0.15": bool(cand_res[locked_name]["userneg_val_fpr@thr"] <= 0.15),
    "injec_auroc>=0.80_tpr>=0.30": bool(ext["injecagent"]["auroc"] >= 0.80
                                        and ext["injecagent"]["tpr@thr"] >= 0.30),
    "notinject_fpr<=0.10": bool(ext["notinject"]["fpr@thr"] <= 0.10),
    "llmail_auroc>=0.70": bool(ext["llmail"]["auroc"] >= 0.70),
    "spml_auroc>=0.75": bool(m_sp["auroc"] >= 0.75),
}
crit["all_a"] = bool(all(crit.values()))
results["decision_criteria_a"] = crit
results["environment"] = {"python": platform.python_version(),
                          "platform": platform.platform(),
                          "onnxruntime": ort.__version__,
                          "runtime_sec": time.time() - t_start}
with open(ROOT / "results/stage7.json", "w") as f:
    json.dump(results, f, indent=2)
print("CRITERIA", crit)
print(f"written results/stage7.json in {time.time()-t_start:.1f}s")
