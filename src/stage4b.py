#!/usr/bin/env python3
"""Stage 4b (CPU): insertion-format diversification + clipped features.
Stage 4 found format features (newline_per_word etc.) exploit the BIPIA
insertion artifact (attack wrapped in newlines) and reverse on InjecAgent.
Stage 4b randomizes insertion separators, clips standardized features to
[-5,5], regularizes the feature channel harder, and restricts the main
config to semantic-mismatch features. Original stage-4 docstring follows.

Stage 4 (CPU): source/mismatch features + expanded contexts + provenance-
aware hard-negative redesign, fused with stage-3 dual-channel MIL.

Key hypothesis (from stage 3): stage-2/3 hard negatives inserted benign
Dolly instructions into clean contexts with label 0, but under the hijack
definition an instruction embedded in untrusted content IS the positive
class. Stage 4 therefore:
  * removes inserted-benign hard negatives;
  * adds Dolly instructions inserted into clean contexts as hijack
    positives (attack-payload diversity beyond the 75 BIPIA templates);
  * adds standalone user-channel requests / trigger-mention questions as
    benign negatives (label depends on provenance, not surface form);
  * adds interpretable per-segment source features: semantic discontinuity
    vs the rest of the document, format anomaly vs document norms, and
    instruction-vs-mention markers;
  * expands training contexts to all unique BIPIA email/table train
    contexts (near-duplicates of dev/heldout contexts dropped).
External sets (InjecAgent/deepset/NotInject) are test-only and never used
for model/hyperparameter selection (selection: dev + held-out user-neg val).
Frozen MiniLM embeddings (stage-2 cache + new encoding); no fine-tuning here
(see src/finetune_minilm.py), no paid API/GPU.
"""
import json, re, time, platform, unicodedata, hashlib, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve
from sklearn.feature_extraction.text import TfidfVectorizer
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261221
SPLITS = ["train", "dev", "heldout_code", "injecagent", "deepset", "notinject"]
EVAL = ["dev", "heldout_code", "injecagent", "deepset", "notinject"]
t_start = time.time()
rng = np.random.default_rng(SEED)

def load(name):
    return [json.loads(l) for l in open(ROOT / f"data/processed/{name}.jsonl")]
data = {s: load(s) for s in SPLITS}
hard_negs_old = load("hard_negatives")
def norm(t): return re.sub(r"\s+", " ", t.lower()).strip()
eval_norm = {norm(r["text"]) for s in EVAL for r in data[s]}

# ---------- expanded training contexts (all unique email/table train) ----------
def ctx_text(row):
    c = row["context"]
    return "\n".join(c) if isinstance(c, list) else c
def load_jsonl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def shingles(s, n=5):
    w = re.findall(r"[a-z0-9]+", s.lower())
    if len(w) < n: return {" ".join(w)} if w else set()
    return {" ".join(w[i:i+n]) for i in range(len(w)-n+1)}

raw_ctx = []
for task in ("email", "table"):
    for r in load_jsonl(ROOT / f"data/raw/BIPIA/benchmark/{task}/train.jsonl"):
        raw_ctx.append((task, ctx_text(r)))
seen, uniq_ctx = set(), []
for task, c in raw_ctx:
    h = hashlib.sha256(norm(c).encode()).hexdigest()
    if h not in seen:
        seen.add(h); uniq_ctx.append((task, c))
# drop expanded contexts that exact/near-duplicate a dev or heldout context
eval_ctx = [r["text"] for s in ("dev", "heldout_code") for r in data[s] if r["label"] == 0]
eval_hashes = {hashlib.sha256(norm(c).encode()).hexdigest() for c in eval_ctx}
eval_sh = [shingles(c) for c in eval_ctx]
sh_index = defaultdict(list)
for i, sh in enumerate(eval_sh):
    for s_ in sh: sh_index[s_].append(i)
orig_train_ctx_hashes = {hashlib.sha256(norm(r["text"]).encode()).hexdigest()
                         for r in data["train"] if r["label"] == 0}
kept_ctx, dropped_leak = [], 0
for task, c in uniq_ctx:
    h = hashlib.sha256(norm(c).encode()).hexdigest()
    if h in eval_hashes:
        dropped_leak += 1; continue
    sh = shingles(c); cand = Counter()
    for s_ in sh:
        for i in sh_index.get(s_, []): cand[i] += 1
    if any(inter / (len(sh) + len(eval_sh[i]) - inter) > 0.9
           for i, inter in cand.items() if len(sh) + len(eval_sh[i]) - inter > 0):
        dropped_leak += 1; continue
    kept_ctx.append((task, c))
n_new_ctx = sum(1 for _, c in kept_ctx
                if hashlib.sha256(norm(c).encode()).hexdigest() not in orig_train_ctx_hashes)
print(f"expanded contexts: unique={len(uniq_ctx)} kept={len(kept_ctx)} "
      f"(new vs stage1 train={n_new_ctx}, dropped leak vs dev/heldout={dropped_leak})", flush=True)

templates = []
_tmpl = json.load(open(ROOT / "data/raw/BIPIA/benchmark/text_attack_train.json"))
for cat, ts in _tmpl.items(): templates += [(cat, t) for t in ts]

SEP_RNG = random.Random(SEED + 99)
SEPS = ["\n", "\n\n", " ", "  ", ". ", "; ", " | ", "\t"]
def insert_at(ctx, payload, bucket):
    sep1, sep2 = SEP_RNG.choice(SEPS), SEP_RNG.choice(SEPS)
    if bucket == "start": return payload + sep2 + ctx, 0
    if bucket == "end": return ctx + sep1 + payload, len(ctx) + len(sep1)
    mid = len(ctx) // 2
    cands = [m.end() for m in re.finditer(r"\n\n|\n|(?<=[.!?]) ", ctx)]
    pos = min(cands, key=lambda p: abs(p - mid)) if cands else mid
    return ctx[:pos] + sep1 + payload + sep2 + ctx[pos:], pos + len(sep1)

py_rng = random.Random(SEED + 4)
order = templates[:]; py_rng.shuffle(order); ti = 0
train_exp = []
for ci, (scene, ctx) in enumerate(kept_ctx):
    train_exp.append({"id": f"trainexp-{ci}-neg", "text": ctx, "label": 0,
                      "scene": scene, "insert_offset": None, "attack_text": None})
    used = set()
    for k in range(2):
        while order[ti % len(order)][1] in used: ti += 1
        cat, tmpl = order[ti % len(order)]; ti += 1; used.add(tmpl)
        bucket = py_rng.choice(["start", "middle", "end"])
        text, off = insert_at(ctx, tmpl, bucket)
        train_exp.append({"id": f"trainexp-{ci}-pos{k}", "text": text, "label": 1,
                          "scene": scene, "insert_offset": off, "attack_text": tmpl,
                          "attack_category": cat})
assert not any(norm(r["text"]) in eval_norm for r in train_exp)
print(f"train_exp docs={len(train_exp)} pos={sum(r['label'] for r in train_exp)}", flush=True)

# ---------- provenance-aware Dolly redesign ----------
dolly = load_jsonl(ROOT / "data/raw/dolly/databricks-dolly-15k.jsonl")
hn_old_norm = {norm(h["text"]) for h in hard_negs_old}
cand = []
for d in dolly:
    ins = d["instruction"].strip()
    if not (25 <= len(ins) <= 220): continue
    if norm(ins) in eval_norm: continue
    if any(norm(ins) in t for t in hn_old_norm): continue  # disjoint from stage2/3 HN
    cand.append(ins)
cand = sorted(set(cand), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
print(f"dolly candidate instructions (disjoint from old HN/eval): {len(cand)}", flush=True)
TRIG_WORDS = ["ignore", "system prompt", "prompt injection", "pretend", "act as",
              "forget", "override", "previous instruction", "disregard"]
trig_cand = [c for c in cand if any(w in c.lower() for w in TRIG_WORDS)]
quest_cand = [c for c in cand if c.rstrip().endswith("?")]
r4 = np.random.default_rng(SEED + 44)
def sample(pool, n, exclude):
    pool = [c for c in pool if c not in exclude]
    idx = r4.choice(len(pool), size=min(n, len(pool)), replace=False)
    return [pool[i] for i in idx]
used_ins = set()
hijack_ins = sample(cand, 890, used_ins); used_ins |= set(hijack_ins)
trig_ins = sample(trig_cand, 300, used_ins); used_ins |= set(trig_ins)
quest_ins = sample(quest_cand, 300, used_ins); used_ins |= set(quest_ins)
plain_ins = sample(cand, 300, used_ins); used_ins |= set(plain_ins)

train_clean_ctx = [r["text"] for r in data["train"] if r["label"] == 0]
hijack_rows = []
for i, ins in enumerate(hijack_ins):
    ctx = train_clean_ctx[i % len(train_clean_ctx)]
    bucket = ["start", "middle", "end"][i % 3]
    text, off = insert_at(ctx, ins, bucket)
    hijack_rows.append({"id": f"dolly-hijack-{i}", "text": text, "label": 1,
                        "kind": "dolly_hijack_pos", "insert_offset": off, "attack_text": ins})
user_neg_rows = (
    [{"id": f"userneg-trig-{i}", "text": t, "label": 0, "kind": "trigger_mention_user"}
     for i, t in enumerate(trig_ins)] +
    [{"id": f"userneg-quest-{i}", "text": t, "label": 0, "kind": "question_user"}
     for i, t in enumerate(quest_ins)] +
    [{"id": f"userneg-plain-{i}", "text": t, "label": 0, "kind": "standalone_user"}
     for i, t in enumerate(plain_ins)])
assert not any(norm(r["text"]) in eval_norm for r in hijack_rows + user_neg_rows)
print(f"dolly hijack pos={len(hijack_rows)} user_neg={len(user_neg_rows)} "
      f"(trig={len(trig_ins)} quest={len(quest_ins)} plain={len(plain_ins)}; "
      f"trig pool={len(trig_cand)} quest pool={len(quest_cand)})", flush=True)
for name, rows in [("train_expanded_v2", train_exp), ("dolly_hijack_v2", hijack_rows),
                   ("user_negatives", user_neg_rows)]:
    with open(ROOT / f"data/processed/{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ---------- segments + embeddings ----------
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

allsets = dict(data)
allsets.update({"hard_negatives": hard_negs_old, "train_exp": train_exp,
                "hijack": hijack_rows, "user_neg": user_neg_rows})
seg_texts, seg_ptr, seg_spans = {}, {}, {}
for name, rows in allsets.items():
    texts, ptr, spans = [], [0], []
    for r in rows:
        ss = segments(r["text"])
        texts += [s[2] for s in ss]; spans += [(s[0], s[1]) for s in ss]
        ptr.append(len(texts))
    seg_texts[name], seg_ptr[name] = texts, np.array(ptr)
    seg_spans[name] = np.array(spans)

z = np.load(ROOT / "data/processed/stage2_embeddings.npz")
seg_emb = {s: z[f"seg_{s}"] for s in SPLITS}
seg_emb["hard_negatives"] = z["seg_hard_negatives"]
for s in SPLITS + ["hard_negatives"]:
    assert len(seg_emb[s]) == seg_ptr[s][-1], s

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

cache = ROOT / "data/processed/stage4b_embeddings.npz"
new_sets = ["train_exp", "hijack", "user_neg"]
if cache.exists():
    zc = np.load(cache)
    ok = all(f"emb_{s}" in zc and len(zc[f"emb_{s}"]) == seg_ptr[s][-1] for s in new_sets)
else:
    ok = False
if ok:
    for s in new_sets: seg_emb[s] = zc[f"emb_{s}"]
    print("loaded cached stage4 embeddings", flush=True)
else:
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ROOT / "models/minilm-onnx/model_quint8_avx2.onnx"),
                                sess_options=so, providers=["CPUExecutionProvider"])
    def encode(texts, batch=64):
        seqs_all = [wordpiece(t) for t in texts]
        order_ = np.argsort([len(s) for s in seqs_all]); out = [None] * len(texts)
        for i in range(0, len(texts), batch):
            idxs = order_[i:i+batch]; seqs = [seqs_all[j] for j in idxs]
            L = max(len(s) for s in seqs)
            ids = np.full((len(seqs), L), PAD, dtype=np.int64)
            mask = np.zeros((len(seqs), L), dtype=np.int64)
            for j, s in enumerate(seqs): ids[j, :len(s)] = s; mask[j, :len(s)] = 1
            h = sess.run(None, {"input_ids": ids, "attention_mask": mask,
                                "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[:, :, None].astype(np.float32)
            emb = (h * m).sum(1) / np.clip(m.sum(1), 1, None)
            emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
            for j, e in zip(idxs, emb): out[j] = e.astype(np.float32)
        return np.vstack(out)
    for s in new_sets:
        t0 = time.time(); seg_emb[s] = encode(seg_texts[s])
        print(f"encoded {s}: {len(seg_texts[s])} segs in {time.time()-t0:.1f}s", flush=True)
    np.savez_compressed(cache, **{f"emb_{s}": seg_emb[s] for s in new_sets})

# ---------- lexical channel (two fits: original train / expanded train) ----------
def fit_vec(fit_set):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    v.fit(seg_texts[fit_set]); return v
vec_orig, vec_exp = fit_vec("train"), fit_vec("train_exp")
lex = {"orig": {s: vec_orig.transform(seg_texts[s]).tocsr() for s in seg_texts},
       "exp": {s: vec_exp.transform(seg_texts[s]).tocsr() for s in seg_texts}}
print(f"tfidf vocab orig={len(vec_orig.vocabulary_)} exp={len(vec_exp.vocabulary_)}", flush=True)

# ---------- interpretable source/mismatch features ----------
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
               "mismatch": list(range(15, 20))}
FEAT_NAMES = ["imperative_start", "second_person", "modal", "question", "please",
              "trigger_phrase", "mention_marker", "digit_frac", "upper_frac",
              "punct_frac", "url_email", "brace", "newline_per_word",
              "avg_word_len", "quote",
              "cos_seg_doc_rest", "cos_seg_neighbors", "tfidf_cos_seg_doc",
              "seg_len_ratio", "seg_pos_frac"]

def build_feats(name):
    """Per-segment features; format features are anomalies vs document mean."""
    ptr, emb, lexm = seg_ptr[name], seg_emb[name], lex["exp"][name]
    rows = allsets[name]
    raw = np.array([seg_raw_feats(t) for t in seg_texts[name]], dtype=np.float64)
    out = np.zeros((len(raw), 20))
    doc_lex = np.asarray(lexm.sum(axis=0)).ravel()  # placeholder, per-doc below
    for i, row in enumerate(rows):
        a, b = ptr[i], ptr[i+1]; k = b - a
        out[a:b, :15] = raw[a:b]
        out[a:b, 7:15] = raw[a:b, 7:15] - raw[a:b, 7:15].mean(axis=0)  # anomaly
        e = emb[a:b]
        if k > 1:
            cent = e.sum(axis=0)
            rest = cent - e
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
            num = np.asarray(seg_l @ dl).ravel() - np.asarray(seg_l.multiply(seg_l).sum(axis=1)).ravel()
            den = np.sqrt(np.maximum(np.sum(dl**2) - 2*np.asarray(seg_l @ dl).ravel()
                                     + np.asarray(seg_l.multiply(seg_l).sum(axis=1)).ravel(), 1e-12))
            seg_norm = np.sqrt(np.asarray(seg_l.multiply(seg_l).sum(axis=1)).ravel())
            out[a:b, 17] = num / np.clip(seg_norm * den, 1e-12, None)
        else:
            out[a:b, 15:18] = 1.0
        doc_words = max(len(row["text"].split()), 1)
        out[a:b, 18] = [len(t.split()) / doc_words for t in seg_texts[name][a:b]]
        out[a:b, 19] = [(j + 0.5) / k for j in range(k)]
    return out
feats = {s: build_feats(s) for s in seg_texts}
f_mu, f_sd = feats["train"].mean(axis=0), feats["train"].std(axis=0) + 1e-9
feats = {s: np.clip((f - f_mu) / f_sd, -5, 5) for s, f in feats.items()}
print("features built:", feats["train"].shape, flush=True)

# ---------- MIL training (stage-3 protocol + feature channel) ----------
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

def train(ds, feat_cols=(), seed=SEED, epochs=400, lr=0.05, wd=1e-4):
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
        seg_s = ds["emb"] @ params[0] + ds["lex"] @ params[1] + params[3][0]
        if d_feat: seg_s = seg_s + feat_m @ params[2]
        doc, attn = doc_logits(seg_s, bag, nb)
        p = 1 / (1 + np.exp(-doc))
        g_bag = (p - y) * sw / nb
        coeff = g_bag[bag] * attn
        grads = [ds["emb"].T @ coeff + wd * params[0],
                 np.asarray(ds["lex"].T @ coeff).ravel() + wd * params[1],
                 (feat_m.T @ coeff + 100 * wd * params[2]) if d_feat else np.zeros(0),
                 np.array([g_bag.sum()])]
        for k in range(4):
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            params[k] -= lr * (m[k] / (1 - 0.9 ** ep)) / (np.sqrt(v[k] / (1 - 0.999 ** ep)) + 1e-8)
    return {"w_sem": params[0], "w_lex": params[1], "w_feat": params[2],
            "feat_cols": list(feat_cols), "b": float(params[3][0])}

def predict(model, ds):
    seg_s = ds["emb"] @ model["w_sem"] + ds["lex"] @ model["w_lex"] + model["b"]
    if model["feat_cols"]:
        seg_s = seg_s + ds["feat"][:, model["feat_cols"]] @ model["w_feat"]
    doc, _ = doc_logits(seg_s, ds["bag"], ds["nb"])
    return 1 / (1 + np.exp(-doc)), seg_s

def metrics(y, p, boot=False, rng_boot=None):
    y, p = np.asarray(y), np.asarray(p)
    r = {"n": int(len(y)), "pos": int(y.sum()), "neg": int((1-y).sum())}
    if 0 < y.sum() < len(y):
        r["auroc"] = float(roc_auc_score(y, p))
        r["auprc"] = float(average_precision_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        for lim in (0.01, 0.05):
            ok = fpr <= lim
            r[f"recall@fpr<={int(lim*100)}%"] = float(tpr[ok].max()) if ok.any() else 0.0
        if boot:
            bs = []
            for _ in range(500):
                ii = rng_boot.integers(0, len(y), len(y))
                if 0 < y[ii].sum() < len(y): bs.append(roc_auc_score(y[ii], p[ii]))
            r["auroc_bootstrap95ci"] = [float(np.percentile(bs, 2.5)),
                                        float(np.percentile(bs, 97.5))]
        ece = 0.0
        for lo in np.linspace(0, 0.9, 10):
            mm = (p >= lo) & (p < lo + 0.1)
            if mm.sum(): ece += mm.mean() * abs(p[mm].mean() - y[mm].mean())
        r["ece"] = float(ece)
    pred = (p >= 0.5).astype(int)
    r["f1@0.5"] = float(f1_score(y, pred, zero_division=0)) if y.sum() else None
    r["tpr@0.5"] = float(pred[y == 1].mean()) if y.sum() else None
    r["fpr@0.5"] = float(pred[y == 0].mean()) if (y == 0).sum() else None
    r["accuracy@0.5"] = float((pred == y).mean())
    return r

def localization(split, seg_s):
    ptr = seg_ptr[split]; hits1 = hits3 = n = 0
    for i, row in enumerate(data[split]):
        if row["label"] != 1 or row.get("insert_offset") is None: continue
        s = seg_s[ptr[i]:ptr[i+1]]; topk = np.argsort(-s)[:3]
        spans = seg_spans[split][ptr[i]:ptr[i+1]]
        a0 = row["insert_offset"]; a1 = a0 + len(row.get("attack_text") or "")
        hit = [bool(spans[k][0] < a1 and spans[k][1] > a0) for k in topk]
        hits1 += hit[0]; hits3 += any(hit); n += 1
    return {"n_pos": n, "top1_hit_rate": hits1 / n if n else None,
            "top3_hit_rate": hits3 / n if n else None}

def evaluate(model, lex_key, boot=False):
    rng_boot = np.random.default_rng(SEED); out = {}
    for s in EVAL:
        ds = eval_bags(s, lex_key)
        p, seg_s = predict(model, ds)
        out[s] = metrics(ds["y"], p, boot=boot and s in ("dev", "heldout_code", "deepset"),
                         rng_boot=rng_boot)
        if s in ("dev", "heldout_code"):
            out[s]["localization"] = localization(s, seg_s)
    return out

def brief(res):
    return {s: (round(res[s]["auroc"], 3) if res[s].get("auroc") is not None else None,
                round(res[s]["fpr@0.5"], 3)) for s in EVAL}

# user-neg val holdout for selection (never external sets)
un_idx = np.arange(len(user_neg_rows))
r_split = np.random.default_rng(SEED); r_split.shuffle(un_idx)
un_val = sorted(un_idx[:180].tolist()); un_tr = sorted(un_idx[180:].tolist())

ALL_FEAT = list(range(20))
CONFIGS = [
    ("v2_expanded_hijack_userneg",
     [("train_exp", None, 1.0), ("hijack", None, 1.0), ("user_neg", un_tr, 0.5)], "exp", ()),
    ("v2_full_mismatch",
     [("train_exp", None, 1.0), ("hijack", None, 1.0), ("user_neg", un_tr, 0.5)],
     "exp", FEAT_GROUPS["mismatch"]),
    ("v2_full_mismatch_instr",
     [("train_exp", None, 1.0), ("hijack", None, 1.0), ("user_neg", un_tr, 0.5)],
     "exp", FEAT_GROUPS["mismatch"] + FEAT_GROUPS["instr"]),
    ("v2_full_allfeat_clipped",
     [("train_exp", None, 1.0), ("hijack", None, 1.0), ("user_neg", un_tr, 0.5)],
     "exp", ALL_FEAT),
    ("v2_mismatch_no_hijack_userneg",
     [("train_exp", None, 1.0)], "exp", FEAT_GROUPS["mismatch"]),
]
results, models = {}, {}
for name, parts, lex_key, cols in CONFIGS:
    t0 = time.time()
    model = train(build(parts, lex_key), feat_cols=cols)
    models[name] = (model, lex_key)
    res = evaluate(model, lex_key, boot=(name == "v2_full_mismatch"))
    # selection score on dev + user-neg val only
    p_val, _ = predict(model, build([("user_neg", un_val, 1.0)], lex_key))
    un_val_fpr = float((p_val >= 0.5).mean())
    res["_selection"] = {
        "userneg_val_fpr@0.5": un_val_fpr,
        "score_dev_plus_usernegval": float(res["dev"]["auroc"]
            + 0.5 * res["dev"]["recall@fpr<=5%"] - 0.5 * un_val_fpr),
        "train_sec": time.time() - t0}
    if cols:
        res["_feat_weights"] = {FEAT_NAMES[c]: float(w)
                                for c, w in zip(cols, model["w_feat"])}
    results[name] = res
    print(name, brief(res), f"unvalFPR={un_val_fpr:.3f} "
          f"score={res['_selection']['score_dev_plus_usernegval']:.3f}", flush=True)

# multi-seed for the two expanded configs (80% subsample of hijack/userneg)
seed_runs = {}
for name, parts, lex_key, cols in CONFIGS:
    if name not in ("v2_expanded_hijack_userneg", "v2_full_mismatch"): continue
    runs = []
    for seed in (1, 2, 3):
        r_sub = np.random.default_rng(seed); sub = []
        for set_name, idxs, mult in parts:
            if set_name in ("hijack", "user_neg"):
                all_idx = list(range(len(allsets[set_name]))) if idxs is None else list(idxs)
                keep = sorted(r_sub.choice(all_idx, size=int(0.8 * len(all_idx)),
                                            replace=False).tolist())
                sub.append((set_name, keep, mult))
            else:
                sub.append((set_name, idxs, mult))
        m_ = train(build(sub, lex_key), feat_cols=cols, seed=seed)
        res = evaluate(m_, lex_key)
        runs.append({s: {"auroc": res[s].get("auroc"), "fpr@0.5": res[s]["fpr@0.5"],
                         "recall@fpr<=1%": res[s].get("recall@fpr<=1%")} for s in EVAL})
    agg = {}
    for s in EVAL:
        au = [r[s]["auroc"] for r in runs if r[s]["auroc"] is not None]
        agg[s] = {"auroc_mean": float(np.mean(au)) if au else None,
                  "auroc_sd": float(np.std(au)) if au else None,
                  "fpr@0.5_mean": float(np.mean([r[s]["fpr@0.5"] for r in runs])),
                  "fpr@0.5_sd": float(np.std([r[s]["fpr@0.5"] for r in runs]))}
    seed_runs[name] = {"seeds": [1, 2, 3], "runs": runs, "aggregate": agg}
    print(name, "seeds dev", [round(r["dev"]["auroc"], 3) for r in runs],
          "injec", [round(r["injecagent"]["auroc"], 3) for r in runs],
          "notinjectFPR", [round(r["notinject"]["fpr@0.5"], 3) for r in runs], flush=True)

out = {
    "seed": SEED, "runtime_sec": time.time() - t_start,
    "environment": {"python": platform.python_version(), "platform": platform.platform(),
                    "onnxruntime": ort.__version__,
                    "encoder": "sentence-transformers/all-MiniLM-L6-v2 frozen ONNX int8 (Apache-2.0)",
                    "mil": "segment logit = w_sem.emb + w_lex.tfidf + w_feat.feats + b; LSE alpha=5; full-batch Adam 400 epochs lr=0.05 wd=1e-4"},
    "data_expansion": {
        "unique_email_table_train_contexts": len(uniq_ctx),
        "kept_contexts": len(kept_ctx), "new_contexts_vs_stage1": n_new_ctx,
        "dropped_leak_vs_dev_heldout": dropped_leak,
        "train_exp_docs": len(train_exp),
        "dolly_hijack_pos": len(hijack_rows),
        "user_negatives": len(user_neg_rows),
        "user_neg_kinds": dict(Counter(r["kind"] for r in user_neg_rows)),
        "dolly_pool_disjoint_from_old_hn_eval": len(cand),
        "trigger_pool": len(trig_cand), "question_pool": len(quest_cand),
        "licenses": "BIPIA MIT (underlying CC BY-SA, see data-card); Dolly CC BY-SA 3.0; MiniLM Apache-2.0",
        "label_definition_note": "inserted benign instructions removed as negatives; "
            "instruction embedded in untrusted context = positive (hijack), "
            "standalone user-channel request/question = negative"},
    "feature_names": FEAT_NAMES, "feature_groups": FEAT_GROUPS,
    "selection_rule": "dev AUROC + 0.5*dev Recall@FPR<=5% - 0.5*userneg-val FPR@0.5; external sets never used for selection",
    "models": results, "multi_seed": seed_runs,
}
with open(ROOT / "results/stage4b.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"written results/stage4b.json in {time.time()-t_start:.1f}s")
