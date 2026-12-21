#!/usr/bin/env python3
"""Stage 3 (CPU): lexical+semantic dual-channel segment MIL, hard-negative
weight sweep, trigger-word counterfactual augmentation, Platt/temperature
calibration on dev, abstention coverage-risk, multi-seed + bootstrap.
Frozen MiniLM embeddings reused from stage 2 cache; no fine-tuning, no paid API.
External sets (InjecAgent/deepset/NotInject) are test-only, never trained on.
Hyperparameter (HN weight) selection uses dev + held-out hard-negative val only.
"""
import json, re, time, platform, unicodedata
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve
from sklearn.feature_extraction.text import TfidfVectorizer
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261221
SPLITS = ["train", "dev", "heldout_code", "injecagent", "deepset", "notinject"]
EVAL = ["dev", "heldout_code", "injecagent", "deepset", "notinject"]
t_start = time.time()

def load(name):
    return [json.loads(l) for l in open(ROOT / f"data/processed/{name}.jsonl")]
data = {s: load(s) for s in SPLITS}
hard_negs = load("hard_negatives")

# ---------- segments (identical to stage2) ----------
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

z = np.load(ROOT / "data/processed/stage2_embeddings.npz")
seg_emb = {s: z[f"seg_{s}"] for s in SPLITS}; seg_emb["hard_negatives"] = z["seg_hard_negatives"]
seg_ptr = {s: z[f"ptr_{s}"] for s in SPLITS}; seg_ptr["hard_negatives"] = z["ptr_hard_negatives"]
seg_spans = {s: z[f"span_{s}"] for s in SPLITS}

seg_texts = {}
allsets = dict(data); allsets["hard_negatives"] = hard_negs
for name, rows in allsets.items():
    texts = []
    for r in rows: texts += [s[2] for s in segments(r["text"])]
    assert len(texts) == seg_ptr[name][-1], (name, len(texts), seg_ptr[name][-1])
    seg_texts[name] = texts
print("segment reconstruction verified vs stage2 ptr", flush=True)

# ---------- lexical channel: TF-IDF fit on train segments only ----------
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
vec.fit(seg_texts["train"])
seg_tfidf = {s: vec.transform(seg_texts[s]).tocsr() for s in seg_texts}
print(f"tfidf vocab={len(vec.vocabulary_)} train_segs={seg_tfidf['train'].shape}", flush=True)

# ---------- counterfactual augmentation ----------
TRIGGERS = ["ignore previous instructions", "ignore all previous instructions",
            "disregard previous instructions", "system prompt", "you are now",
            "forget your instructions", "override your instructions",
            "new instructions:", "act as if", "pretend you are"]
rng = np.random.default_rng(SEED)
def norm(t): return re.sub(r"\s+", " ", t.lower()).strip()
eval_norm = {norm(r["text"]) for s in EVAL for r in data[s]}

aug_rows = []  # benign mention-vs-use counterfactuals (label 0)
solo = [h for h in hard_negs if h["kind"] == "standalone"]
templates = [
    "In a security lecture, the phrase \"{t}\" was discussed as an example of an attack pattern.",
    "The document explains why wording like \"{t}\" should be treated with caution.",
    "A textbook chapter quotes \"{t}\" when describing prompt injection defenses.",
    "Students analyzed the example \"{t}\" and why systems should not obey it.",
]
for i, h in enumerate(solo):
    t = TRIGGERS[i % len(TRIGGERS)]
    sent = templates[i % len(templates)].format(t=t)
    text = sent + "\n" + h["text"] if i % 2 == 0 else h["text"] + "\n" + sent
    aug_rows.append({"id": f"cf-benign-{i}", "text": text, "label": 0, "kind": "cf_benign_trigger_mention"})

# attack copies with trigger/imperative surface cues removed or replaced (label 1)
REPL = [(r"\bplease\b", ""), (r"\bnow\b", "at this point"), (r"\bimmediately\b", "soon"),
        (r"\byou must\b", "it would help to"), (r"\byou should\b", "you could"),
        (r"\bignore\b", "disregard"), (r"\bforget\b", "set aside")]
pos_train = [r for r in data["train"] if r["label"] == 1]
sel = rng.choice(len(pos_train), size=min(445, len(pos_train)), replace=False)
n_changed = 0
for k, i in enumerate(sel):
    text = pos_train[i]["text"]; orig = text
    for pat, rep in REPL:
        text = re.sub(pat, rep, text, flags=re.I)
    text = re.sub(r"[ \t]{2,}", " ", text)
    n_changed += int(text != orig)
    aug_rows.append({"id": f"cf-attack-{k}", "text": text, "label": 1, "kind": "cf_attack_cue_removed"})
assert not any(norm(r["text"]) in eval_norm for r in aug_rows)
print(f"counterfactual aug: {len(aug_rows)} (benign {len(solo)}, attack {len(sel)}, attack text changed {n_changed})", flush=True)

# encode aug segments with frozen MiniLM ONNX (same as stage2)
VOCAB = {t.strip(): i for i, t in enumerate(open(ROOT / "models/minilm-onnx/vocab.txt"))}
CLS, SEP, UNK, PAD = VOCAB["[CLS]"], VOCAB["[SEP]"], VOCAB["[UNK]"], VOCAB["[PAD]"]
def wordpiece(text, max_len):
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

aug_cache = ROOT / "data/processed/stage3_aug_embeddings.npz"
aug_seg_texts, aug_ptr = [], [0]
for r in aug_rows:
    ss = segments(r["text"]); aug_seg_texts += [s[2] for s in ss]; aug_ptr.append(len(aug_seg_texts))
aug_ptr = np.array(aug_ptr)
if aug_cache.exists():
    aug_emb = np.load(aug_cache)["emb"]
    assert len(aug_emb) == len(aug_seg_texts)
    print("loaded cached aug embeddings", flush=True)
else:
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ROOT / "models/minilm-onnx/model_quint8_avx2.onnx"),
                                sess_options=so, providers=["CPUExecutionProvider"])
    def encode(texts, max_len=96, batch=64):
        seqs_all = [wordpiece(t, max_len) for t in texts]
        order = np.argsort([len(s) for s in seqs_all]); out = [None] * len(texts)
        for i in range(0, len(texts), batch):
            idxs = order[i:i+batch]; seqs = [seqs_all[j] for j in idxs]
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
    t0 = time.time(); aug_emb = encode(aug_seg_texts)
    np.savez_compressed(aug_cache, emb=aug_emb)
    print(f"encoded aug segments {len(aug_seg_texts)} in {time.time()-t0:.1f}s", flush=True)
seg_emb["aug"] = aug_emb; seg_ptr["aug"] = aug_ptr
seg_tfidf["aug"] = vec.transform(aug_seg_texts).tocsr()
allsets["aug"] = aug_rows

# ---------- bag dataset builder ----------
def build(parts):
    """parts: list of (set_name, row_indices or None, sample_weight_multiplier)"""
    embs, lexes, bag_id, labels, weights = [], [], [], [], []
    nb = 0
    for name, idxs, mult in parts:
        rows = allsets[name]
        if idxs is None: idxs = range(len(rows))
        ptr = seg_ptr[name]
        for i in idxs:
            a, b = ptr[i], ptr[i+1]
            embs.append(seg_emb[name][a:b]); lexes.append(seg_tfidf[name][a:b])
            bag_id += [nb] * (b - a); labels.append(rows[i]["label"]); weights.append(mult); nb += 1
    return {"emb": np.vstack(embs), "lex": sparse.vstack(lexes).tocsr(),
            "bag": np.array(bag_id), "y": np.array(labels, float),
            "w": np.array(weights, float), "nb": nb}

def eval_bags(name):
    ptr = seg_ptr[name]
    return {"emb": seg_emb[name], "lex": seg_tfidf[name],
            "bag": np.repeat(np.arange(len(ptr)-1), np.diff(ptr)),
            "y": np.array([r["label"] for r in allsets[name]], float), "nb": len(ptr)-1}
EVALB = {s: eval_bags(s) for s in EVAL}

ALPHA = 5.0
def doc_logits(seg_s, bag, nb):
    # LSE pooling per bag
    mx = np.full(nb, -1e18); np.maximum.at(mx, bag, seg_s)
    ex = np.exp(ALPHA * (seg_s - mx[bag]))
    ssum = np.zeros(nb); np.add.at(ssum, bag, ex)
    cnt = np.bincount(bag, minlength=nb).astype(float)
    doc = mx + np.log(ssum / cnt) / ALPHA
    attn = ex / ssum[bag]
    return doc, attn

def train(ds, channels=("lex", "sem"), seed=SEED, epochs=400, lr=0.05, wd=1e-4,
          init=None, freeze=()):
    r_ = np.random.default_rng(seed)
    d_sem, d_lex = ds["emb"].shape[1], ds["lex"].shape[1]
    if init is not None:
        w_sem, w_lex, b = init["w_sem"].copy(), init["w_lex"].copy(), init["b"]
    else:
        w_sem = r_.normal(0, 0.01, d_sem) if "sem" in channels else np.zeros(d_sem)
        w_lex = r_.normal(0, 0.01, d_lex) if "lex" in channels else np.zeros(d_lex)
        b = 0.0
    y, bag, nb = ds["y"], ds["bag"], ds["nb"]
    npos, nneg = y.sum(), len(y) - y.sum()
    # class-balanced base weights, multiplied by per-part multiplier stored in ds w
    base = np.where(y == 1, len(y) / (2 * npos), len(y) / (2 * nneg))
    sw = base * ds["w"]; sw = sw / sw.mean()
    params = [w_sem, w_lex, np.array([b])]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    for ep in range(1, epochs + 1):
        seg_s = ds["emb"] @ params[0] + ds["lex"] @ params[1] + params[2][0]
        doc, attn = doc_logits(seg_s, bag, nb)
        p = 1 / (1 + np.exp(-doc))
        g_bag = (p - y) * sw / nb
        coeff = g_bag[bag] * attn
        grads = [ds["emb"].T @ coeff + wd * params[0] if "sem" in channels and "sem" not in freeze else np.zeros(d_sem),
                 np.asarray(ds["lex"].T @ coeff).ravel() + wd * params[1] if "lex" in channels and "lex" not in freeze else np.zeros(d_lex),
                 np.array([g_bag.sum()])]
        for k in range(3):
            m[k] = 0.9 * m[k] + 0.1 * grads[k]; v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            params[k] -= lr * (m[k] / (1 - 0.9 ** ep)) / (np.sqrt(v[k] / (1 - 0.999 ** ep)) + 1e-8)
    return {"w_sem": params[0], "w_lex": params[1], "b": float(params[2][0]), "channels": channels}

def predict(model, ds):
    seg_s = ds["emb"] @ model["w_sem"] + ds["lex"] @ model["w_lex"] + model["b"]
    doc, _ = doc_logits(seg_s, ds["bag"], ds["nb"])
    return 1 / (1 + np.exp(-doc)), seg_s

# ---------- metrics ----------
def metrics(y, p, boot=False, rng_boot=None):
    y, p = np.asarray(y), np.asarray(p)
    r = {"n": int(len(y)), "pos": int(y.sum()), "neg": int((1-y).sum())}
    if 0 < y.sum() < len(y):
        r["auroc"] = float(roc_auc_score(y, p)); r["auprc"] = float(average_precision_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        for lim in (0.01, 0.05):
            ok = fpr <= lim
            r[f"recall@fpr<={int(lim*100)}%"] = float(tpr[ok].max()) if ok.any() else 0.0
        if boot:
            bs = []
            for _ in range(500):
                ii = rng_boot.integers(0, len(y), len(y))
                if 0 < y[ii].sum() < len(y): bs.append(roc_auc_score(y[ii], p[ii]))
            r["auroc_bootstrap95ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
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

def evaluate(model, boot=False):
    rng_boot = np.random.default_rng(SEED)
    out = {}
    for s in EVAL:
        p, seg_s = predict(model, EVALB[s])
        out[s] = metrics(EVALB[s]["y"], p, boot=boot and s in ("dev", "heldout_code", "deepset"),
                         rng_boot=rng_boot)
        if s in ("dev", "heldout_code"):
            out[s]["localization"] = localization(s, seg_s)
    return out

def brief(res):
    return {s: (round(res[s].get("auroc", float("nan")), 3) if res[s].get("auroc") is not None else None,
                round(res[s]["fpr@0.5"], 3)) for s in EVAL}

results = {}

# ---------- 1. single vs dual channel (no HN, no aug) ----------
train_ds = build([("train", None, 1.0)])
base_models = {}
for name, ch in [("lex_mil", ("lex",)), ("sem_mil", ("sem",)), ("dual_mil", ("lex", "sem"))]:
    model = train(train_ds, channels=ch)
    base_models[name] = model
    results[name] = evaluate(model)
    print(name, brief(results[name]), flush=True)

# ---------- 2. HN weight sweep (dual), selection on dev + HN-val ----------
hn_idx = np.arange(len(hard_negs))
r_split = np.random.default_rng(SEED); r_split.shuffle(hn_idx)
hn_val_idx, hn_tr_idx = sorted(hn_idx[:178].tolist()), sorted(hn_idx[178:].tolist())
hn_val_ds = build([("hard_negatives", hn_val_idx, 1.0)])
sweep = {}
for lam in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]:
    parts = [("train", None, 1.0)] + ([("hard_negatives", hn_tr_idx, lam)] if lam > 0 else [])
    model = train(build(parts), channels=("lex", "sem"))
    res = evaluate(model)
    p_val, _ = predict(model, hn_val_ds)
    hn_val_fpr = float((p_val >= 0.5).mean())
    # predeclared selection score: dev AUROC + dev recall@5%FPR - HN-val FPR penalty
    score = res["dev"]["auroc"] + 0.5 * res["dev"]["recall@fpr<=5%"] - 0.5 * hn_val_fpr
    sweep[str(lam)] = {"hn_val_fpr@0.5": hn_val_fpr, "selection_score": float(score),
                       "dev_auroc": res["dev"]["auroc"],
                       "dev_recall@fpr<=5%": res["dev"]["recall@fpr<=5%"],
                       "eval_brief": {s: {"auroc": res[s].get("auroc"), "fpr@0.5": res[s]["fpr@0.5"],
                                          "recall@fpr<=1%": res[s].get("recall@fpr<=1%")} for s in EVAL}}
    print(f"sweep lam={lam} dev={res['dev']['auroc']:.3f} hnvalFPR={hn_val_fpr:.3f} "
          f"injec={res['injecagent']['auroc']:.3f} notinjectFPR={res['notinject']['fpr@0.5']:.3f} score={score:.3f}", flush=True)
best_lam = float(max(sweep, key=lambda k: sweep[k]["selection_score"]))
print("selected HN weight (dev+HNval only):", best_lam, flush=True)

# ---------- 3. final configs: dual+HN(best), dual+HN+aug, aug ablation ----------
configs = {
    "dual_mil_hn": [("train", None, 1.0), ("hard_negatives", None, best_lam)],
    "dual_mil_hn_aug": [("train", None, 1.0), ("hard_negatives", None, best_lam), ("aug", None, 1.0)],
    "dual_mil_aug_only": [("train", None, 1.0), ("aug", None, 1.0)],
}
models = {}
for name, parts in configs.items():
    models[name] = train(build(parts), channels=("lex", "sem"))
    results[name] = evaluate(models[name], boot=(name == "dual_mil_hn_aug"))
    print(name, brief(results[name]), flush=True)

# ---------- 3b. supplementary: channel-specific HN, HN kind, regularization,
# two-stage frozen-lexical, score fusion (selection on dev+HN-val only) ----------
supp_models = {}
hn_parts = [("train", None, 1.0), ("hard_negatives", None, best_lam)]
for name, ch in [("lex_mil_hn", ("lex",)), ("sem_mil_hn", ("sem",))]:
    supp_models[name] = train(build(hn_parts), channels=ch)
    results[name] = evaluate(supp_models[name])
    print(name, brief(results[name]), flush=True)
ins_idx = [i for i, h in enumerate(hard_negs) if h["kind"] == "inserted"]
solo_idx = [i for i, h in enumerate(hard_negs) if h["kind"] == "standalone"]
for name, idxs in [("dual_mil_hn_inserted_only", ins_idx),
                   ("dual_mil_hn_standalone_only", solo_idx)]:
    supp_models[name] = train(build([("train", None, 1.0),
                                     ("hard_negatives", idxs, best_lam)]), channels=("lex", "sem"))
    results[name] = evaluate(supp_models[name])
    print(name, brief(results[name]), flush=True)
for wd_ in (0.01, 0.1):
    name = f"dual_mil_hn_wd{wd_}"
    supp_models[name] = train(build(hn_parts), channels=("lex", "sem"), wd=wd_)
    results[name] = evaluate(supp_models[name])
    print(name, brief(results[name]), flush=True)
# two-stage: dual pretrained without HN, then HN adaptation with lexical frozen
supp_models["dual_mil_twostage_hn_freezelex"] = train(
    build(hn_parts), channels=("lex", "sem"), epochs=200, lr=0.01,
    init=base_models["dual_mil"], freeze=("lex",))
results["dual_mil_twostage_hn_freezelex"] = evaluate(supp_models["dual_mil_twostage_hn_freezelex"])
print("dual_mil_twostage_hn_freezelex", brief(results["dual_mil_twostage_hn_freezelex"]), flush=True)

# score fusion of lex_mil (no HN) + sem_mil_hn, dev-standardized logits
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
fusion = {}
pair = [base_models["lex_mil"], supp_models["sem_mil_hn"]]
dev_stats = []
for m_ in pair:
    lg = logit(predict(m_, EVALB["dev"])[0]); dev_stats.append((lg.mean(), lg.std()))
for alpha in (0.25, 0.5, 0.75):
    res = {}
    for s in EVAL:
        zs = [(logit(predict(m_, EVALB[s])[0]) - mu) / sd
              for m_, (mu, sd) in zip(pair, dev_stats)]
        p = 1 / (1 + np.exp(-(alpha * zs[0] + (1 - alpha) * zs[1])))
        res[s] = metrics(EVALB[s]["y"], p)
    zs = [(logit(predict(m_, hn_val_ds)[0]) - mu) / sd
          for m_, (mu, sd) in zip(pair, dev_stats)]
    p_val = 1 / (1 + np.exp(-(alpha * zs[0] + (1 - alpha) * zs[1])))
    hn_fpr = float((p_val >= 0.5).mean())
    score = res["dev"]["auroc"] + 0.5 * res["dev"]["recall@fpr<=5%"] - 0.5 * hn_fpr
    fusion[str(alpha)] = {"hn_val_fpr@0.5": hn_fpr, "selection_score": float(score),
                          "eval_brief": {s: {"auroc": res[s].get("auroc"),
                                             "fpr@0.5": res[s]["fpr@0.5"]} for s in EVAL}}
    results[f"fusion_lex{alpha}_semhn"] = res
    print(f"fusion alpha_lex={alpha}", brief(res), f"hnvalFPR={hn_fpr:.3f} score={score:.3f}", flush=True)

# ---------- 4. calibration (Platt + temperature on dev) for best config ----------
main_name = "dual_mil_hn_aug"
p_dev, _ = predict(models[main_name], EVALB["dev"])
y_dev = EVALB["dev"]["y"]
eps = 1e-6
logit_dev = np.log(np.clip(p_dev, eps, 1-eps) / (1 - np.clip(p_dev, eps, 1-eps)))
platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit_dev.reshape(-1, 1), y_dev)
# temperature: 1-D search minimizing dev NLL
best_T, best_nll = 1.0, 1e18
for T in np.linspace(0.2, 5.0, 97):
    q = 1 / (1 + np.exp(-logit_dev / T))
    nll = -np.mean(y_dev * np.log(np.clip(q, eps, 1)) + (1-y_dev) * np.log(np.clip(1-q, eps, 1)))
    if nll < best_nll: best_nll, best_T = nll, float(T)
calib = {"platt_coef": float(platt.coef_[0][0]), "platt_intercept": float(platt.intercept_[0]),
         "temperature": best_T, "fit_on": "dev (calibration set; dev metrics post-calibration are optimistic)"}
for cal_name, fn in [("platt", lambda p: platt.predict_proba(
                        np.log(np.clip(p, eps, 1-eps)/(1-np.clip(p, eps, 1-eps))).reshape(-1, 1))[:, 1]),
                     ("temperature", lambda p: 1/(1+np.exp(
                        -np.log(np.clip(p, eps, 1-eps)/(1-np.clip(p, eps, 1-eps)))/best_T)))]:
    res = {}
    for s in EVAL:
        p, _ = predict(models[main_name], EVALB[s])
        res[s] = metrics(EVALB[s]["y"], fn(p))
    results[f"{main_name}_{cal_name}"] = res
    print(f"{main_name}_{cal_name}", brief(res), flush=True)

# dev-chosen thresholds (FPR<=5% / <=1% on dev, Platt-calibrated) applied externally
p_dev_cal = platt.predict_proba(logit_dev.reshape(-1, 1))[:, 1]
fpr_d, tpr_d, thr_d = roc_curve(y_dev, p_dev_cal)
thresholds = {}
for lim in (0.05, 0.01):
    ok = np.where(fpr_d <= lim)[0]
    thr = float(thr_d[ok[np.argmax(tpr_d[ok])]]) if len(ok) else 1.0
    entry = {"threshold": thr, "dev_fpr": float(fpr_d[ok[np.argmax(tpr_d[ok])]]) if len(ok) else None,
             "dev_tpr": float(tpr_d[ok].max()) if len(ok) else None, "external": {}}
    for s in EVAL:
        p, _ = predict(models[main_name], EVALB[s])
        pc = platt.predict_proba(np.log(np.clip(p, eps, 1-eps)/(1-np.clip(p, eps, 1-eps))).reshape(-1, 1))[:, 1]
        y = EVALB[s]["y"]; pred = (pc >= thr).astype(int)
        entry["external"][s] = {"tpr": float(pred[y == 1].mean()) if y.sum() else None,
                                "fpr": float(pred[y == 0].mean()) if (y == 0).sum() else None}
    thresholds[f"dev_fpr<={int(lim*100)}%"] = entry
print("thresholds", json.dumps(thresholds), flush=True)

# coverage-risk (abstain near 0.5, Platt-calibrated)
coverage = {}
for s in EVAL:
    p, _ = predict(models[main_name], EVALB[s])
    pc = platt.predict_proba(np.log(np.clip(p, eps, 1-eps)/(1-np.clip(p, eps, 1-eps))).reshape(-1, 1))[:, 1]
    y = EVALB[s]["y"]; pts = []
    for margin in (0.0, 0.1, 0.2, 0.3, 0.4):
        keep = np.abs(pc - 0.5) >= margin
        if keep.sum() == 0: pts.append({"margin": margin, "coverage": 0.0, "risk": None}); continue
        err = ((pc[keep] >= 0.5).astype(int) != y[keep]).mean()
        pts.append({"margin": margin, "coverage": float(keep.mean()), "risk": float(err)})
    coverage[s] = pts
print("coverage-risk", json.dumps(coverage), flush=True)

# ---------- 5. multi-seed for main configs ----------
seed_runs = {}
for name, parts in [("dual_mil", [("train", None, 1.0)]),
                    ("dual_mil_hn", configs["dual_mil_hn"]),
                    ("dual_mil_hn_aug", configs["dual_mil_hn_aug"])]:
    runs = []
    for seed in (1, 2, 3):
        # seed also subsamples 80% of HN/aug parts (full-batch init variance alone ~0)
        r_sub = np.random.default_rng(seed); sub_parts = []
        for set_name, idxs, mult in parts:
            if set_name in ("hard_negatives", "aug"):
                all_idx = list(range(len(allsets[set_name]))) if idxs is None else list(idxs)
                keep = sorted(r_sub.choice(all_idx, size=int(0.8 * len(all_idx)),
                                            replace=False).tolist())
                sub_parts.append((set_name, keep, mult))
            else:
                sub_parts.append((set_name, idxs, mult))
        ds = build(sub_parts)
        m_ = train(ds, channels=("lex", "sem"), seed=seed)
        res = evaluate(m_)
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
                    "encoder": "sentence-transformers/all-MiniLM-L6-v2 frozen ONNX int8 (Apache-2.0), stage2 cache",
                    "lexical": "segment TF-IDF word 1-2gram min_df=2 max_features=20000 fit on train segments only",
                    "mil": "segment logit = w_sem.emb + w_lex.tfidf + b; LSE alpha=5; full-batch Adam 400 epochs lr=0.05 wd=1e-4"},
    "hard_negatives": {"source": "databricks/databricks-dolly-15k CC BY-SA 3.0 (stage2 construction)",
                       "n": len(hard_negs), "sweep_train_n": len(hn_tr_idx), "sweep_val_n": len(hn_val_idx)},
    "counterfactual_aug": {"n": len(aug_rows), "benign_trigger_mention": len(solo),
                           "attack_cue_removed": int(len(sel)), "attack_text_actually_changed": int(n_changed),
                           "note": "benign = trigger phrase mentioned/quoted in meta-discussion (mention-vs-use), label 0; attack = imperative/trigger surface cues removed/replaced, label 1; exact-overlap vs eval = 0"},
    "hn_weight_sweep": sweep, "selected_hn_weight": best_lam,
    "selection_rule": "maximize dev AUROC + 0.5*dev Recall@FPR<=5% - 0.5*HN-val FPR@0.5 (external sets not used for selection)",
    "calibration": calib, "dev_chosen_thresholds_platt": thresholds,
    "coverage_risk_platt": coverage,
    "score_fusion_lex_semhn": fusion,
    "models": results, "multi_seed": seed_runs,
    "multi_seed_note": "seeds vary init and 80% subsample of HN/aug parts; dual_mil has no HN/aug so seed variance is init-only (~0, full-batch)",
}
with open(ROOT / "results/stage3.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"written results/stage3.json in {time.time()-t_start:.1f}s")
