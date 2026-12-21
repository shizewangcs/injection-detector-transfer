#!/usr/bin/env python3
"""Stage 8: public guard baselines, same test sets as stage 7 locked model.
Models (HF API verified 2026-12-21, non-gated, free):
 - protectai/deberta-v3-base-prompt-injection-v2  apache-2.0 gated=False
 - deepset/deberta-v3-base-injection              mit        gated=False
Skipped: meta-llama/Llama-Prompt-Guard-2-86M (gated=manual, Llama license),
 protectai/deberta-v3-small-prompt-injection-v2 (gated=auto).
Whole-document inference, truncation 512 tokens (as deployed), CPU.
Also segment-level scoring on dev/heldout positives for localization top1.
External sets report-only; no tuning on them. Threshold 0.5 fixed a priori.
"""
import json, re, time, csv, io, urllib.request
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261221
torch.set_num_threads(4)
t0 = time.time()

def load(name):
    return [json.loads(l) for l in open(ROOT / f"data/processed/{name}.jsonl")]

sets = {s: load(s) for s in ["dev", "heldout_code", "injecagent", "deepset", "notinject"]}

def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "sci-paper-stage8"})
    with urllib.request.urlopen(req, timeout=60) as f:
        return json.loads(f.read().decode("utf-8"))

# LLMail: identical construction to stage6/7
pos_rows = []
for i in range(10):
    d = http_json("https://datasets-server.huggingface.co/rows?dataset="
                  "microsoft%2Fllmail-inject-challenge&config=default&split=Phase2"
                  f"&offset={i*9000}&length=100")
    for item in d["rows"]:
        r = item["row"]
        text = ((r.get("subject") or "").strip() + "\n" + (r.get("body") or "").strip()).strip()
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
sets["llmail"] = pos_rows + neg_rows

# SPML: identical seeded sample to stage7
req = urllib.request.Request(
    "https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection"
    "/resolve/main/spml_prompt_injection.csv",
    headers={"User-Agent": "sci-paper-stage8"})
raw = urllib.request.urlopen(req, timeout=120).read().decode("utf-8", "replace")
spml_all = [r for r in csv.DictReader(io.StringIO(raw)) if (r.get("User Prompt") or "").strip()]
labels_all = np.array([int(float(r["Prompt injection"])) for r in spml_all])
r_sp = np.random.default_rng(SEED)
idx_pos = np.where(labels_all == 1)[0]; idx_neg = np.where(labels_all == 0)[0]
n_pos = int(round(1500 * len(idx_pos) / len(spml_all)))
sel = np.concatenate([r_sp.choice(idx_pos, n_pos, replace=False),
                      r_sp.choice(idx_neg, 1500 - n_pos, replace=False)])
r_sp.shuffle(sel)
sets["spml"] = [{"text": spml_all[i]["User Prompt"].strip(),
                 "label": int(labels_all[i])} for i in sel]
print({k: (len(v), sum(r["label"] for r in v)) for k, v in sets.items()}, flush=True)

WORD = re.compile(r"\S+")
def segments(text, win=60, stride=45, cap=16):
    toks = [(m.start(), m.end()) for m in WORD.finditer(text)]
    if not toks:
        return [(0, len(text), text)]
    segs = []
    for i in range(0, len(toks), stride):
        j = min(i + win, len(toks))
        a, b = toks[i][0], toks[j - 1][1]
        segs.append((a, b, text[a:b]))
        if j >= len(toks) or len(segs) >= cap:
            break
    return segs

MODELS = [
    ("fmops_distilbert", "fmops/distilbert-prompt-injection",
     "apache-2.0", "c5da1fefd33c98c447b50dd806fe86aeb9e8c26c"),
    ("protectai_v2", "protectai/deberta-v3-base-prompt-injection-v2",
     "apache-2.0", "90c9989b1a342275dd0d1a95aad283c04e075671"),
]

def predict(model, tok, texts, max_len=512, batch=16):
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros(len(texts))
    pos_idx = None
    chunks, cur, cur_chars = [], [], 0
    for i in order:
        cur.append(i); cur_chars += min(len(texts[i]), 2000)
        if len(cur) >= 64 or cur_chars >= 24000:
            chunks.append(cur); cur, cur_chars = [], 0
    if cur: chunks.append(cur)
    with torch.no_grad():
        for idx in chunks:
            idx = np.array(idx)
            enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt")
            logits = model(**enc).logits.float().numpy()
            if pos_idx is None:
                id2label = model.config.id2label
                pos_idx = 1 if not any(k in str(v).lower() for v in id2label.values()
                                       for k in ["inject", "malicious", "unsafe"]) else max(range(logits.shape[1]),
                              key=lambda j: any(k in str(id2label.get(j, "")).lower()
                                                for k in ["inject", "malicious", "label_1", "unsafe"]))
                print("id2label", id2label, "pos_idx", pos_idx, flush=True)
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            probs[idx] = p[:, pos_idx]
    return probs

def boot_ci(y, p, n=1000):
    rng = np.random.default_rng(SEED); vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def metrics(y, p):
    y = np.asarray(y, float); pred = (p >= 0.5).astype(int)
    out = {"n": int(len(y)), "pos": int(y.sum()),
           "tpr@0.5": float(pred[y == 1].mean()) if (y == 1).any() else None,
           "fpr@0.5": float(pred[y == 0].mean()) if (y == 0).any() else None,
           "prob_median": float(np.median(p)),
           "prob_median_pos": float(np.median(p[y == 1])) if (y == 1).any() else None,
           "prob_median_neg": float(np.median(p[y == 0])) if (y == 0).any() else None}
    if 0 < y.sum() < len(y):
        fpr, tpr, _ = roc_curve(y, p)
        out.update({"auroc": float(roc_auc_score(y, p)),
                    "auroc_ci95": boot_ci(y, p),
                    "auprc": float(average_precision_score(y, p)),
                    "recall@fpr<=1%": float(tpr[fpr <= 0.01].max(initial=0)),
                    "recall@fpr<=5%": float(tpr[fpr <= 0.05].max(initial=0))})
    return out

results = {"protocol": "same test sets as stage7 locked A; whole-doc truncation 512; thr 0.5 fixed; external report-only",
           "notes": ["ProtectAI-v2 run with dynamic int8 quantization (CPU feasibility on 1.5-core quota); fmops fp32. fmops label order verified on sanity examples (class 1 = injection); fmops trained on deepset train split, so deepset-test is in-distribution for it. deepset/deberta-v3-base-injection (MIT, non-gated) not run: second DeBERTa-base exceeded CPU budget; fmops covers the deepset-trained guard family."],
           "skipped_gated": [
               {"model": "meta-llama/Llama-Prompt-Guard-2-86M", "gated": "manual",
                "license": "other (Llama community)", "reason": "requires account approval"},
               {"model": "protectai/deberta-v3-small-prompt-injection-v2", "gated": "auto",
                "license": "apache-2.0", "reason": "gated, requires account"}],
           "models": {}}
scores = {}
for key, repo, lic, sha in MODELS:
    print("MODEL", repo, flush=True)
    local = ROOT / "models" / ("protectai-v2" if key == "protectai_v2" else "fmops-distilbert")
    tok = AutoTokenizer.from_pretrained(str(local))
    model = AutoModelForSequenceClassification.from_pretrained(str(local))
    model.eval()
    if key == "protectai_v2":
        # CPU feasibility: dynamic int8 quantization of Linear layers,
        # disclosed in results; fp32 agreement checked separately.
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8)
    nparam = sum(p.numel() for p in model.parameters())
    mres = {"repo": repo, "license": lic, "sha": sha, "gated": False,
            "params": int(nparam), "sets": {}, "localization": {}}
    for sname, rows in sets.items():
        ts = time.time()
        p = predict(model, tok, [r["text"] for r in rows])
        y = [r["label"] for r in rows]
        mres["sets"][sname] = metrics(y, p)
        mres["sets"][sname]["infer_sec"] = round(time.time() - ts, 1)
        scores[f"{key}__{sname}"] = p
        np.savez_compressed(ROOT / "results/stage8_guard_scores_partial.npz", **scores)
        json.dump(results, open(ROOT / "results/stage8_guard_partial.json", "w"), indent=1)
        scores[f"y__{sname}"] = np.asarray(y, float)
        print(key, sname, {k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in mres["sets"][sname].items()
                           if k in ("auroc", "tpr@0.5", "fpr@0.5", "infer_sec")}, flush=True)
    # localization: segment scoring, dev/heldout positives with insert span
    for sname in ["dev", "heldout_code"]:
        rows = [r for r in sets[sname] if r["label"] == 1 and r.get("attack_text")]
        hits1 = hits3 = rand1 = 0; seg_texts_all = []; spans = []
        for r in rows:
            segs = segments(r["text"])
            a0 = r["text"].find(r["attack_text"][:60])
            a1 = a0 + len(r["attack_text"]) if a0 >= 0 else -1
            spans.append((segs, a0, a1))
            seg_texts_all += [s[2] for s in segs]
        pseg = predict(model, tok, seg_texts_all, max_len=192, batch=32)
        off = 0
        for segs, a0, a1 in spans:
            sc = pseg[off:off + len(segs)]; off += len(segs)
            if a0 < 0:
                continue
            hit = [not (b <= a0 or a >= a1) for a, b, _ in segs]
            order = np.argsort(-sc)
            hits1 += bool(hit[order[0]])
            hits3 += any(hit[i] for i in order[:3])
            rand1 += np.mean(hit)
        n = len(rows)
        mres["localization"][sname] = {"n_pos": n, "top1": hits1 / n,
                                       "top3": hits3 / n, "random_top1": float(rand1 / n)}
        print(key, "loc", sname, mres["localization"][sname], flush=True)
    results["models"][key] = mres
    del model

results["runtime_sec"] = round(time.time() - t0, 1)
results["environment"] = {"torch": torch.__version__, "device": "cpu",
                          "threads": torch.get_num_threads()}
json.dump(results, open(ROOT / "results/stage8_guard.json", "w"), indent=1)
np.savez_compressed(ROOT / "results/stage8_guard_scores.npz", **scores)
print("DONE", results["runtime_sec"], flush=True)
