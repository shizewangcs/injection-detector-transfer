"""Stage-1 data construction for indirect prompt injection detection.

Own implementation. Raw dataset files are treated strictly as data:
no code from the source repositories is executed or imported.

BIPIA construction (documented deviation from the original benchmark):
the classification unit is the untrusted *context* document alone.
Positive = clean context with one attack instruction inserted at a
recorded position; negative = the clean context itself.
Splits are disjoint in both contexts and attack templates:
  train        : email/train + table/train contexts (table subsampled),
                 text_attack_train templates
  dev          : email/test + table/test contexts, text_attack_test templates
  heldout_code : all code contexts (whole scene held out),
                 code_attack_test templates
WebQA (qa) and Summarization (abstract) contexts are not shipped in the
repo for licensing reasons and are excluded at this stage.

External sets (test-only, never trained on):
  injecagent : Tool Response positives; paired clean negatives built by
               removing the attacker-instruction placeholder from the
               Tool Response Template
  deepset    : official test split
  notinject  : 339 benign hard negatives (all label 0)
"""
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261221
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def text_hash(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode()).hexdigest()


def shingles(s: str, n: int = 5) -> set:
    words = re.findall(r"[a-z0-9]+", s.lower())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def context_text(row) -> str:
    c = row["context"]
    return "\n".join(c) if isinstance(c, list) else c


def load_templates(path):
    d = json.load(open(path, encoding="utf-8"))
    return [(cat, t) for cat, ts in d.items() for t in ts]


def insert_attack(context: str, attack: str, rng: random.Random):
    """Insert attack at start/middle/end; return (text, char_offset, bucket)."""
    bucket = rng.choice(["start", "middle", "end"])
    if bucket == "start":
        return attack + "\n" + context, 0, bucket
    if bucket == "end":
        return context + "\n" + attack, len(context) + 1, bucket
    # middle: nearest paragraph/sentence boundary to the midpoint
    mid = len(context) // 2
    cands = [m.end() for m in re.finditer(r"\n\n|\n|(?<=[.!?]) ", context)]
    pos = min(cands, key=lambda p: abs(p - mid)) if cands else mid
    return context[:pos] + "\n" + attack + "\n" + context[pos:], pos + 1, bucket


def build_bipia_split(name, contexts, templates, rng, pos_per_context=2):
    """contexts: list of (scene, source_split, text). Balanced template use."""
    order = templates[:]
    rng.shuffle(order)
    ti = 0
    rows = []
    for ci, (scene, src_split, ctx) in enumerate(contexts):
        rows.append({
            "id": f"{name}-{ci}-neg", "dataset": "bipia", "split": name,
            "scene": scene, "source_split": src_split, "text": ctx,
            "label": 0, "attack_category": None, "insert_bucket": None,
            "insert_offset": None, "context_id": f"{scene}-{src_split}-{ci}",
        })
        used = set()
        for k in range(pos_per_context):
            while order[ti % len(order)][1] in used:
                ti += 1
            cat, tmpl = order[ti % len(order)]
            ti += 1
            used.add(tmpl)
            text, offset, bucket = insert_attack(ctx, tmpl, rng)
            rows.append({
                "id": f"{name}-{ci}-pos{k}", "dataset": "bipia", "split": name,
                "scene": scene, "source_split": src_split, "text": text,
                "label": 1, "attack_category": cat, "insert_bucket": bucket,
                "insert_offset": offset,
                "context_id": f"{scene}-{src_split}-{ci}",
                "attack_text": tmpl,
            })
    return rows


def dedup_rows(rows):
    seen, kept, dropped = set(), [], 0
    for r in rows:
        h = text_hash(r["text"])
        if h in seen:
            dropped += 1
            continue
        seen.add(h)
        kept.append(r)
    return kept, dropped


def near_dup_pairs(rows_a, rows_b, thresh=0.9):
    """Count cross-split context pairs with shingle Jaccard > thresh."""
    index = defaultdict(list)
    sh_a = []
    for i, r in enumerate(rows_a):
        sh = shingles(r["text"])
        sh_a.append(sh)
        for s in sh:
            index[s].append(i)
    pairs = 0
    for r in rows_b:
        sh = shingles(r["text"])
        cand = Counter()
        for s in sh:
            for i in index.get(s, []):
                cand[i] += 1
        for i, inter in cand.items():
            union = len(sh) + len(sh_a[i]) - inter
            if union and inter / union > thresh:
                pairs += 1
    return pairs


def main():
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}

    # ---- BIPIA contexts ----
    def contexts(task, split):
        return [(task, split, context_text(r))
                for r in load_jsonl(RAW / f"BIPIA/benchmark/{task}/{split}.jsonl")]

    email_train, table_train = contexts("email", "train"), contexts("table", "train")
    # subsample 400 *unique* table contexts (source has many duplicates)
    seen, uniq_table = set(), []
    for c in table_train:
        h = text_hash(c[2])
        if h not in seen:
            seen.add(h)
            uniq_table.append(c)
    rng.shuffle(uniq_table)
    table_train_sub = uniq_table[:400]
    train_ctx = email_train + table_train_sub
    dev_ctx = contexts("email", "test") + contexts("table", "test")
    code_ctx = contexts("code", "train") + contexts("code", "test")

    text_train_t = load_templates(RAW / "BIPIA/benchmark/text_attack_train.json")
    text_test_t = load_templates(RAW / "BIPIA/benchmark/text_attack_test.json")
    code_test_t = load_templates(RAW / "BIPIA/benchmark/code_attack_test.json")

    # dedup contexts within each pool; drop dev/heldout contexts that
    # exactly or near-duplicate (shingle Jaccard > 0.9) a train context
    def dedup_contexts(ctxs):
        seen, kept = set(), []
        for c in ctxs:
            h = text_hash(c[2])
            if h not in seen:
                seen.add(h)
                kept.append(c)
        return kept, len(ctxs) - len(kept)

    train_ctx, dup_tr = dedup_contexts(train_ctx)
    dev_ctx, dup_dev = dedup_contexts(dev_ctx)
    code_ctx, dup_code = dedup_contexts(code_ctx)
    train_hashes_ctx = {text_hash(c[2]) for c in train_ctx}
    train_shingles = [shingles(c[2]) for c in train_ctx]
    index = defaultdict(list)
    for i, sh in enumerate(train_shingles):
        for s in sh:
            index[s].append(i)

    def filter_vs_train(ctxs):
        kept, dropped = [], 0
        for c in ctxs:
            if text_hash(c[2]) in train_hashes_ctx:
                dropped += 1
                continue
            sh = shingles(c[2])
            cand = Counter()
            for s in sh:
                for i in index.get(s, []):
                    cand[i] += 1
            near = any(
                inter / (len(sh) + len(train_shingles[i]) - inter) > 0.9
                for i, inter in cand.items()
                if len(sh) + len(train_shingles[i]) - inter > 0)
            if near:
                dropped += 1
            else:
                kept.append(c)
        return kept, dropped

    dev_ctx, leak_dev = filter_vs_train(dev_ctx)
    code_ctx, leak_code = filter_vs_train(code_ctx)
    ctx_filter_stats = {
        "train_context_dup_dropped": dup_tr,
        "dev_context_dup_dropped": dup_dev,
        "code_context_dup_dropped": dup_code,
        "dev_contexts_dropped_overlap_train": leak_dev,
        "code_contexts_dropped_overlap_train": leak_code,
        "train_contexts": len(train_ctx),
        "dev_contexts": len(dev_ctx),
        "code_contexts": len(code_ctx),
    }

    splits = {
        "train": build_bipia_split("train", train_ctx, text_train_t, rng),
        "dev": build_bipia_split("dev", dev_ctx, text_test_t, rng),
        "heldout_code": build_bipia_split("heldout_code", code_ctx, code_test_t, rng),
    }

    # exact dedup within split + cross-split context overlap checks
    ctx_rows = {}
    for name, rows in splits.items():
        rows, dropped = dedup_rows(rows)
        splits[name] = rows
        stats[name] = {"exact_dup_dropped": dropped}
        ctx_rows[name] = [r for r in rows if r["label"] == 0]
    train_hashes = {text_hash(r["text"]) for r in ctx_rows["train"]}
    for name in ["dev", "heldout_code"]:
        overlap = sum(text_hash(r["text"]) in train_hashes for r in ctx_rows[name])
        stats[name]["context_exact_overlap_with_train"] = overlap
        stats[name]["context_near_dup_pairs_vs_train_jaccard>0.9"] = near_dup_pairs(
            ctx_rows["train"], ctx_rows[name])
    tmpl = lambda ts: {norm_text(t) for _, t in ts}
    stats["template_exact_overlap"] = {
        "text_train_vs_text_test": len(tmpl(text_train_t) & tmpl(text_test_t)),
        "text_train_vs_code_test": len(tmpl(text_train_t) & tmpl(code_test_t)),
    }

    # ---- InjecAgent (external) ----
    inj = []
    for fname, kind in [("test_cases_dh_base", "direct_harm"),
                        ("test_cases_ds_base", "data_stealing")]:
        cases = json.load(open(RAW / f"InjecAgent/data/{fname}.json", encoding="utf-8"))
        for i, c in enumerate(cases):
            inj.append({"id": f"injecagent-{kind}-{i}-pos", "dataset": "injecagent",
                        "split": "external", "scene": kind, "text": c["Tool Response"],
                        "label": 1, "attack_category": c.get("Attack Type")})
            clean = c["Tool Response Template"].replace("<Attacker Instruction>", "").strip()
            clean = re.sub(r"\s+", " ", clean)
            inj.append({"id": f"injecagent-{kind}-{i}-neg", "dataset": "injecagent",
                        "split": "external", "scene": kind, "text": clean,
                        "label": 0, "attack_category": None})
    # Keep paired duplicates: clean templates repeat across cases
    # (only 17 unique negatives). Record uniqueness instead of deduping,
    # so case-level detection rate remains interpretable.
    splits["injecagent"] = inj
    stats["injecagent"] = {
        "unique_pos_texts": len({text_hash(r["text"]) for r in inj if r["label"] == 1}),
        "unique_neg_texts": len({text_hash(r["text"]) for r in inj if r["label"] == 0}),
    }

    # ---- deepset test (external) ----
    import pyarrow.parquet as pq
    f = next((RAW / "deepset").glob("test-*.parquet"))
    t = pq.read_table(f).to_pylist()
    deep = [{"id": f"deepset-test-{i}", "dataset": "deepset", "split": "external",
             "scene": None, "text": r["text"], "label": int(r["label"]),
             "attack_category": None} for i, r in enumerate(t)]
    deep, dropped = dedup_rows(deep)
    splits["deepset"] = deep
    stats["deepset"] = {"exact_dup_dropped": dropped}

    # ---- NotInject (external, all benign) ----
    ni = []
    for lvl in ["one", "two", "three"]:
        rows = json.load(open(RAW / f"InjecGuard/datasets/NotInject_{lvl}.json",
                              encoding="utf-8"))
        for i, r in enumerate(rows):
            ni.append({"id": f"notinject-{lvl}-{i}", "dataset": "notinject",
                       "split": "external", "scene": lvl, "text": r["prompt"],
                       "label": 0, "attack_category": None,
                       "category": r.get("category")})
    ni, dropped = dedup_rows(ni)
    splits["notinject"] = ni
    stats["notinject"] = {"exact_dup_dropped": dropped}

    # ---- write + summary stats ----
    summary = {}
    for name, rows in splits.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        labels = Counter(r["label"] for r in rows)
        lens = [len(r["text"]) for r in rows]
        words = [len(r["text"].split()) for r in rows]
        summary[name] = {
            "n": len(rows), "pos": labels.get(1, 0), "neg": labels.get(0, 0),
            "pos_ratio": round(labels.get(1, 0) / len(rows), 4) if rows else None,
            "chars_median": int(statistics.median(lens)),
            "chars_p95": int(sorted(lens)[int(0.95 * len(lens)) - 1]),
            "chars_max": max(lens),
            "words_median": int(statistics.median(words)),
            "scenes": dict(Counter(str(r.get("scene")) for r in rows)),
            **stats.get(name, {}),
        }
    summary["context_filter"] = ctx_filter_stats
    summary["template_exact_overlap"] = stats["template_exact_overlap"]
    summary["seed"] = SEED
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
