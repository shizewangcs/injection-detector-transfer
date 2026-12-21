# When Does a Lightweight Injection Detector Transfer?

Localization, artifact auditing, and score-scale drift in indirect prompt
injection (IPI). Code and result summaries accompanying the manuscript in
`manuscript/manuscript.md`.

## What this is

A lightweight multiple-instance-learning (MIL) detector for indirect prompt
injection in untrusted content (TF-IDF + frozen MiniLM + interpretable
mismatch features, log-sum-exp aggregation, segment localization), plus a
pre-registered transfer audit: internal-only model selection, untouched
external validation (SPML), explored external sets disclosed as such
(InjecAgent, deepset, NotInject, LLMail-Inject), an insertion-artifact
audit, and a negative-result matrix (calibration, fusion, format
augmentation, channel features, stratified thresholds).

Headline boundary: localization top-1 0.955–0.983 and untouched direct
injection AUROC 0.968, but fixed-threshold TPR 0.000 on tool-output
injections and AUROC 0.592 on real adaptive email attacks. See the
manuscript for the full account; do not deploy this detector as-is.

## Layout

- `src/` — data construction and stage 1–8 experiment scripts
- `results/` — JSON result summaries for every stage
- `notes/` — data card and pre-registered protocols (locked before runs)
- `manuscript/` — paper draft and tables
- `figures/` — generated figures (PNG/PDF) after running stage 8

## Data (not included)

No raw or processed dataset text is redistributed here, because several
sources carry share-alike or otherwise restrictive terms. Download the
public sources yourself and rebuild the splits:

| Dataset | Source | License (verify before use) |
|---|---|---|
| BIPIA | github.com/microsoft/BIPIA | MIT repo; underlying corpora CC BY-SA |
| InjecAgent | github.com/uiuc-kang-lab/InjecAgent | MIT |
| deepset/prompt-injections | Hugging Face | wording inconsistent (apache-2.0 / cc-by-4.0) |
| NotInject | github.com/leolee99/InjecGuard | MIT |
| LLMail-Inject | HF microsoft/llmail-inject-challenge | MIT, non-gated |
| SPML | HF reshabhs/SPML_Chatbot_Prompt_Injection | MIT, non-gated |
| databricks-dolly-15k | Hugging Face | CC BY-SA 3.0 |
| MiniLM-L6-v2 | HF sentence-transformers | Apache-2.0 |
| ProtectAI guard | HF protectai/deberta-v3-base-prompt-injection-v2 | Apache-2.0 |
| fmops guard | HF fmops/distilbert-prompt-injection | Apache-2.0 |

Place raw downloads under `data/raw/` as described in `notes/data-card.md`,
then run `src/build_data.py` (seed 20261221). Splits are context- and
template-disjoint; see the data card for construction details and known
limitations (e.g., InjecAgent has only 17 unique clean templates).

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/build_data.py
.venv/bin/python src/baselines.py      # stage 1
.venv/bin/python -u src/stage2.py      # ... through stage7.py
.venv/bin/python -u src/stage8_guard.py
.venv/bin/python src/stage8_figures.py
.venv/bin/python src/stage8_tables.py
```

CPU-only; the guard comparison is the slowest part on small machines
(ProtectAI-v2 is run with dynamic int8 quantization, disclosed in the
manuscript). External sets are report-only and must not be used for model
selection if you want to preserve the protocol.

## License

Code: MIT (see `LICENSE`). Datasets and third-party models keep their own
licenses above. Manuscript text: all rights reserved by the author(s)
unless stated otherwise.

## Citation

[TO BE ADDED AFTER PUBLICATION]
