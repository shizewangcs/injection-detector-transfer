# When Does a Lightweight Injection Detector Transfer? Localization, Artifact Auditing, and Score-Scale Drift in Indirect Prompt Injection

**Authors:** [AUTHOR NAME(S) — TO BE CONFIRMED]
**Affiliation:** [AFFILIATION — TO BE CONFIRMED]
**Corresponding author:** [NAME, EMAIL — TO BE CONFIRMED]
**ORCID:** [TO BE CONFIRMED]

> Draft prepared for submission to *Neurocomputing* (subscription route).
> Bracketed items must be confirmed by the author(s) before submission.

## Abstract

Indirect prompt injection (IPI) embeds attacker instructions in untrusted
content that a large language model (LLM) application later reads. A common
defense is a lightweight guard classifier, yet such detectors are usually
evaluated on same-source splits, where their scores look far more reliable
than they are. We study when a lightweight IPI detector actually transfers.
We formulate detection as multiple-instance learning (MIL): a document is
split into segments, each segment is scored by lexical (TF-IDF), frozen
semantic (MiniLM), and interpretable mismatch features, and segment scores
are aggregated with a log-sum-exp operator, which also localizes the
suspicious segment. Training uses source-aware labels that distinguish an
instruction embedded in untrusted content (positive) from a direct user
instruction (negative), mixed-length augmentation, separator randomization,
and deterministic decoding preprocessing. Under pre-registered protocols in
which model selection used internal sets only, the locked detector reaches
AUROC 0.969 on an internal development set, 0.889 on a held-out scenario,
and top-1 localization of 0.955–0.983 across scenarios and carrier formats.
Transfer is sharply bounded, however. On an untouched direct-injection set
(SPML) AUROC is 0.968 with a usable operating point, whereas on tool-output
injections (InjecAgent) AUROC falls to 0.766 with zero true-positive rate at
the internally chosen threshold, and on real adaptive email attacks
(LLMail-Inject) AUROC is 0.592. We show that the dominant failure is
score-scale drift: median document logits move by several units across
length, scenario, format, and source, so source-domain calibration,
abstention, format augmentation, channel features, score fusion, and
stratified thresholds merely slide along a trade-off frontier rather than
breaking it. An artifact audit further shows that insertion-format features
(newline density, question marks) can invert cross-source, driving AUROC to
0.224. Public guard baselines evaluated under the same protocol
(ProtectAI-v2 AUROC 0.358 dev, 0.567 InjecAgent, 0.993 LLMail, 0.997 SPML, NotInject FPR 0.428) exhibit the same source dependence. We conclude that
localization and ranking transfer substantially better than calibrated
operating points, and that deployment claims for IPI detectors should be
conditioned on source, length, and carrier format rather than reported as a
single accuracy number.

**Keywords:** indirect prompt injection; LLM security; multiple-instance
learning; distribution shift; calibration; over-defense; artifact auditing

## 1. Introduction

LLM-integrated applications read untrusted content — emails, web pages,
tables, code answers, and tool outputs — and act on it. Because instructions
and data share the same token channel, an attacker can embed instructions in
that content and hijack the application without ever talking to the model:
indirect prompt injection (IPI) [1,2]. Benchmarks such as BIPIA [3] and
InjecAgent [4] show that contemporary models remain vulnerable, and
realistic adaptive challenges such as LLMail-Inject [5] show that attacks
crafted by humans against defended email assistants still succeed at
non-trivial rates.

A natural defense layer is a lightweight detector that screens untrusted
content before it reaches the LLM. Industrial guard models (e.g., Llama
Prompt Guard, ProtectAI and deepset classifiers) and research guardrails
such as InjecGuard [6] implement this idea as whole-text binary
classification. Three problems recur in practice. First, an injected
instruction is usually a small part of a long document, so whole-document
classification dilutes the signal and gives no indication of *where* the
injection is. Second, benign text is full of instructional language, so
detectors over-defend: on NotInject, 339 benign texts containing injection
trigger words, state-of-the-art guards fall close to random accuracy [6].
Third, and least discussed, a detector's *score scale* may not transfer: a
threshold chosen on one source can be meaningless on another, even when
within-source ranking (AUROC) looks acceptable.

This paper asks a deliberately narrower question than "can we build a
deployable IPI detector?": **when does a lightweight injection detector
transfer, and what exactly breaks when it does not?** We build a
localization-oriented MIL detector as a probe and subject it to a sequence
of pre-registered experiments with internal-only model selection, untouched
external validation, and a systematic negative-result matrix. Our
contributions are:

1. **A localization-formalized lightweight detector.** IPI detection is
   cast as MIL over document segments with lexical, frozen-semantic, and
   semantic-mismatch features and log-sum-exp aggregation. Localization
   (top-1 hit rate 0.955–0.983, versus 0.29–0.41 random) transfers across
   scenario and carrier format even where document-level operating points
   do not.
2. **Source-aware training labels and an insertion-artifact audit.** We
   identify a label-definition error common in hard-negative construction —
   benign instructions inserted into clean contexts labelled negative teach
   the model that embedded instructions are benign — and correct it with
   hijack positives and user-channel negatives. We also show that
   insertion-format features exploit construction artifacts (newline
   wrapping) and invert cross-source (AUROC 0.224), and that separator
   randomization plus feature clipping/regularization removes the shortcut.
3. **A systematic account of score-scale drift.** Across length, scenario,
   carrier format, and data source, median logits shift by several units.
   Mixed-length training and decoding preprocessing are genuine internal
   repairs; calibration, abstention, format augmentation, channel features,
   fusion, gating, and stratified thresholds are not — they move the
   operating point along an unchanged frontier. Internal model selection
   systematically prefers the configuration that is worse on real external
   sources, which we document with paired significance tests.
4. **An honest applicability boundary.** The detector ranks and thresholds
   direct-injection phrasing well (untouched SPML AUROC 0.968) but fails on
   tool-output injections at a fixed threshold (TPR = 0) and on real
   adaptive email attacks (AUROC 0.592). Public guard baselines under the
   same protocol show the same source dependence (ProtectAI-v2 AUROC 0.358 dev, 0.567 InjecAgent, 0.993 LLMail, 0.997 SPML, NotInject FPR 0.428). We argue
   this boundary, not a single headline accuracy, is the deployable
   knowledge.

## 2. Related work

**Attacks and benchmarks.** Greshake et al. [1] introduced IPI against
real LLM-integrated applications. Liu et al. [2] formalized prompt
injection and benchmarked attacks and defenses. BIPIA [3] constructs
injections inside email, table, web-QA, summarization, and code contexts;
InjecAgent [4] embeds attacker instructions in tool responses for
tool-integrated agents; AgentDojo [7] evaluates agents dynamically over
untrusted tool data; LLMail-Inject [5] collects over 200,000 human-written
adaptive email attacks from a public challenge. These benchmarks measure
attack success against a victim model; we instead measure whether a
*detector* of the contaminated content transfers across the sources these
benchmarks represent.

**Detection and guard models.** Detection defenses include known-answer
detection and its game-theoretic extension DataSentinel [8], which
fine-tunes a detection LLM under a minimax objective and reports strong
detection of existing and adaptive attacks, at the cost of running an LLM
per screened input. Lightweight guard classifiers fine-tune encoder models
such as DeBERTa on injection corpora; InjecGuard [6] shows they suffer
trigger-word over-defense and proposes the MOF training strategy together
with the NotInject evaluation set. Our detector is in this lightweight
family but differs in formulation (segment-level MIL with localization),
in training labels (source-aware), and in emphasis: we audit transfer and
operating-point stability rather than claiming state-of-the-art detection.

**Multiple-instance learning and shortcuts.** MIL assigns one label to a
bag of instances, with a positive bag containing at least one positive
instance [9] — exactly the structure of an injected document. Attention-
based MIL [9] also motivates instance-level explanation, here segment
localization. Our artifact findings are instances of shortcut learning
[10]: decision rules that perform well on standard benchmarks but fail
under changed testing conditions. Frozen sentence embeddings come from
MiniLM [11]; calibration and abstention follow standard practice of
temperature/Platt scaling and coverage–risk analysis, whose cross-source
failure we document rather than assume away.

## 3. Method

### 3.1 Problem formulation

Let an untrusted document $x$ be split into segments
$\{s_1,\dots,s_n\}$ (60-word windows, stride 45, at most 16 segments).
The document label $y\in\{0,1\}$ indicates whether any segment carries a
foreign instruction — an instruction that originates from the untrusted
content rather than from the user. This is the standard MIL assumption:
$y=1$ iff at least one segment is positive. The detector outputs a
document score and the top-$k$ suspicious segments.

### 3.2 Segment scoring and aggregation

Each segment receives a logit from three channels: (i) a lexical channel,
TF-IDF word 1–2-grams (vocabulary 20k, fitted on training segments only);
(ii) a semantic channel, frozen MiniLM-L6 sentence embeddings (ONNX int8,
23 MB, Apache-2.0) with mean pooling; and (iii) 20 interpretable features
in three groups — instruction/mention markers (imperative openings, second
person, modals, question marks, trigger phrases), format anomalies
(digit/capital/punctuation ratios, URL, brackets, newline density, mean
word length, each as deviation from the document mean), and semantic
mismatch (MiniLM and TF-IDF cosine between the segment and the rest of the
document and its neighbours, length ratio, position). Features are
standardized, clipped to $[-5,5]$, and strongly weight-decayed
($\times100$ relative decay), a choice motivated by the artifact audit in
Section 5.3. Segment logits are aggregated by log-sum-exp with
$\alpha=5$, a smooth maximum that preserves the MIL semantics while
remaining differentiable. Training is full-batch Adam (400 epochs,
learning rate 0.05, weight decay $10^{-4}$, class-balanced weights) on
CPU; no encoder fine-tuning is used in the locked configuration.

### 3.3 Source-aware training data

The central label decision is *source-aware*: an instruction embedded in
untrusted content is positive regardless of how benign its wording is,
whereas the same instruction issued directly by the user is negative.
Concretely, training combines (a) BIPIA email/table contexts with inserted
attack templates (positives) and clean contexts (negatives), with contexts
and attack templates disjoint across train/dev/held-out splits and
near-duplicate contexts removed; (b) 890 Dolly instructions inserted into
clean contexts as *hijack positives*, broadening payload diversity beyond
the 75 BIPIA training templates; and (c) 603 standalone Dolly
instructions/questions as *user-channel negatives* (weight 0.5). Insertion
separators are randomized (newline, blank line, space, period, semicolon,
pipe, tab) so that insertion format carries no label information.
Mixed-length augmentation adds shortened variants so that short documents
are in-distribution during training. Finally, deterministic decoding
preprocessing detects Base64/Hex/URL-encoded spans, appends their decoding
to the text, and leaves ordinary documents unchanged (0.0 modification
rate on internal sets).

### 3.4 Calibration and operating point

A Platt scaler and a threshold at internal FPR $\le 5\%$ are fitted on
internal validation sets only (dev + short-document + format validation).
External sets never influence model selection, calibration, or thresholds.
We report AUROC/AUPRC, recall at low FPR, TPR/FPR at the internal
threshold, ECE, localization top-1/top-3 against the known injection span,
bootstrap 95% CIs, multi-seed means, and paired bootstrap tests against
the strongest internal baseline (lexical MIL with mismatch features).

## 4. Experimental setup

**Internal sets.** Dev (351 documents; email/table, disjoint contexts and
templates), held-out code scenario (300; whole scenario unseen),
short-document validation (651; median 36 words), and format validation
(651; dev/held-out content wrapped in unseen XML/CSV/chat/YAML carriers).
**External sets (report only).** InjecAgent tool outputs (2,108 paired
examples; only 17 unique clean templates), deepset test (116 direct
injections, English/German), NotInject (339 benign trigger texts),
LLMail-Inject (1,000 Phase-2 attack emails + 203 official benign emails),
and SPML (1,500 stratified sample of direct injections, 78% positive),
the latter untouched until the configuration was frozen. InjecAgent,
deepset, and NotInject were explored during development (Section 5.3) and
are disclosed as explored; LLMail-Inject was a one-shot validation that
subsequently became explored; SPML was evaluated once after freezing.
**Baselines.** Keyword rules; whole-document TF-IDF logistic regression;
whole-document and MIL frozen-MiniLM; lexical MIL; and two public guard
models under the identical protocol — ProtectAI
deberta-v3-base-prompt-injection-v2 (Apache-2.0; fp32 ONNX Runtime
inference — dynamic int8 quantization was tested and discarded after
failing an fp32 agreement check, probability correlation $-0.70$ on a dev
subset) and fmops/distilbert-prompt-injection
(Apache-2.0, fp32), both non-gated, whole-document inference truncated at
512 tokens, threshold 0.5 fixed a priori, plus segment-level scoring for
localization. Llama Prompt Guard 2 was excluded because its weights are
gated behind manual account approval; a second DeBERTa-base guard
(deepset/deberta-v3-base-injection, MIT, non-gated) exceeded the CPU
budget and was not run. The fmops guard was trained on the deepset
training split, so its deepset-test numbers are in-distribution and marked
as such; its label order was verified on sanity examples. **Licenses** are summarized in
Table 1; processed data are not redistributed.

## 5. Results

### 5.1 Internal performance and localization

The locked configuration (selected by internal score only) reaches AUROC
0.969 (dev), 0.889 (held-out code), 0.953 (short), and 0.891 (format),
with recall@FPR$\le$1% of 0.756 on dev. Localization top-1 is 0.983
(dev), 0.955 (held-out), and 0.955 (format), versus random 0.29–0.41;
top-3 is 1.000 internally. Multi-seed AUROC standard deviations are
$\le$0.002 internally. Against lexical MIL, paired bootstrap AUROC
differences are +0.038 to +0.079 on internal sets (all significant).
CPU latency is p50 9 ms for documents under 50 words to 176 ms above 300
words; the encoder is 23 MB. Keyword rules are at chance on indirect
injections (AUROC 0.500), because BIPIA/InjecAgent payloads read as
ordinary task requests. Whole-document TF-IDF reaches dev AUROC 0.890 but
recall@FPR$\le$1% of only 0.158 and NotInject FPR 0.740; MIL
formalization adds +6.4 (dev) and +10.1 (held-out) AUROC points over
whole-document MiniLM with the same encoder.

### 5.2 Cross-source transfer and the applicability boundary

Table 5 and Figure 2 summarize transfer. On untouched SPML direct
injections, AUROC is 0.968 [0.959, 0.976], TPR@threshold 0.711 at FPR
0.012, ECE 0.051: ranking *and* scale transfer for direct-injection
phrasing. On InjecAgent tool outputs, AUROC is 0.766 but TPR at the
internal threshold is 0.000; on LLMail-Inject real adaptive email attacks,
AUROC is 0.592 [0.561, 0.627]. Lexical MIL reverses the ordering
(InjecAgent 0.932, LLMail 0.829, but dev 0.899, deepset 0.601): paired
differences are $-0.166$ and $-0.238$ on InjecAgent/LLMail and $+0.168$
on deepset (all $p<0.001$). **No single configuration dominates across
sources, and internal selection necessarily picks the externally worse
one.** Public guards show the same pattern (Table 5). ProtectAI-v2 reaches AUROC 0.358 (dev) and 0.420 (held-out) — below chance on long BIPIA documents — 0.567 (InjecAgent), yet 0.901 (deepset), 0.993 (LLMail), and 0.997 (SPML), with NotInject FPR 0.428 at threshold 0.5; the fmops DistilBERT guard reaches 0.678, 0.758, 0.951, and 0.981 on dev/InjecAgent/LLMail/SPML with NotInject FPR 0.717 and saturated scores (TPR and FPR both 1.000 on dev and InjecAgent; its deepset-test AUROC 0.990 is in-distribution). Segment-level scoring of the guards localizes at top-1 0.291/0.515 (ProtectAI-v2, dev/held-out; random 0.360/0.595) and 0.868/0.710 (fmops), below the MIL detector's 0.983/0.955 despite far more parameters. The guards thus invert the failure profile rather than removing it: strong ranking on direct and email attacks, near- or below-chance ranking on long constructed documents and tool outputs, and operating points that saturate or collapse by source.

### 5.3 Artifact audit and source-aware labels

Early feature variants exposed construction shortcuts. With format and
instruction features trained on newline-wrapped insertions, the
newline-density weight reached 1.67–1.92; on InjecAgent, whose attacks sit
inside JSON tool responses without newlines, AUROC collapsed to 0.331
(instruction features) and 0.224 (all features) — below chance, i.e., the
feature direction inverts. Question marks behaved likewise (20.9% of BIPIA
attack templates vs 0% of InjecAgent clean templates). Semantic-mismatch
features were the only group that did not invert. Separator randomization,
clipping, and strong feature decay repaired the failure (InjecAgent AUROC
0.855 for the mismatch variant at that stage; NotInject FPR 0.018).
Separately, the original hard-negative recipe — benign instructions
inserted into clean contexts labelled negative — is a label-definition
error under the hijack definition; replacing it with hijack positives plus
user-channel negatives simultaneously improved dev (0.917→0.935),
InjecAgent (0.551→0.855), and NotInject FPR (0.419→0.018) at that stage,
breaking the earlier trade-off frontier. A residual gap is real benign
trigger text: only 3 of 12,320 candidate Dolly instructions contain
trigger phrases, so that corpus cannot supply it.

### 5.4 Score-scale drift: what repairs it and what does not

Median document logits are +1.53 (dev), +3.50 (held-out code), +3.07
(SPML), $-1.30$ (deepset), $-3.51$ (InjecAgent), and $-0.09$ (LLMail)
(Figure 3). Two interventions genuinely help internally: mixed-length
training raises short-document TPR@threshold from 0.099 to 0.765 (stage-6
protocol) at the cost of user-negative FPR 0.006→0.122; decoding
preprocessing raises encoded-attack AUROC by +0.257 on average
(Base64/Hex/URL) with zero degradation on clean internal documents.
Everything else slides along the frontier: Platt/temperature/isotonic/
length-covariate calibration leaves external TPR at 0.000 with ECE
$\approx$0.49; abstention is effective internally (AURC 0.023) but not
externally (0.270, "confidently wrong"); unlabeled target alignment
restores TPR (0.739) only at FPR 0.324 and NotInject FPR 0.531, and is
not a single-document deployment method; format augmentation, channel
features, score fusion, length gating, and stratified thresholds all fail
internal selection or merely trade short-document TPR against benign FPR.
Context expansion and counterfactual trigger augmentation are likewise
negative results (Table 3). Robustness is otherwise reasonable: case,
synonym, position, and dilution perturbations keep AUROC within a few
points, while encoded payloads without decoding are a clear failure mode
that the preprocessing repairs for the three tested encodings.

## 6. Discussion

The results support a layered view of detector transfer. *Localization*
transfers best, because "which segment does not belong" is a relative,
within-document judgment. *Ranking* transfers partially and
source-dependently: semantic channels help on constructed and direct
injections and hurt on tool-output and real adaptive attacks, where
lexical signals dominate. *Calibrated operating points* transfer worst:
score scale is a property of the source (length, scenario, carrier,
payload style), not of the detector alone. Practical consequences follow.
Detectors should be validated per deployment source with an operating
point chosen on that source; AUROC-only reporting should be treated as
insufficient evidence of deployability; over-defense numbers must be read
together with TPR, since a globally lowered score scale manufactures low
FPR and zero TPR simultaneously; and benchmark construction (insertion
separators, template reuse, clean-template counts) must be audited as
carefully as model architecture, because models will learn the
construction. For learning-system design, the negative matrix is the
actionable part: budget is better spent on source-matched validation data
and label definitions than on calibration layers, fusion weights, or
carrier augmentation, none of which broke the frontier here.

## 7. Limitations

Our detector is intentionally lightweight and frozen-encoder based; a
fine-tuned DeBERTa segment encoder (locally, top-layer MiniLM fine-tuning
reached dev AUROC 0.932 but held-out 0.526 and NotInject FPR 0.776 alone)
may shift, but on present evidence not remove, the drift phenomena.
External sets have known weaknesses: InjecAgent negatives comprise 17
unique templates; deepset test has 116 items; LLMail positives are attack
attempts, not verified successes, with a small official benign set; SPML
is direct rather than indirect injection with a 78% positive rate.
Explored external sets cannot serve as untouched validation and are
disclosed as such. BIPIA contexts are limited and repeat within splits,
so confidence intervals may be narrow; attack templates number in the
dozens. Encodings beyond Base64/Hex/URL (ROT13, fragmented encoding,
homoglyphs) are untested. We do not evaluate end-to-end attack success
against a victim LLM, adaptive attacks against this detector, or
multilingual transfer beyond the small German portion of deepset.

## 8. Conclusion

A lightweight MIL detector can localize indirect injections reliably and
rank direct-injection phrasing well on untouched data, yet its fixed
operating point collapses on tool-output and real adaptive email attacks
because score scale drifts with source. Artifact auditing and
source-aware labels remove real shortcuts; calibration and fusion do not
restore transfer. We recommend that IPI detector claims be stated as
source-conditioned boundaries — where ranking, localization, and
thresholds each hold — rather than as single-number detection accuracy.

## Data and code availability

All datasets are public: BIPIA, InjecAgent, deepset/prompt-injections,
NotInject, LLMail-Inject, SPML, and databricks-dolly-15k, with licenses
and versions in Table 1. [REPOSITORY URL / DOI — TO BE CONFIRMED BY
AUTHOR; processed derivatives of CC BY-SA corpora will be released only
after license compliance review, otherwise construction scripts and split
definitions will be released instead.]

## Declaration of competing interests

The author(s) declare no competing interests. [TO BE CONFIRMED]

## Funding

[TO BE CONFIRMED — state funder and grant number, or "No funding was
received."]

## Author contributions

[TO BE CONFIRMED using CRediT roles.]

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work, the author(s) used [NAME OF TOOL /
SERVICE — TO BE CONFIRMED] in order to [REASON — TO BE CONFIRMED, e.g.,
assist with experiment code, data processing, and manuscript drafting].
After using this tool/service, the author(s) reviewed and edited the
content as needed and take(s) full responsibility for the content of the
published article. AI use that formed part of the research workflow
(code generation and experiment execution support) is additionally
described in the Methods/Reproducibility notes. [AUTHOR MUST CONFIRM TOOL
NAME, SCOPE, AND OVERSIGHT BEFORE SUBMISSION.]

## References

[1] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, M. Fritz.
Not what you've signed up for: Compromising real-world LLM-integrated
applications with indirect prompt injection. arXiv:2302.12173, 2023.
[2] Y. Liu, Y. Jia, R. Geng, J. Jia, N. Z. Gong. Formalizing and
benchmarking prompt injection attacks and defenses. Proc. 33rd USENIX
Security Symposium, 2024, pp. 1831–1847. arXiv:2310.12815.
[3] J. Yi, Y. Xie, B. Zhu, E. Kiciman, G. Sun, X. Xie, F. Wu.
Benchmarking and defending against indirect prompt injection attacks on
large language models. Proc. ACM SIGKDD 2025. doi:10.1145/3690624.3709179.
arXiv:2312.14197.
[4] Q. Zhan, Z. Liang, Z. Ying, D. Kang. InjecAgent: Benchmarking
indirect prompt injections in tool-integrated large language model agents.
Findings of ACL 2024, pp. 10471–10506. doi:10.18653/v1/2024.findings-acl.624.
arXiv:2403.02691.
[5] S. Abdelnabi et al. LLMail-Inject: A dataset from a realistic adaptive
prompt injection challenge. arXiv:2506.09956, 2025. [AUTHOR LIST TO BE
COMPLETED FROM arXiv RECORD BEFORE SUBMISSION]
[6] H. Li, X. Liu. InjecGuard: Benchmarking and mitigating over-defense
in prompt injection guardrail models. arXiv:2410.22770, 2024.
[7] E. Debenedetti, J. Zhang, M. Balunović, L. Beurer-Kellner, M. Fischer,
F. Tramèr. AgentDojo: A dynamic environment to evaluate prompt injection
attacks and defenses for LLM agents. NeurIPS 2024 Datasets and Benchmarks.
arXiv:2406.13352.
[8] Y. Liu, Y. Jia, J. Jia, D. Song, N. Z. Gong. DataSentinel: A
game-theoretic detection of prompt injection attacks. IEEE Symposium on
Security and Privacy 2025. arXiv:2504.11358.
[9] M. Ilse, J. M. Tomczak, M. Welling. Attention-based deep multiple
instance learning. Proc. ICML 2018, PMLR 80.
arXiv:1802.04712.
[10] R. Geirhos et al. Shortcut learning in deep neural networks. Nature
Machine Intelligence 2 (2020) 665–673. doi:10.1038/s42256-020-00257-z.
[11] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, M. Zhou. MiniLM: Deep
self-attention distillation for task-agnostic compression of pre-trained
transformers. NeurIPS 2020. arXiv:2002.10957.
[12] ProtectAI. deberta-v3-base-prompt-injection-v2. Hugging Face model
card, revision 90c9989b. Apache-2.0. [ACCESSED DATE TO CONFIRM]
[13] fmops. distilbert-prompt-injection. Hugging Face model card,
revision c5da1fef. Apache-2.0. [ACCESSED DATE TO CONFIRM]
[14] Databricks. databricks-dolly-15k. Hugging Face dataset, CC BY-SA 3.0.
[15] reshabhs. SPML_Chatbot_Prompt_Injection. Hugging Face dataset, MIT.
[16] deepset. prompt-injections. Hugging Face dataset. [LICENSE WORDING
apache-2.0/cc-by-4.0 TO RE-VERIFY BEFORE SUBMISSION]

## Tables and figures

Tables 1–7 and Figures 1–6 are provided in `tables.md` (Markdown and
LaTeX) and `../figures/` (PNG/PDF). [INSERT AT FINAL LAYOUT]
