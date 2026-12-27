> 这里保留原实验记录。公开版所含输入和可直接运行的检查见[归档说明](../../README.md#复核)。

# GPU-V3 — controlled repair of GPU-V2

## Scope / status
New independent implementation, not a patch to historical V2. CPU unit tests and end-to-end synthetic-cache driver smoke passed. No CUDA in the development environment; no real-image performance claim. V1/V2 test has already been inspected: V3 scores on that split are regression scores, not fresh independent confirmation. Preserve V1/V2 code, caches, checkpoints and manifests. Do not upload raw images or private weights. No GitHub changes made here.

This pilot implements one directed relation or a two-edge path with three distinct entities (as in V2). It does not yet implement arbitrary nested structure nodes, general event-slot generation, or end-to-end detection. Oracle candidate boxes and query predicate/name/attribute are provided, not gold indices. No original NLP checkpoint is loaded.

## Mathematics
- MATCH: multi-positive conditional entity retrieval for the query's name/color; reuse native crop cosine plus a learned residual. No global 974-way accuracy gate. Annotation-equivalence is limited to exact labels and explicit color annotations.
- BIND: `u[k,i]` unary scores, joint valid assignment prior `softmax(sum_k u[k,z_k])`, conditional on valid distinct candidates. Relation logits `r_e(i,j)` are separate from unary evidence. `log_joint=log_prior+sum_e logsigmoid(r_e)`. JOIN enumerates exact shared-variable assignments for two edges; each unary appears once. No role collisions for this task.
- Truth: `P=sum_z exp(log_joint(z))`, a normalized mixture under a single latent referent assignment and conditional-independence assumption for edge likelihoods. This is NOT exact existential probability over all possible scene events, nor a general open-world absence detector; it is conditional on the candidate set. Optimize conditional multi-positive localization plus explicit truth BCE. Calibrated negatives only for clear box-projection spatial contradictions. Action truth is not validated/calibrated by this protocol; do not claim it is.
- READ: two overlapping views of frozen patch evidence (union ROI, padded context ROI), differentiable attention; not independent observations and not fresh image encoder calls.
- REVISE: train shared GRU + residual head for 2–4 rounds; global joint posterior determines each edge's marginal context, all valid hypotheses can recover. Fixed anchor avoids repeatedly adding the same static factor. This is a candidate learned computation mechanism, not the original NLP Thinking weights, and no guarantee of monotonic improvement. Depth 1 is identical to OFF; depth 8 extrapolates. Revision weights are frozen until READ is trained and then updated in a dedicated phase; no REVISE-before-training gate.

## Server command
Use an environment compatible with V2 (PyTorch 2.8 was used there). V1 root must contain `data/{train,val,test}.json`, `data/{train,val,test}_features.pt`, `data/ontology.json`, `data/vocabulary.pt`. V2 root must contain `cache/{train,val,test}.pt` (large tensor caches omitted from uploaded archive). V1 and V2 paths are server run directories, not just public code folders. Copy this directory separately; never overwrite old results.

```bash
cd /path/to/gpu_v3
export CUDA_VISIBLE_DEVICES=0 # use your actually assigned GPU number
export OMP_NUM_THREADS=4
export V1_ROOT=/root/gpu-v1-20261209 # verify actual path
export V2_ROOT=/root/gpu-v2-20261209 # verify actual path
export V3_RUN="$PWD/run_v3_seed2109"
python test_core.py
python smoke_driver.py
python train.py train --v1 "$V1_ROOT" --v2 "$V2_ROOT" --out "$V3_RUN"
python train.py test --v1 "$V1_ROOT" --v2 "$V2_ROOT" --out "$V3_RUN"
```

Defaults: crop features, FP32 adapter computation, batch 8, MATCH 1200/BIND 1800/READ 1200/REVISE 1800 steps, validation each 300. Adjust memory/batch before formal training; `--out` must be new. Do not use test outcomes to modify parameters. Run seed 2110 independently if budget allows, with new output path and identical options for train/test. No auto external What'sUp or SugarCrepe evaluation in this version: focus on correct primitives first. The driver can be run without Codex; if asking Codex to execute, do not let it alter equations, loss, labels, or evaluation. Report blockers rather than silently replacing data.

## Required results
Return training.json, curve.jsonl, validation_metrics.json, freeze.json, metrics.json, per-query val/test records and checkpoints; record GPU model, peak VRAM and wall time externally (e.g. `nvidia-smi` + shell timing). `training.json` records actual changed revision parameters. Examine MATCH validation, BIND/READ/REVISE checkpoint scores and same-weight 1/2/4/8 comparison, repairs AND regressions, duplicate lexical instances, held pairs, and strict geometry positive/negative pair accuracy. Geometry supervision derived solely from oracle boxes is separately reported, not proof of visual recognition. 0.5 threshold is fixed, not fitted to test. No arbitrary global top-1 gate. If primitives are poor or revision fails to help, report the negative result; do not interpret it as proof against all Thinking architectures. Stage validation is observational rather than an automatic stopping gate; all stages train to permit a genuine revision test. Geometry examples may share an image within split; never treat them as independent image-level samples.

`manifest_audit.json` was generated from the uploaded V2 manifests without tensor features. The geometry pairs were deliberately constructed from separated boxes and all exact-name/color compatible assignments; ambiguous cases excluded. Real GQA annotations are incomplete; missing labels/relations are not exhaustive truth. The original held pairs are excluded from train/val chains. Test cache is accessed only after training freeze; file digests cover source, checkpoints, manifests and vocabulary but not full large feature caches, which are assumed trusted and checked for row ID alignment. Test previously exposed to V1/V2, not a blinded final set.

`test_log.txt` and `smoke_log.txt` record CPU checks. Smoke metrics are random synthetic fixture values and must not be reported as model performance.
