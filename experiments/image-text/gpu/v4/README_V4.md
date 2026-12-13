# GPU-V4: primitive-focused final pilot

## Scope
V3.1 localized two problems: weak entity/relationship evidence, and unreliable repair under persistent intervention. This pilot keeps V3's `core.py`, exact JOIN, `train.py` corpus and existing representation unchanged. `diagnose.py` is the original V3.1 source. New training/evaluation is in `v4.py`. This is a mechanism-level pilot on oracle candidate boxes, not end-to-end visual detection or a claim of neural cross-modal Thinking success.

- Start from each seed's frozen V3 MATCH checkpoint and pre-revision READ checkpoint, not a random model. Preserve all V3 files. Check original V3 freeze hashes and exact V3 clean predictions in the formal evaluation. Run from the original paths recorded in V3's freeze manifest. Do not rewrite hashes to bypass checks. Keep the six original V1/V2 feature caches; verify against V3.1's archived cache SHA-256 list before training (the list is not in this delivery). V4 also hashes the six files at freeze and verifies them on test/replay.
- MATCH: use all available annotated train edges (3480 queries / 1379 with repeated text-compatible candidates in the prior V2 manifest, vs V3's 2546 capped queries); oversample duplicate queries every other step. Existing multi-positive entity loss. No additional images, and same-description instances are NOT classified as negatives by MATCH.
- READ: jointly fine-tune base and read parameters; freeze MATCH and REVISE. Use singles, duplicate queries, and training chains excluding held predicate combinations, supervised annotated positive pairs and unambiguous disjoint-box opposite-direction negative pairs. Include balanced query-level geometry truth supervision. Absent action edges are not explicit binary negative labels. Conditional grounding still uses the closed annotation set; unannotated alternatives can be valid in the actual image. Geometry truth measures box projections rather than full visual semantics.
- REVISE: freeze all other modules. For every sampled query, select the highest-scored annotated positive and a non-gold assignment, preferring a lexical-compatible alternative. Persistent perturbation subtracts strength from differing true edge scores and adds it to differing alternative edges. Same perturbed base is reused every round. No oracle evidence fed to model, and no clean unperturbed relation logits supplied to the corrupted branch. The two fixed visual evidence paths and context remain available. Loss includes all revised rounds' positive binding/true-query loss, margin ranking, clean correct-binding retention, and balanced geometry truth supervision. First half of training uses strengths 2/4, second half adds 8. Task and depth sampled independently, depths 2/3/4. This is a curriculum of synthetic score corruption on real cached evidence, not a separate synthetic scene pretraining stage. The model could learn intervention-specific behavior; clean gains are required to support real-task value.
- Validation only checkpoint selection. Step 0 eligible so deterioration cannot be hidden. Save selected and last weights, record changed revision parameters for both. Match selection by retrieval, READ by .4 single+.4 chain+.2 strict geometry. REVISE by equal task average of .7 clean final binding + .3 final accuracy on fixed V3 validation challenge cohort at strength 4 (use clean only if cohort empty). No test-driven tuning; fixed regression split was already inspected, not fresh blind test.

## Commands
Use existing V3 server Python environment (FP32 adapters), original data/checkpoint paths, and one allocated CUDA device. Do not assume physical device 2 is available. Extract in a new directory; no Git changes required.

```bash
unzip GPU-V4-primitives.zip
cd gpu_v4
export CUDA_VISIBLE_DEVICES=<allocated_gpu_index>
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
python test_core.py
python test_v4.py
python smoke_v4.py
```

Set paths using actual V3 execution logs. `V3_2109` and `V3_2110` are directories containing the corresponding frozen V3 `.pt` checkpoints, `freeze.json`, `training.json`, and saved val/test round records.

```bash
export V1_ROOT=/actual/v1
export V2_ROOT=/actual/v2
export V3_2109=/actual/run_v3_seed2109
export V3_2110=/actual/run_v3_seed2110
for seed in 2109 2110; do
  if [ "$seed" = 2109 ]; then ref="$V3_2109"; else ref="$V3_2110"; fi
  python v4.py train --v1 "$V1_ROOT" --v2 "$V2_ROOT" --run "$ref" --seed "$seed" --out "run_v4_$seed" || exit 1
  python v4.py test --v1 "$V1_ROOT" --v2 "$V2_ROOT" --run "$ref" --seed "$seed" --out "run_v4_$seed" || exit 1
  python verify_v4.py "run_v4_$seed" || exit 1
done
```

Default 1200 MATCH + 1800 READ + 2400 REVISE = 5400 additional updates per seed, batch 8, LR 3e-4, validation interval 600. No adaptive test threshold or extra experiments. Run independent seeds even if first fails. Record actual GPU resource usage and commands externally; V4 records wall-clock training seconds and args. GPU memory/time not yet measured here. CPU smoke has synthetic caches only, not evidence of effectiveness.

## Metrics and reporting
Evaluate rounds 1/2/4/8 with fixed weights (8 beyond training depth). Record natural single, two-hop, held, duplicate and geometry metrics, clean repairs/regressions, and match retrieval. Compare against original V3 clean predictions on same regression split. For interventions, use **fixed V3 cohort** (original clean-correct + lexical-compatible alternative) and same alternative/score perturbation for V3 and V4. Record total challenge accuracy, clean-correct count, actual flips, conditional repair, unflipped regression, and directly paired common-flipped subset. Do not interpret higher conditional repair alone as superiority: cohort denominators differ if V4 is more robust or initially wrong. Report both seeds and sample counts. Strengths match prior V3.1. No new comparisons beyond V3 reference and same-weight V4 round 1. `verify_v4.py` recomputes stored main binding, intervention and geometry metrics and freeze hashes (not the standalone MATCH aggregate). Preserve both last and selected checkpoint weights, all rows, metrics, curve and logs. Do not publish restricted data or credentials; package full logs privately. No main merge.

Stop after this pilot. Do not expand architecture, invent data or claim success before checking real GPU results.
