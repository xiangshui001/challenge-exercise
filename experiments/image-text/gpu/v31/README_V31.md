# GPU-V3.1 — Frozen checkpoint localization, not V4 training

Copy this directory to a separate location on the same server as the original V3 runs. `core.py` and `train.py` are unchanged copies of the original attachment. No training, tuning, checkpoint selection, or changes to V1/V2/V3. `diagnose.py` uses the original V3 `Corpus` and checks the original freeze manifest on its original absolute paths, including the original source files. It also checks the loaded V3 training arguments and reproduces each saved validation/test per-query correctness result at 1/2/4/8 rounds when available. If any check fails, stop and report, do not bypass it. Large caches were not covered by the original freeze; compare the new SHA256 against the V3 execution records. This is an already-exposed regression split, not a fresh evaluation.

## Commands

Set paths to actual server directories (do not assume the example names):

```bash
cd /path/to/gpu_v3
export CUDA_VISIBLE_DEVICES=2 # use assigned GPU
export OMP_NUM_THREADS=4
export V1_ROOT=/actual/v1
export V2_ROOT=/actual/v2
export RUN_2109=/actual/v3/run_v3_seed2109
export RUN_2110=/actual/v3/run_v3_seed2110
python test_diagnostic.py
python smoke_diagnostic.py
python diagnose.py --v1 "$V1_ROOT" --v2 "$V2_ROOT" --run "$RUN_2109" --seed 2109 --out "$PWD/diagnosis_2109"
python diagnose.py --v1 "$V1_ROOT" --v2 "$V2_ROOT" --run "$RUN_2110" --seed 2110 --out "$PWD/diagnosis_2110"
```

Use same crop representation and batch size 8 as V3. Output path must not exist. Synthetic smoke is not a model result. No test-informed modifications are allowed. No new data downloads. Return metrics.json, val_rows.json, test_rows.json, execution.json from both runs, test log and actual commands; preserve old results. Hash large caches against recorded V3 digests before interpreting.

## Diagnostic 1/2: evidence factorial, first round only

- Clean learned entity + learned relation: original V3, no revision.
- Oracle entity: uniform probability over all exact text name/explicit-color compatible valid candidates, zero elsewhere. Does not reveal target instance; retains ambiguity. Uses unchanged learned relation factors. Exact label/attribute compatibility is an annotation-based intervention, not real visual detection. Also report the expected accuracy of uniform random selection over compatible legal full tuples, and number of queries with unique compatible assignment. Uniform oracle discards learned confidence among compatible nodes; not guaranteed to improve every case.
- Oracle relation: use all annotated edges of the given predicate in the image, not just the target edge. Positive edge logits +20, other edges -infinity. **Closed annotation world** intervention; absent edges are excluded only to diagnose compatibility with benchmark labels, not asserted false in real images. Retains learned entity evidence. It is an optimistic, label-informed diagnostic, not a real-world score or independent task.
- Both oracles: must yield 100% on the positive annotation-localization queries, or stop for index/label/solver audit. Exact JOIN already enumerates all legal two-/three-entity tuples; neither oracle tests open-world truth calibration.

Report singles, chains, repeated lexical candidates, held combinations separately. Do not call differences additive causal contributions: entity and relation interact. Compare relative to the lexical-random reference, not just clean accuracy.

## Diagnostic 3: persistent misleading relation evidence

Restrict to cases with clean round-1 correct and at least one wrong *lexically compatible* assignment. Choose the highest scoring wrong compatible full assignment using gold only for selecting the challenge (never used by the forward pass). For every edge where selected wrong assignment differs from clean MAP, add +s to wrong edge logit and -s to clean MAP edge logit, for s in {2,4,8}. This perturbation is retained in the base relation factor AND input to GRU in every round. The visual patch tokens and other evidence are unchanged; no clean base score is restored by the diagnostic. This tests robustness to score corruption, not natural visual noise. Alternative may share edges with valid assignments; report actual initial flips, not just attempts. Evaluate 1/2/4/8 rounds with identical frozen parameters. Static repeat has zero repair by definition; clean natural repair/regression is also reported. Count repaired cases among actual flips only, and regressions among eligible unflipped cases, keep denominators. Different strengths may create different subsets; no cross-strength monotonicity claim. Small or empty subsets are inconclusive. This does not measure counterfactual causal benefit of new raw image information: V3 rereads fixed tokens.

## Interpretation

A large entity-oracle gain localizes a limitation to entity compatibility under this intervention; relation-oracle gain implicates predicate evidence. Both high but either alone low suggests interaction. Both-oracle failure is an implementation/data inconsistency. Poor corruption repair at nontrivial denominators motivates independent REVISE training with misleading priors; do not train V4 automatically. If baseline reproduction fails, return that mismatch first. No automatic performance gate, no threshold tuning. Report both seeds individually and distinguish the two previously inspected data splits.
