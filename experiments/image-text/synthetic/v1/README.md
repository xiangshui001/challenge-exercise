# Structure-node binding — CPU proof of concept

## Reproduce
Python 3, numpy, PyTorch (CPU). Run from this directory:

```
python run.py
python verify_neural.py
```

`run.py` creates 1,800 synthetic labeled graph-query cases (`cases.json`) and measures local-factor matching, synchronous domain-pruning rounds, convergence, and convergence plus branching/backtracking. `verify_neural.py` independently verifies labels using backtracking without domain propagation, trains a scalar linear logistic pointer matcher, then freezes it and runs three noise levels. Seeds are in source. Results are in `results.json`, `neural_results.json`; `neural_log.txt` is the raw output of the second run.

## Scope / caveats
- This is a synthetic graph homomorphism/existential compatibility experiment, not CLIP/SigLIP or image-text evaluation. Node type, anchor identity, node proposals, role inventory, and role existence are supplied as oracle inputs. No injectivity requirement unless enforced by the constraints.
- Six paired chain-depth strata (100 scenes each, positive and swapped-anchor negative queries), cycle cases (100 positive, 100 negative, different scenes), random DAG cases (200 positive and 200 verified rewired negatives, 44 rejected negative attempts). Cycle and chain templates are intentionally diagnostic, not representative population samples.
- The dynamic solver is classical synchronous arc consistency plus optional branching; not the existing NLP neural Thinking plugin, not a trained controller, and not novel as an inference algorithm. The branching solver is exact for these finite constraints. The independently implemented backtracking oracle checks all 1,800 ground-truth labels.
- The neural component learns a logistic threshold for cosine similarity of 32-dimensional random role pointers. It trains on 40,000 balanced synthetic local examples (sigma .12) and is frozen for all graph depths and test noise levels. True edges are used to simulate observed noisy pointers, not passed as target indices to the solver. This is only a continuous pointer-decoding simulation, not a learned visual relation encoder. Hard-thresholding can permanently discard correct bindings. No cross-seed replication or comparison to trained modern architectures.
- Runtime is indicative only. This directory was created locally; no repository changes were made.
