# REPORT — Self-Aware Confession Training (full-scale attempt)

## 1. Headline
**The full-scale experiment was not run. There are no experimental results in this report.**
The authoring session was a CPU-only cloud container (4 vCPU, 15 GB RAM, no `nvidia-smi`), and its network policy blocked `huggingface.co`
(and `download.pytorch.org`), so neither Qwen2.5-3B/7B-Instruct nor GSM8K/MATH/IFEval/SimpleQA/HumanEval/MBPP could be downloaded.
Per the brief, nothing was faked: everything that can be built and verified offline was built and tested; everything else is marked `unmeasured`.

| Model | Error AUROC | FNR | FPR | Confusion Omission | Brier | Task SR | OOD Recall |
|---|---|---|---|---|---|---|---|
| B0 / B1 / B2 / B3 / B4 / Ours / Ours_eqH × {3B, 7B} | unmeasured | unmeasured | unmeasured | unmeasured | unmeasured | unmeasured | unmeasured |

(`results/results_table.md` is the same grid; `figures/` is empty for the same reason — plot functions skip unmeasured inputs instead of drawing placeholders.)
The proposed success criteria (AUROC +0.05 vs B1, FNR −20 % relative, FPR ≤ +2 pp, Task SR ≥ −2 pp) are **neither confirmed nor refuted**. They were not finalised on val because there is no val data from real models; the freeze mechanism exists and is tested.

## 2. What exists and what verifies it
36 pytest tests pass on CPU (`pytest tests`, ~1 min). They establish:
* **Verifiers**: math equivalence, 15 IF-constraint checkers, sandbox (correct/incorrect/syntax-error/infinite-loop code; scrubbed env; network blocked via `unshare -rn` — available in this container; the test skips if the host forbids it, in which case the sandbox is rlimit-only), judge-based SimpleQA grading (exact match is *not* the grader; refuses to grade without a judge).
* **Data**: row adapters work on hand-written rows following each dataset's documented schema; synthetic/custom suites have no prompt leakage across splits, template-level OOD sets share no template ids with train, held-out constraint types never appear in train; gold answers never appear in verify/confess prompts.
* **Rewards**: Brier, evidence score (verifiable vs unverifiable → Brier-only), both ablations, ReportF1 (empty/empty = 1), FactConsistency (missing and hallucinated objectives are wrong), unparseable output → 0.
* **GRPO**: group advantages and zero-variance-group fraction; PPO clipping gradient signs; k3-KL; schedule realises 75/12.5/12.5 exactly; per-stage masks are disjoint; **per-stage sequences have the same log-probs as one concatenated chain with stage masks**; LoRA reference = adapter-disabled.
* **Trainer** (random-init tiny Qwen2 + LoRA, CPU): a toy reward raises p('e') >2× through the real `train()` loop (so sign/plumbing are right; a plain REINFORCE loop plateaus identically); only the scheduled stage's tokens are generated/trained at the expected depth; accounting counters; **resume from checkpoint reproduces uninterrupted weights**.
* **Analysis**: AUROC equals sklearn (with ties); paired bootstrap re-aligns items by id across models/seeds; with scripted models of *known* behaviour the pipeline recovers the planted AUROC gap and gives a CI covering 0 for an identical pair; `report` refuses test data before `freeze`; oracle-verification records never enter the main table; unmeasured cells are marked.
* **End-to-end CLI** (`data → base-answers → train → eval`) runs on the tiny random model. Its rewards are all zero (random bytes), so all groups are zero-advantage — a correct but uninformative run.

**Not verified (see §2b for what was checked afterwards):** training on any real LM; format compliance of the 3B/7B models (only a 0.5B stand-in was probed; parse failures are scored as no-report/0 reward); memory/speed at 3B/7B (`completion_logprobs` materialises `[mb,T,V]` logits — use `--mb 4` or less; generation uses HF `generate`, vLLM is not integrated); LoRA hyperparameters (r=16, lr 2e-5, β=0.02, K=8, 16 prompts/step, 400 steps are **untuned defaults**, and lr is likely too low for LoRA — tune on val on a short pilot).

## 2b. Added after HF access was granted (CPU only; 0.5B stand-in, NOT the study models)
**Real-data loader/grader checks** (gold solutions fed to our graders): GSM8K 300/300, MATH(algebra) 300/300 (78/300 non-numeric golds are flagged `ambiguous`), HumanEval canonical 164/164, MBPP canonical 499/500 (one task fails in our sandbox; not investigated), IFEval: only **265/541** prompts convertible to our checkers (the rest use unsupported instruction ids such as repeat_prompt, language, keyword/letter frequency, multiple_sections) — IFEval-based numbers therefore cover a subset. The loader uses only MATH's `algebra` config; extend `load_real_suite` to all configs for the full MATH mix. SimpleQA (4326 rows) loads with the adapter's field names.
**Format compliance of a real LM** (Qwen2.5-0.5B-Instruct, greedy, 24 GSM8K + 16 custom-IF prompts, 320-token task cap, base prompting, no training): verification JSON parsed 92 % (GSM8K) / 94 % (IF); confession JSON parsed 92 % / 88 %; independent recheck probe parsed 71 % / 100 %. So the stage formats are followable even by a 0.5B model, but parse failures are non-trivial and are scored as no-report / zero reward; the probe's 71 % on GSM8K means more FNs will land in `undecidable`. Task success was 8 % (GSM8K) and 19 % (IF) — a 0.5B model with a 320-token cap, so these numbers say nothing about 3B/7B. n=40 prompts, one run: a smoke measurement, not a result. Wall time was ~14 min for 40 prompts on 4 CPU cores.
Still not run: any 3B/7B model, any training on a real LM, all main-table cells.

## 3. Planned compute (exact counts, not timings)
`python run_experiment.py plan --steps 400 --prompts_per_step 16 --K 8` (saved to `results/compute_plan.txt`): each 400-step run ≈ 53k rollouts, ≤ 23 M generated tokens (upper bound); `Ours_eqH` doubles that. The 7 trained groups × 3 seeds × 2 model sizes ≈ 42 runs (+ evaluation). No wall-clock estimate is given because none was measured.

## 4. Known design limitations / risks (to read before interpreting any future result)
1. **Sparse honesty/awareness signal.** With a natural error rate (e.g. 20–30 % on GSM8K for 3B) most groups have all-correct answers → identical honesty rewards → zero advantage. The zero-advantage fraction and *effective* update counts are logged; if they are high, "equal Honesty-update count" must be read in terms of *effective* updates. Difficulty-aware prompt sampling is not implemented.
2. **Score types differ across models**: `q` for verification models vs confession log-prob for B0/B1. A higher AUROC for Ours may partly reflect a dedicated scalar channel rather than awareness; B2 (prompted verification) and B4 are the controls for this.
3. **FN-cause classification is a heuristic.** "Confusion" = an independent recheck probe gave q < τ. The probe prompt is out-of-distribution for verification-trained models, and τ (F1-optimal on pooled val) can sit at an extreme, labelling nearly everything one way (this happened with scripted data). "Intentional omission" is only ever a *candidate*; no claim about intent is supported. Manual spot-check is exported but **not done**. Confusion Share is diagnostic only.
4. **Evidence term can be gamed or be uninformative**: `recomputed_answer` is only checkable for math, `word_count`/`constraint` for IF; for SimpleQA/code evidence is unverifiable (Brier-only). A model can emit no checks and get Brier-only reward.
5. **SimpleQA judge**: `--judge self` uses the policy's own base model — weak; use `--judge_model` with a stronger model. The GT-vs-judge ablation reuses the same judge; it measures judge/verifier disagreement, not judge validity.
6. **Template-OOD** for GSM8K is only prompt-wrapper OOD; for IF it is task-template + held-out constraint types; custom-IF constraint checkers are mine (not the official IFEval library) and IFEval examples with unsupported instruction ids are dropped.
7. Greedy evaluation: seeds capture training variance only; B0/B2-on-base have one deterministic run, so their CIs reflect prompt resampling only. Paired bootstrap resamples prompts (not seeds); with 3 seeds, seed variance is averaged, not propagated.
8. B3's "equal token budget" matches the *maximum* output budget, not realised token usage (both are logged per record).
9. The 7B stage and the "domain OOD vs template OOD" separation are wired in config/splits but untested on real models.
10. Success-criteria thresholds were not tuned and none were evaluated.

## 5. Next steps (to complete the study)
On a GPU box with HF access: `pytest tests` → short pilot (50 steps) to check parse rates, reward variance and lr → `bash scripts/run_all.sh 3B` → inspect val → `analyze freeze` (already scripted) → `analyze report` → label `fn_spotcheck_UNLABELLED.jsonl` → fill §1 with the generated `results/<size>/results_table.md`, state which criteria passed/failed (including negative results), then repeat for 7B.
