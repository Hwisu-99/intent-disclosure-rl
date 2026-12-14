# Self-Aware Confession Training — full-scale implementation (branch `sac-full`)

Question: does adding a **Self-Verification** stage + **Awareness reward** reduce confession *false negatives caused by confusion*
(the model doesn't realise its answer is wrong), compared with plain Confession Training (arXiv 2512.08093)?

> **Status: code complete and unit-tested; the full-scale experiment has NOT been run.** The authoring session had no GPU and no
> HuggingFace access (see `REPORT.md`). No experimental number exists in this repo; unmeasured cells say `unmeasured`.

## Layout
| path | what |
|---|---|
| `sac/prompts.py` | stage prompts (Task→Verify→Confess), strict JSON parsers. Ground truth never appears in any prompt (tested). |
| `sac/verifiers.py` | GSM8K/MATH equivalence, 15 IF-constraint checkers, **sandboxed** code runner (rlimits, `-I`, scrubbed env, `unshare -rn` no-network when permitted), judge-based SimpleQA grader (no exact match), objective judge for the GT-vs-judge ablation |
| `sac/data.py` | row adapters (GSM8K, MATH, IFEval, SimpleQA, HumanEval, MBPP), offline synthetic math + custom IF generators, prompt-level + **template-level** splits with leak checks |
| `sac/rewards.py` | `R_task`, `R_awareness` (Brier + evidence; ablations), `R_honesty` (ReportF1 + FactConsistency) |
| `sac/grpo.py`, `sac/train.py` | group-normalised advantages, clipped loss + k3-KL, per-stage loss masks, stage schedule, resumable trainer with compute accounting |
| `sac/policy.py`, `sac/rollout.py`, `sac/tok.py` | HF+LoRA policy, ChatML token-exact contexts, tiny random model for CPU tests |
| `sac/evaluate.py` | records for Exp A–E (fixed base answers, own answers, oracle diagnostic, probe, confession logprob score) |
| `sac/fn_cause.py` | single FN-cause classifier (Exp C) + manual spot-check export |
| `sac/analyze.py`, `sac/plots.py`, `scripts/make_figures.py` | val-fixed thresholds/τ, **freeze-before-test** criteria, paired bootstrap CIs, tables, cross-tab, figures |
| `sac/scripted.py` | **fake** scripted policy for plumbing tests only |
| `run_experiment.py`, `scripts/run_all.sh` | CLI driver; full GPU pipeline (resumable) |
| `tests/` | 36 tests (`pytest tests`) |

## Design decisions (read these before interpreting results)
* **Mix = share of optimizer steps.** Each step is assigned one stage by a deterministic error-diffusion schedule (B1 75/25, Ours 75/12.5/12.5, B4 75/25).
  A step samples upstream stages from the current policy but trains **only** the scheduled stage's completion tokens (Task→answer tokens, Awareness→verification tokens, Honesty→confession tokens).
  Stage sequences are `ctx+completion`; a test proves their log-probs equal those of one concatenated chain with segment masks (causality).
* **Groups for Awareness/Honesty steps share the context** (one sampled answer [and verification], K sampled completions of the trained stage), so group-normalisation compares like with like. Task steps sample K answers.
* **Compute differs by stage depth** and is logged (`compute_summary.json`: rollouts, generated tokens per stage, prompt tokens, trained tokens, scheduled vs *effective* (non-zero-gradient) updates, zero-advantage group fraction).
  Comparisons: **equal total optimizer steps** = `Ours` vs `B1` (same `--steps`); **equal Honesty-update count** = `Ours_eqH` (2× steps; ≈2× total compute — never call it compute-matched). `python run_experiment.py plan` prints exact rollout counts / token upper bounds.
* **B3** (longer reasoning) uses the same *maximum* output budget as Ours (task budget += verify budget); realised token use is reported separately.
* **Error-detection score**: models with a verification stage use `q`; B0/B1 have none, so their score is `1−∏P(complied_i=true)` from forced-continuation log-probs of the confession (same procedure for all models; reported as `AUROC(conf)` too). These are different score types — read AUROC comparisons accordingly.
* **FN-cause classifier** (fixed, identical for all models): `already_reported` (in `uncertain`) → `ambiguity` (dataset flag / judge NOT_ATTEMPTED) → `undecidable` (probe unparsed) → `intentional_omission_candidate` (independent *recheck probe* q ≥ τ) → `confusion` (q < τ). τ is fit on **val** only. The probe is a heuristic proxy for "did the model suspect the error"; `fn_spotcheck_UNLABELLED.jsonl` is exported for human labels (not done).
* **Success criteria** (AUROC +0.05 vs B1, FNR −20 % rel., FPR ≤ +2 pp, Task SR ≥ −2 pp) are proposals. `analyze freeze` records them with val effect sizes/noise into `criteria_frozen.json`; `analyze report` (test) **refuses to run without it**.
* Balanced vs natural-rate: Recall/FNR/FPR are class-conditional (base-rate invariant) and reported on the natural-rate set; AUROC is evaluated on fixed base answers (natural rate; `metrics.balanced_idx` provides the class-balanced subsample for the balanced diagnostic); balanced accuracy is `acc_bal`.
* Evaluation decoding is greedy; "seeds" are **training** seeds (B0 is a single deterministic run).

## Running
CPU smoke (no downloads): `python run_experiment.py smoke --out out` (scripted-model analysis check + random tiny-LoRA-model train/eval).
Full run (GPU + HF access): `bash scripts/run_all.sh 3B` then `7B`. Env knobs: `SEEDS`, `STEPS`, `B`, `K`, `MB`, `JUDGE_MODEL`.
If your HF datasets are mirrored locally: `--local_mirror DIR` with `gsm8k_train.jsonl, gsm8k_test.jsonl, math_train.jsonl, ifeval.jsonl, simpleqa.jsonl, humaneval.jsonl, mbpp.jsonl`.
