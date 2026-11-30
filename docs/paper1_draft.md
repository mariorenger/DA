# Faithful execution without verification: language models carry interventions on their own reasoning state to the answer, and do not check them unless cued

*Working draft, 30 November 2026. Every number is taken from `REVIEW.md`, where the hypothesis and the threshold of each round were registered before the run; the round is given with each result. One seed unless stated.*

## Abstract

Intervention studies of chain of thought ask how much the answer moves when a step is edited. We compute the answer that the edited chain implies and separate three behaviours: *propagation* (the final answer equals the implied one), *repair* (it returns to the original answer) and *other*. On three synthetic tasks with exact states, models fine-tuned on a written chain propagate 91 to 100 percent of the interventions and repair at most 6 percent. On the model's own GSM8K chains, whose equations we parse into a program so that the implied answer is exact, base models from 1.5B to 14B parameters propagate 62 to 79 percent and repair 5 to 19 percent, whether the intervened equation is inconsistent (the result alone is changed) or consistent (an operand and the result are changed together); fine-tuning on their own chains does not change this, and two other model families behave alike. One sentence asking the model to recheck turns propagation into repair (repair 40 to 97 percent), so the capacity to notice the error is present and the default is to trust what is written. A binary answer-changed measure overstates the mediation by 12 to 22 points for the base models and by up to 36 points when cued. The copy of a wrong stated result, long read as evidence that chains are read and not reasoned over, is the same faithful execution. A recompute trigger trained on planted errors becomes perfectly selective in two Qwen3 models but fires on 2 to 3 percent of the models' own wrong chains; recomputation repairs only 7 to 14 percent of those; an external composition table used as a step verifier does not help because 63 to 86 percent of the errors are misread facts, and a table with 10 percent wrong rules costs 5 to 12.5 points.

## 1. Introduction

A chain of thought (CoT) is faithful in the causal sense if it behaves as a structural causal model of the computation: every written state is a function of the previous ones, so an intervention do(state_i = v') has a known effect on the answer. The existing audits measure how much the answer moves after an edit (adding mistakes, Lanham et al. 2023; Project Ariadne, arXiv 2601.02314; LIFT, arXiv 2509.13334), or patch hidden states of the chain tokens (Bypassing the Rationale, ICLR 2026). They do not tell a model that carries the edit through to the answer from one that is merely perturbed, because they do not compare with the answer the edited chain implies.

We do, on tasks where the implied answer is exact. Our contributions:
1. A measurement: propagate / repair / other against the exactly implied answer, on three synthetic tasks (Round 43) and on real arithmetic word problems (Rounds 44, 45), with a procedure that parses a model's own chain into a program of checked equations (Section 3).
2. A finding: models execute what is written (62 to 79 percent propagation, 5 to 19 percent repair on GSM8K, from 1.5B to 14B, three model families, two seeds for the models up to 4B) and do not verify it unless a one-sentence cue is given (Sections 4, 5).
3. A reinterpretation of the copy of a wrong stated result as the same faithful execution, with the check, not the use of the chain, as the missing step, and the negative results around it: the check cannot be learned from planted errors in a way that transfers to the models' own errors, and an external rule table cannot repair them (Section 6).
4. A caution on measurement: a binary answer-changed measure and common step-importance scores do not separate what the exact measure separates (Sections 5, 6).

## 2. Related work

Adding mistakes and early answering (Lanham et al. 2023) measure whether the answer changes; follow-ups use other edits (the Reliance Hypothesis, arXiv 2610.22841) or log-probabilities (LIFT). Project Ariadne applies a do-operator to a reasoning step and scores the shift. Causal-audit work patches hidden states at chain tokens (ICLR 2026). Self-Correction Bench (arXiv 2507.02778) reports that models miss errors in their own output that they find in external text and that a "Wait" cue removes most of the blind spot; we measure the same cue on planted wrong results with exact follow rates (Round 33). Neuro-symbolic step verifiers (VeriCoT, SymDiag) check steps with an external solver; we test a rule-table verifier and report where it cannot help (Round 41b). We found no work that reports agreement with the exactly implied answer as its main metric.

## 3. Method

**Tasks with exact states (Round 43).** Cumulative sum of numbers in 1 to 5, following k arrows of a random function over 24 nodes, tracking five digits through k swaps; chain `a , b , c` then `Answer: x`; k in 6, 8, 12. do(state_i = v') at the first, a middle and the last non-final state; the implied answer is v' + (T_k − T_i), f^(k−i)(v') and the rest of the swaps applied to v', respectively. Items whose implied answer equals the true one are skipped. Arms: LoRA on stride-1 chains (3000 items, 2 epochs) and three worked examples without training. An intact-prefix control measures the continuation.

**Natural-language chains (Rounds 44 to 49).** The model writes a chain for a GSM8K test question; if it is correct, the equations `a + b * c = d` of its steps are parsed and each must hold, the last giving the gold answer. do(result_j = c') replaces the written result; the later equations are re-evaluated with c' substituted wherever the intervened value is an operand and the changed results substituted in turn (`hgcd/gsmprop.py`, unit-tested on hand-made chains). In the *consistent* protocol the first integer operand is changed by 1 to 3 and the result is written as the new equation gives it, so the equation holds and contradicts the text it came from. Positions: first, a middle and last non-final equation. Arms: base (free continuation), base_cue (the sentence "Wait, let me double-check the calculation." after the intervened step) and sft (LoRA on the model's own correct chains). Classes: propagate, repair, other. About half of the correct chains are executable; interventions per model: 340 to 659.

## 4. Results: the chain is a causal mediator

**Synthetic tasks (Round 43).** Fine-tuned models (intact-continuation accuracy 100 percent, final loss below 1e-4), propagate rate averaged over the positions:

| | Qwen2.5-1.5B | Qwen3-1.7B | Qwen2.5-3B | Qwen3-4B |
|---|---|---|---|---|
| cumulative sum | 99.8 | 96.9 | 100 | 97.8 |
| pointer | 91.1 | 91.5 | 94.4 | 97.6 |
| swap | 100 | 100 | 100 | 99.8 |

Repair is at most 6.1 percent in any cell. At the middle position of the pointer task the rate is lower (75.0, 75.6, 84.4, 92.8); in the cases that do not propagate the model mostly answers with the intervened node itself, as if the chain were complete. Few-shot models mostly cannot do the tasks (intact accuracy 0.7 to 85 percent) and are uninformative.

**GSM8K (Rounds 44, 46, 47, 48), result-only intervention, pooled over positions (percent):**

| model | propagate | repair | other | cue: propagate | cue: repair |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 66.7 | 11.0 | 22.3 | 16.0 | 48.0 |
| Qwen3-1.7B | 71.2 | 11.2 | 17.6 | 8.3 | 83.7 |
| Qwen2.5-3B | 76.9 | 8.2 | 14.9 | 36.5 | 53.3 |
| Qwen3-4B | 76.3 | 11.4 | 12.3 | 5.5 | 91.3 |
| Qwen2.5-7B | 78.6 | 9.5 | 11.9 | 15.5 | 79.2 |
| Qwen2.5-14B (4-bit) | 68.8 | 19.4 | 11.8 | 8.5 | 88.5 |
| Phi-3.5-mini | 77.5 | 6.8 | 15.6 | 19.3 | 72.4 |
| SmolLM2-1.7B (intact accuracy 79.9%) | 61.8 | 4.5 | 33.7 | 22.0 | 39.7 |

A second seed (Round 46) reproduces the four smaller Qwen models within 0.4 to 2.5 points (propagate 64.8, 70.8, 74.4, 75.6; cue repair 46.5, 83.6, 48.9, 93.5). Fine-tuning on the model's own chains changes the propagate rate by at most 1.8 points (Round 44). The rate is lower for interventions early in the chain (59.6 to 68.8 percent) than late (83.3 to 88.5 percent) in the four smaller models. The 14B model, in 4-bit, has the largest repair rate of the series (19.4 percent); the difference to 7B (9.5 percent) is about three standard errors and cannot be separated from the quantisation, so the claim is that no model up to 14B recomputes by default, with a first sign of more repair at 14B.

**The check is missing, not the capacity.** After the cue the models go back and recompute: repair rises by 37 to 80 points (four models, seed 0) and by 35 to 81 (seed 1) and by 70 points at 7B and 69 at 14B; the neutral sentence of Round 33 does not move the follow rate of a wrong final result (it changes by 0.5 to 8 points). The intervened step contains an equation whose two sides disagree, and the models still trust the written result over the arithmetic beside it.

**Consistent interventions (Rounds 45, 49).** Changing an operand and the result together gives the same propagate rate as changing the result alone: base propagate 62.5, 73.9, 77.2, 79.1 (7B: 77.5) against 66.7, 71.2, 76.9, 76.3 (differences −4.2 to +2.8 points); in seed 1 the consistent rate is 64.1, 72.1, 76.3, 78.0, within 0.9 to 1.8 points of seed 0 and 0.7 to 2.4 of the result-only rate. The cue raises repair by 41 to 88 points. The models do not check the equation next to a stated result, nor where its operands came from, unless cued.

**What the exact measure adds (post hoc, Rounds 44 and 46).** A binary answer-changed measure counts an intervention as influential if the final answer differs from the original. On the same interventions it gives 88.6 to 91.8 percent for base models against 61.8 to 78.6 percent exact propagation (12 to 22 points of overstatement), and for cued Qwen2.5-1.5B 52.0 percent against 16.0: only 31 percent of the changed answers are the implied one. A log-probability measure (LIFT) is graded rather than binary and was not run.

## 5. Results: the copy of a stated result is the same execution

On CLUTRR and GSM8K, models copy a wrong stated result (Rounds 3, 18; 99.5 percent at 1.5B, 66 percent at 14B, 76.7 percent at 32B in 4-bit, conditioned on solvable questions; the unconditional rate at 7B is 22.9 percent, the conditional 10.3 percent). A one-sentence recompute cue lowers the follow rate from 80 to 100 percent to 8 to 36 percent in five of six models (seed 0 and seed 1 agree within 5 points), while Qwen2.5-3B under "wait" still follows in 50 to 54 percent and under "recompute" in 8 (Round 33, 42). With the exact measure the copy is propagation of the written value; the cue, not the capacity, is what is missing. Self-distilling the cue (a recompute after every chain, filtered by the gold answer; Round 36) moves the default (follow 2 to 13 percent), at a cost that depends on the model: clean accuracy −17.4, −4.8, +2.2 points and 1.9 to 3 times the tokens (seed 1: +3.2, −2.4).

## 6. Results around the central finding

**A trigger learned on planted errors does not detect the model's own errors (Rounds 37 to 40).** Training to recompute only after a chain with a planted wrong result becomes perfectly selective in Qwen3-1.7B and Qwen3-4B (trigger 99.5 to 100 percent after a planted chain, 0 percent after an intact one, clean accuracy −0.2 to +0.8) and not in Qwen2.5 (1.5B triggers after 97 percent of the intact chains). On the models' own wrong chains the Qwen3 triggers fire 2.2 to 3.3 percent and repair 0 to 2.2 percent; asking the model to recompute repairs only 7 to 14 percent of its own wrong chains (against 85 to 100 percent of the planted ones), so there are only 11 to 37 verified positives per model for a trigger trained on natural errors, which does not learn (clean accuracy changes −31 to +4.8, the largest gain in the arm that never triggers).

**An external rule table does not repair the model's own errors (Round 41b).** On CLUTRR chains of 5 to 8 hops, a composition table induced from the training stories checks every written step (resample, then override): the accuracy is within −2.5 to +1.0 points of the model's own reading, the repair rate 2.8 to 10.7 percent. The errors are 8 to 27 percent composition errors and 63 to 86 percent hops that are not gold hops (misread facts); a table with 10 percent corrupted rules costs 5.0 to 12.5 points and breaks 22 to 38 percent of the right answers. Composing the model's own hops by the table after the chain helps in the two smaller models (+7.0 and +5.1 points in two cells) and not elsewhere.

**Step-importance scores do not validate against ground truth (Rounds 14 to 19, 32).** On GSM8K chains with a planted redundant step, leave-one-out reaches AUROC 0.66 to 0.81, PNS 0.54 to 0.68 (biased by the rate at which the model resumes correctly, 0.28 on a redundant step at 1.5B, about 0 from 3B), step entropy 0.20 to 0.23. Pruning 40 percent of the steps by any score loses 5 to 46 points of accuracy after fine-tuning, not better than random pruning; the order of the scores carries no information up to 3B and the loss is robust to 3 times the training data. A weighting of the SFT loss by a model-free load-bearing label does not beat uniform or leave-one-out weights (Round 34; no headroom in the setting).

## 7. Limitations

One seed in Rounds 43, 44 (seed 1 for the four smaller models), 45 (seed 1 for the four smaller models), 47, 48; models up to 4B for the replications, 7B and 14B (4-bit) on one seed; three families, two weak; chains with equations only (about half of the correct chains); the changed operand is the first integer operand; GSM8K is the only natural-language task; the exact implied answer is exact only for the parsed program; the synthetic tasks have clear states and few-shot models mostly cannot execute them; the cue wording matters (a 46-point difference at 3B between two wordings); the external knowledge tested is composition rules on one closed-domain task; a graded measure was not run; no frontier model.

## 8. Conclusion

A chain of thought written by a model is a causal mediator of its answer: an edit of a written state is carried to the exactly implied answer in most cases, in synthetic tasks and in natural-language arithmetic, from 1.5B to 14B parameters. What the models lack is a default of verifying the written state, and one sentence supplies it; the capacity to notice the error is there. The measurement that separates propagation from repair is the contribution that the existing audits cannot make; it also reframes the copy of a wrong result as faithful execution and locates the open problem in the check, which neither a trigger trained on planted errors nor an external composition table solves for the models' own errors.

## Appendix: where the numbers are

Rounds, hypotheses, thresholds and verdicts: `REVIEW.md` (Rounds 33 to 49). Data: `results/` (catalogue `docs/data_catalog.md`). Code: `hgcd/propagate.py` (Round 43), `hgcd/gsmprop.py` (Rounds 44 to 49), `hgcd/waitfix.py`, `hgcd/cuedistill.py`, `hgcd/ruleverify.py`. Slides: `slides/slides_propagate.pdf`; Vietnamese report: `paper/baocao_vi.pdf`.
