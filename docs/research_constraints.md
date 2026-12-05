---
name: research_constraints
description: Hard constraints the user set for the thesis experiments (model size, generality, applicability)
type: feedback
---
1. Only study models larger than 7B (8B, 14B, 32B). No small models (1.5B to 7B) in any new experiment or claim.
2. The method must generalize: no hard-coded per-domain code. Domain knowledge must come from automatically built rules, or a general verifier.
3. The method must be applicable like a normal LLM or with auxiliary knowledge such as RAG; the deliverable is a measurable accuracy gain.
4. Kaggle tokens only via KAGGLE_API_TOKEN on the command line, never in files. Remaining GPU budget stated by user: 14 hours.
Why: user wants a practical result reportable at the scale real users run.
5. Kaggle accounts available (tokens only in conversation, never written): mario123475, m81extend, ngpnguyen, nguyenpn; 2 GPU sessions each. On 2026-12-01 the user allowed running freely and 4 parallel research agents (agents never receive tokens; the main session pushes).
6. Kaggle has a weekly GPU quota of 30 h per account: mario123475 reached it on 2026-12-01 (push refused). Plan kernel hours per account; check the push error before assuming a slot is free.
7. 2026-12-05: phase-2 goals in docs/goals_phase2.md. Account priority: m81extend and mario123475 first, then nguyenpn and ngpnguyen.
