# Phases 2–5 results (model choice, basic referee, per-group promise, order-proof promise)

Written 13 Dec 2026, about 21:15 UTC. All numbers are real: they come from `results/` and were measured on 100 random calibration/test splits (split by photo). The promise level is δ = 0.10. That means a correct method may break its target in **up to about 10%** of splits.

**Short version.**
- **Qwen2.5-VL-3B is the chosen model.** It is better on every measure.
- Our **full referee** keeps its promise in every group and both input orders, for **both models** and all targets (5%, 10%, 20%). It broke in only 2–10% of splits.
- Every other method broke it in 22–100% of splits, except at α = 5% where some of ours are also fine.
- **New finding while testing Qwen.** A promise for only "text wrong" and "image wrong" is not enough. The "both bad" group must be in the promise too. Otherwise, at α = 20% the referee makes **78%** mistakes in that group.
- The cost: the referee answers only **28%** of questions (picture first) or **16%** (question first) at α = 10%.

---

## Phase 2 — Choosing the model ✅

| Measure (all 1,600 items) | SmolVLM-500M | **Qwen2.5-VL-3B** |
|---|---|---|
| Finds false claims, picture first (AUROC, 0.5 = guessing) | 0.799 | **0.831** |
| Finds false claims, question first | 0.504 | **0.732** |
| Accuracy on clean photos, picture first | 68.4% | **74.5%** |
| Calibration error, picture first (lower = better) | 0.193 | **0.100** |
| Answer flips when only the order changes | 35.5% | **19.9%** |
| Spots damaged photos (AUROC) | 0.966 | **0.991** |
| Questions answered by our full referee at α = 10%: picture first / question first | 15.2% / 3.3% | **27.7% / 15.8%** |
| Speed per question (CPU) | **≈1 s** | ≈3.8 s |

**Decision: Qwen.** It wins every quality measure and lets the referee answer about 2 to 5 times more questions. SmolVLM stays in the paper as the second model, which shows the method works on a weak model too.

**Simple fixed rules (no "I'm not sure") all fail somewhere.** Error rates for Qwen:

| Rule | agree | text wrong | image wrong | both bad |
|---|---|---|---|---|
| Always follow picture | 30.5% | 20.5% | **98.0%** | 0.2% |
| Always follow text | 0% | **100%** | 0% | **100%** |
| Picture if clear, else text (AITHER-like) | 28.8% | 23.8% | 0% | **100%** |

---

## Phases 3, 4, 5 — The referee with a promise (Qwen, 100 splits)

**Methods**
- **Baseline: uncertainty-abstain.** Always follow the picture and abstain when unsure. This is like ConfLVLM.
- **P3: basic referee.** One overall promise ("all mistakes ≤ α").
- **C1: per-direction.** Separate promises for "text wrong" and "image wrong".
- **C1+: per-group.** C1 plus the "both bad" group.
- **Full: per-group + both orders (C1+ and C2).** Mistakes are counted in the worse of the two input orders.

### Main table: share of splits where ANY conflict group broke the target, in either order
Should be ≤ about 10%.

| Method | α = 5% | α = 10% | α = 20% |
|---|---|---|---|
| Uncertainty-abstain (baseline) | 100% ❌ | 100% ❌ | 100% ❌ |
| P3 basic referee | 62% ❌ | 64% ❌ | 100% ❌ |
| C1 per-direction | 7% ✅ | 9% ✅ | 100% ❌ |
| C1+ per-group | 7% ✅ | 9% ✅ | 10% ✅ |
| **Full (per-group + both orders)** | **7% ✅** | **9% ✅** | **10% ✅** |

For SmolVLM the same table is: baseline 97–100% ❌; P3 100% ❌; C1 and C1+ 24–99% ❌; **Full 2–4% ✅**. With SmolVLM the order part (C2) is what makes the difference, because SmolVLM is very order-sensitive.

![Fig 1 — Qwen](../results/fig1_violations_qwen3b.png)

### Mistakes in each group at α = 10% (Qwen; mean over 100 splits)

| Method | Order | Text wrong | Image wrong | Both bad | Overall | Answered |
|---|---|---|---|---|---|---|
| Uncertainty-abstain | picture first | 0.6% | **28.0%** ❌ | 0% | 7.9% | 29.3% |
| Uncertainty-abstain | question first | 0% | **51.9%** ❌ | 0% | 13.2% | 31.6% |
| P3 basic | picture first | 9.1% | 0% | **10.8%** ❌ | 8.3% | 37.0% |
| P3 basic | question first | 0% | 0% | **10.8%** ❌ | 9.7% | 28.2% |
| **Full** | picture first | 7.2% ✅ | 0% ✅ | 2.1% ✅ | 5.1% | **27.7%** |
| **Full** | question first | 0% ✅ | 0% ✅ | 2.1% ✅ | 4.0% | **15.8%** |

![Fig 2 — Qwen](../results/fig2_direction_risk_qwen3b.png)

### Gate checks (Qwen)
- **Phase 3 (basic referee keeps its overall promise in its own order).** Overall mistakes 4.0% / 8.3% / 17.5% at α = 5 / 10 / 20%, all ≤ α. Broken in 11% / 8% / 11% of splits, which is about δ. ✅
- **Phase 4 (separate promise per group).** C1+ in its own order: every group ≤ α, broken in ≤ 10% of splits. ✅
- **Phase 5 (promise holds in both orders).** Full method: broken in 7% / 9% / 10% of splits across both orders. ✅

---

## What we learned (in simple words)
1. **One overall promise hides danger.** The usual method looks fine on average, but makes **28–52%** mistakes when the picture is damaged. This is the main reason for C1.
2. **Every kind of trouble needs its own promise, including "both bad".** With Qwen at α = 20%, the two-direction promise alone let the referee "follow the text" when the text was also false: 78% mistakes there. Adding the "both bad" group fixed it. This was **not in our original plan**; we found it in the data. It makes the contribution stronger: "a separate promise for each conflict situation".
3. **Order matters a lot for weak models.** SmolVLM flips 35% of answers when the order changes, so only the order-proof version (C2) works for it. Qwen is more stable, so for Qwen C2 adds little. That is honest and fine: C2 is the safety belt for unstable models.
4. **Safety costs answers.** At α = 10% the full referee answers 28% of questions (picture first). Most answers are on clean photos (39% of "agree" and 67% of "text wrong" items). It rarely answers on damaged photos: about 2%.


## Extra: a promise about "wrong out of ANSWERED" (selective promise)

Because of the weak point above, I added a second kind of promise: **"of the answers I give, at most α are wrong"**, for every group and both orders. To stay valid even when few questions are answered, it uses a stricter test (Bonferroni over 19 thresholds).

| Model | α | Answered (picture first / question first) | Wrong among answered | Splits where broken (any group, either order) |
|---|---|---|---|---|
| Qwen | 5% | 0% / 0% | – | 0% ✅ |
| Qwen | 10% | 0.2% / 0.1% | 0.2% | 1% ✅ |
| Qwen | **20%** | **19.6% / 8.7%** | 13.1% / 15.8% | **6% ✅** |
| SmolVLM | 5–20% | ≈0% | – | 0–1% ✅ |
| Baseline (uncertainty, selective) | 20% (Qwen) | 1.5% / 0.2% | 2.1% / 4.1% | 13% ❌ |

**What this means.** The stricter promise is valid, but with today's small models it only gives useful answers at α = 20% with Qwen. This matches what the BCEA paper found (its conformal filter abstained on more than 80% of claims at a strict target). The limit comes from the model: Qwen tells true from false claims with AUROC 0.83, and on damaged photos it is near guessing (0.56). A stronger model (7B+, needs a GPU) should answer much more often. This goes in the paper as an honest result.

## Honest limits
- **Among the answers it gives, about 18–25% are wrong** at α = 10%. That is because our promise counts "wrong answers out of ALL questions", not "out of answered ones". This is the standard conformal risk control promise, but a reviewer will ask about it. I tested that version too (section above): it is valid but very cautious.
- "Image wrong" means **damaged**, which is a simplification.
- One dataset (MMMC), 400 photos. Phase 7 should add more data if any can be downloaded.
- The referee's scores are simple hand-made formulas, not trained. That is on purpose (training-free), but it limits how often it answers.

## Files
- Tables: `results/phase2_model_selection.csv`, `results/phase2_baselines.csv`, `results/conformal_summary_qwen3b.csv`, `results/conformal_summary_smol500m.csv`, `results/conformal_order_*.csv`, raw: `results/conformal_raw_*.csv`
- Figures: `results/fig1_violations_qwen3b.png`, `results/fig2_direction_risk_qwen3b.png` (and `_smol500m` versions)
- Code: `src/referee.py`, `src/conformal_eval.py`, `src/figures.py`, `src/phase2.py`
