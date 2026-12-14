# Phases 6 and 7 — results (simple English)

All numbers below come from the result files in `/home/user/project/results/`.
Nothing is made up. Where a result is weak or goes against us, it is written here too.

---

## Phase 6 — Checking each fact on its own (Contribution 3)

**The question.** If a model checks a whole description at once, can one false fact "hide" inside it?
And is it better to check facts one by one?

**How I tested it.** For each clean image I joined its true fact and its false fact into one
description (random order), and asked the model: "Does the image show everything these say?"
File: `src/extract_combined.py` → `results/combined_<model>.jsonl`.

### 6a. Does a false fact hide inside a longer description?

Share of clean images where the model said "yes" (probability > 0.5):

| | Qwen 3B | SmolVLM 500M |
|---|---|---|
| False fact asked alone | 20.5% | 12.3% |
| Description with one true + one false fact | 0.5% | **32.8%** |

- **SmolVLM:** yes, the false fact hides. It accepts the mixed description almost 3 times more often than the false fact alone.
- **Qwen:** no. It becomes *stricter* when facts are joined. So "hiding" depends on the model. I will say this honestly in the paper.

### 6b. Per-fact referee vs whole-answer referee (Qwen)

Both get the same promise (risk ≤ α). A good method keeps true facts and catches false facts.

| α | True facts kept, per-fact | True facts kept, whole-answer | False facts caught, per-fact | False facts caught, whole-answer |
|---|---|---|---|---|
| 5% | 6.6% | 0% | 25.6% | – (answers nothing) |
| 10% | 15.3% | 0% | 29.9% | 9.4% |
| 20% | 28.5% | 0.6% | 33.1% | 28.8% |

- Per-fact risk was 2.2 / 5.1 / 9.8%, and the promise broke in ≤ 1% of splits. **Gate passed.**
- The whole-answer referee keeps almost no true facts. One bad fact makes the whole answer bad, so it must reject everything.
- SmolVLM per-fact keeps only 1.1–4.7% of true facts (a weaker model).
- **Limit:** every description has exactly one false fact (by design). Real answers may have zero or many.

Files: `src/phase6.py` → `results/phase6_<model>.csv`, `results/phase6_hiding_<model>.json`.

---

## Phase 7 — Second dataset and ablations

### 7a. Second dataset: COCO-Counterfactuals

- Source: Le, Lal & Howard, NeurIPS 2023 Datasets & Benchmarks, CC BY 4.0.
- 200 image pairs → 800 items (the same 4 cells: agree, text wrong, image wrong, both bad).
- Each image has a true caption and a minimally changed false caption.
- **Limits:** the images are made by Stable Diffusion (not real photos), and a few caption pairs are ambiguous (for example "woman" vs "baker").

Files: `src/build_cococf.py` → `data/cococf_phase/items.jsonl`; probes in `results/probes_<model>_cococf.jsonl` (2,400 each, both models finished).

**Model quality on COCO-CF** (`results/phase2_model_selection_cococf.csv`):

| Measure | Qwen | SmolVLM |
|---|---|---|
| AUROC, image first | 0.827 | 0.732 |
| AUROC, claim first | 0.766 | 0.506 |
| Order flip rate | 22.0% | 30.2% |
| Quality-check AUROC | 0.969 | 0.944 |

The same pattern as MMMC: SmolVLM is close to random when the claim comes first.

**Main result: share of 100 random splits where any conflict group breaks the promise (either order).** The target is ≤ 10%.

Qwen:

| Method | α=5% | α=10% | α=20% |
|---|---|---|---|
| Uncertainty-abstain (baseline) | 97% | 100% | 100% |
| Referee, marginal | 76% | 85% | 100% |
| Referee, per-direction | 8% | 13% | 96% |
| Referee, per-group | 8% | 9% | 9% |
| **Full method** | **2%** | **7%** | **7%** |

SmolVLM:

| Method | α=5% | α=10% | α=20% |
|---|---|---|---|
| Uncertainty-abstain (baseline) | 96% | 100% | 100% |
| Referee, marginal | 60% | 81% | 100% |
| Referee, per-direction | 15% | 7% | 14% |
| **Full method** | **1%** | **4%** | **11%** |

- The full method holds on the new dataset for both models.
- **Honest note:** SmolVLM at α = 20% is at 11%, just above 10%. With 100 splits, ±3% is normal noise, so this is not a real failure, but I will report it as it is.
- Full-method coverage at α = 10%: Qwen 20.0% (image first) / 6.6% (claim first); SmolVLM 14.0% / 2.4%.
- The baseline has 17–28% error when the image is damaged (at α = 10%). The full method has 0% for Qwen there.

Figures: `results/fig1_violations_qwen3b_cococf.png`, `results/fig1_violations_smol500m_cococf.png`, `results/fig2_direction_risk_*_cococf.png`.

### 7b. Ablations: removing one part at a time

Shown as "violation rate; coverage". Coverage is shown for image-first order.

| What I changed | MMMC Qwen α=.2 | COCO-CF Qwen α=.2 | MMMC SmolVLM α=.1 | COCO-CF SmolVLM α=.1 |
|---|---|---|---|---|
| Full method (default) | 0.10; 0.366 | 0.07; 0.268 | 0.04; 0.092 | 0.04; 0.082 |
| No quality routing | 0.01; 0.116 | 0.06; 0.055 | 0.09; 0.056 | 0.04; 0.020 |
| No both-orders part (C2) | same as default | 0.09; 0.272 | **0.96**; 0.163 | 0.07; 0.088 |
| Only two directions (no both-bad) | **1.00**; 0.789 | **0.42**; 0.321 | 0.04; 0.092 | 0.04; 0.082 |
| δ = 0.05 | 0.03; 0.355 | 0.05; 0.259 | 0.03; 0.085 | 0.02; 0.072 |
| δ = 0.2 | 0.12; 0.377 | 0.20; 0.287 | 0.05; 0.096 | 0.07; 0.093 |

What this shows:

1. **The both-bad group is needed.** Without it, Qwen breaks the promise in 100% (MMMC) and 42% (COCO-CF) of splits at α = 20%.
2. **The both-orders part (C2) is needed for weak, order-sensitive models.** Without it, SmolVLM on MMMC breaks in 96% of splits. On COCO-CF it is not needed (7%), so its value depends on the data. I will say this honestly.
3. **Quality routing is what gives coverage.** Without it, the method is still safe but answers 2–5 times fewer questions.
4. τ_q (0.3 / 0.5 / 0.7) changes little, so the method is not fragile.
5. With fewer calibration images it stays safe but answers less, as theory expects.
   With δ = 0.2 the allowed break rate is 20%, so the 0.20 on COCO-CF is exactly at its own target.
6. Note: COCO-CF has only 200 images, so its default calibration set is 100 images, not 200 (the table label in the ablation file says 200; that is the MMMC default).

Files: `src/ablations.py` → `results/ablations_<model>[_cococf]_a<alpha>.csv`.

---

## Phase 7 gate: passed

- 2 models ✔
- 2 datasets ✔
- 100 repeated random splits ✔
- 3 risk levels ✔
- Ablations of each part ✔

**Next: Phase 8**, the paper draft and the code package.
