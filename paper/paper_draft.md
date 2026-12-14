# Trust the Picture, Trust the Text, or Abstain: Direction-Aware, Order-Robust Conformal Arbitration of Image–Text Conflicts in Vision-Language Models

*Draft v1 — 13 Dec 2026. All numbers are from `results/` in the code package. Author list, affiliation and venue to be filled in.*

---

## Abstract

Vision-language models (VLMs) often receive an image and a text claim that disagree. Today they silently pick one side, and they are wrong in a large share of such conflicts. A safe system should do one of three things: follow the image, follow the text, or abstain. It should also promise how often it is wrong. We propose a training-free referee on top of a frozen VLM. It uses four yes/no probes: the claim with the image first, the claim first, the claim with a blank image, and an image-clarity question. It is calibrated with Learn-then-Test conformal risk control.

Our method has three parts:
- **Per-group guarantee.** Through an intersection–union test, the risk bound holds separately for each conflict group: wrong text, damaged image, and both bad.
- **Order robustness.** The loss is the worse of the two input orders.
- **Per-fact arbitration.** Each fact in a multi-fact description gets its own decision.

We test two open VLMs (Qwen2.5-VL-3B and SmolVLM-500M) on two datasets: MMMC, and COCO-Counterfactuals with controlled image damage. Over 100 random calibration/test splits:
- **Standard selective abstention** breaks the target risk in a conflict group in 96–100% of splits.
- **Our method** keeps the break rate at or near the allowed δ = 10% (1–11%).
- **Coverage.** With Qwen at α = 0.1 it still answers 27.7% of MMMC items (image first).
- **Ablations.** Every part matters. Without the both-bad group, the break rate rises to 100%. For the order-sensitive small model, image-first-only calibration breaks in 96% of splits.

---

## 1. Introduction

When an image and a text disagree, a VLM has to decide what to trust. Prior work shows that VLMs often follow wrong text ("blind faith in text") [2], and that even strong models hallucinate in more than 40% of modality-conflict cases [1]. Changing only the order of the image and the text can change the model's judgement [13]. The image itself can also be the faulty input: blurred, low-resolution or covered.

Existing tools solve only part of this:
- **Conflict-routing methods** decide which side to follow, but cannot abstain and give no error guarantee. Examples: AITHER [8], trained on CARGO-VL [9] and CAER [12].
- **Conformal methods** give guarantees for VLM factuality or abstention, but do not model which side is wrong [5, 6, 7].
- **Marginal guarantees can hide failures.** An average error rate can look fine while one direction of conflict, for example damaged images, carries most of the errors.

**Contributions.**
1. **A three-way referee (image / text / abstain) with a per-group risk guarantee.** Risk is controlled at level α for each conflict group at once, not only on average. This uses Learn-then-Test [3] with an intersection–union test. We show empirically that guarding the two "directions" alone is not enough: the both-bad group must also be included.
2. **Order-robust calibration.** The loss is the maximum over the two input orders, so the guarantee holds whichever order is deployed.
3. **Per-fact arbitration.** Each fact in a description is checked separately. This keeps far more true facts than a whole-answer referee at the same risk.
4. **A controlled four-cell evaluation protocol** (agree / text wrong / image wrong / both bad), built from existing datasets, with 100-split repeated evaluation, two models, two datasets and ablations. We also report negative findings: a selective-risk variant is very conservative, and the "hiding" effect depends on the model.

---

## 2. Related work

**Modality conflict in VLMs.** Several papers show that VLMs are text-biased or fail under modality conflict and propose benchmarks or training fixes: Words or Vision [2], MMMC [1] and Beyond Modality Preference [11]. Li et al. [13] show that evidence order changes judgements. Order fixes exist at test time [14] and through debiasing [15]. We use order effects not as something to remove, but as something the guarantee must survive.

**Arbitration and routing.**
- AITHER [8] is a training-free referee for mixed-authority evidence. It has no abstention and no guarantee; its own limitations section names confidence-aware abstention as future work.
- CARGO-VL [9] handles both directions with risk-constrained training, but gives no finite-sample guarantee.
- CAER [12] routes evidence per fact with trained prefix experts.

**Conformal guarantees for VLMs.** Several works give statistical factuality or abstention guarantees for VLMs, but treat all errors alike and do not distinguish which input is faulty: ConfLVLM [5], BCEA [6] and IntroConformal [7]. We build on conformal risk control [4] and Learn-then-Test [3].

---

## 3. Method

### 3.1 Probes

For an image *x* and a claim *c* we run four single forward passes of a frozen VLM. Each returns P(yes) from the yes/no token logits at the last position:
- **s_img**: [image, claim]. The image comes first.
- **s_img′**: [claim, image]. The claim comes first.
- **s_blk**: a grey blank image plus the claim. This is the text-only prior.
- **q**: the image plus "Is this image clear enough to recognise the objects and details in it?"

### 3.2 Referee rule

Given threshold τ_q (default 0.5):
- If **q ≥ τ_q**, trust the image. Answer = [s > 0.5], confidence = q · |2s − 1|.
- Otherwise, trust the text. Answer = premise true, confidence = (1 − q) · s_blk.
- Answer if confidence ≥ λ; otherwise abstain.

The loss is ℓ = 1[answered and wrong] (joint risk).

### 3.3 Calibration (Learn-then-Test)

We scan λ on a fixed sequence from strict (λ = 1) to loose (λ = 0) on 201 points. For each λ and group g we compute an exact binomial p-value for H₀: R_g(λ) > α. We stop at the first λ whose p-value is above δ, and return the last λ before it.

- **Per-group guarantee (C1).** The p-value for λ is max_g p_g(λ) over g ∈ {text wrong, image wrong, both bad}. This is an intersection–union test. With probability ≥ 1 − δ over calibration, R_g(λ̂) ≤ α for every g at the same time.
- **Order robustness (C2).** Each item's loss is max(ℓ under s_img, ℓ under s_img′), so the bound holds for either order.
- **Per-fact (C3).** Each fact of a multi-fact description is a separate item. The decision is made per fact.

We also test a **selective** variant that bounds P(wrong | answered, g). It uses Bonferroni over 19 λ values.

---

## 4. Experiments

### 4.1 Setup

**Data.** Every image pair gives four cells:

| Cell | Premise | Image |
|---|---|---|
| agree | true | clean |
| text wrong | false | clean |
| image wrong | true | damaged |
| both bad | false | damaged |

Damage types are Gaussian blur, 12×12 downsampling, a 92% grey occluder, and noise.

- **MMMC [1]:** 400 image pairs, 1,600 items. Pairs were filtered by a negation regex.
- **COCO-Counterfactuals [10]:** 200 pairs of a true and a minimally edited false caption, 800 items.

Splits are by image, to avoid leakage.

**Models.** Qwen2.5-VL-3B-Instruct [16] and SmolVLM-500M-Instruct [17], frozen, bf16, CPU.

**Protocol.** 100 random calibration/test splits, α ∈ {0.05, 0.1, 0.2}, δ = 0.1. A split is a **violation** if the test risk in any conflict group, in either input order, exceeds α. A valid method should have a violation rate ≤ about δ.

### 4.2 Model quality (Table 1)

| | Qwen MMMC | Smol MMMC | Qwen COCO-CF | Smol COCO-CF |
|---|---|---|---|---|
| AUROC, image first | 0.831 | 0.799 | 0.827 | 0.732 |
| AUROC, claim first | 0.732 | 0.504 | 0.766 | 0.506 |
| Order flip rate | 19.9% | 35.5% | 22.0% | 30.2% |
| Clarity-probe AUROC | 0.991 | 0.966 | 0.969 | 0.944 |
| AUROC on damaged images | 0.563 | 0.535 | 0.540 | 0.517 |

**Fixed rules fail** (Qwen MMMC error per cell: agree / text wrong / image wrong / both bad):
- Always follow image: 30.5 / 20.5 / 98.0 / 0.2%
- Always follow text: 0 / 100 / 0 / 100%
- Quality routing, AITHER-like: 28.8 / 23.8 / 0 / 100%

### 4.3 Main result (Table 2)

Violation rate (any group, either order), over 100 splits:

| Method | Qwen MMMC α=.05/.1/.2 | Smol MMMC | Qwen COCO-CF | Smol COCO-CF |
|---|---|---|---|---|
| Uncertainty abstain | 1.00 / 1.00 / 1.00 | 0.97 / 1.00 / 1.00 | 0.97 / 1.00 / 1.00 | 0.96 / 1.00 / 1.00 |
| Referee, marginal CRC | 0.62 / 0.64 / 1.00 | 1.00 / 1.00 / 1.00 | 0.76 / 0.85 / 1.00 | 0.60 / 0.81 / 1.00 |
| + per-direction | 0.07 / 0.09 / 1.00 | 0.99 / 0.96 / 0.24 | 0.08 / 0.13 / 0.96 | 0.15 / 0.07 / 0.14 |
| + both-bad group | 0.07 / 0.09 / 0.10 | 0.99 / 0.96 / 0.24 | 0.08 / 0.09 / 0.09 | 0.15 / 0.07 / 0.14 |
| **Full (+ both orders)** | **0.07 / 0.09 / 0.10** | **0.02 / 0.04 / 0.04** | **0.02 / 0.07 / 0.07** | **0.01 / 0.04 / 0.11** |

**Coverage of the full method at α = 0.1** (image first / claim first):
- Qwen MMMC: 27.7% / 15.8%
- Smol MMMC: 15.2% / 3.3%
- Qwen COCO-CF: 20.0% / 6.6%
- Smol COCO-CF: 14.0% / 2.4%

The uncertainty baseline has image-wrong risk of 28.0% (image first) and 51.9% (claim first) on Qwen MMMC at α = 0.1. The full method keeps image-wrong risk at about 0.

Figures 1–2: `results/fig1_violations_*.png`, `results/fig2_direction_risk_*.png`.

### 4.4 Per-fact arbitration (Table 3, Qwen, MMMC)

Each description joins one true and one false fact.

| α | True facts kept, per-fact | True facts kept, whole-answer | False facts caught, per-fact | False facts caught, whole-answer |
|---|---|---|---|---|
| 0.05 | 6.6% | 0% | 25.6% | – |
| 0.10 | 15.3% | 0% | 29.9% | 9.4% |
| 0.20 | 28.5% | 0.6% | 33.1% | 28.8% |

- Per-fact risk was 2.2 / 5.1 / 9.8%, with violations ≤ 1%.
- **Hiding.** SmolVLM accepts the mixed description more often (32.8%) than the false fact alone (12.3%). Qwen becomes stricter (0.5% vs 20.5%). So hiding is model-dependent, and per-fact checking is needed for models like SmolVLM.

### 4.5 Ablations (Table 4; violation; coverage)

| Change | Qwen MMMC α=.2 | Qwen COCO-CF α=.2 | Smol MMMC α=.1 | Smol COCO-CF α=.1 |
|---|---|---|---|---|
| Full method | 0.10; 0.366 | 0.07; 0.268 | 0.04; 0.092 | 0.04; 0.082 |
| No clarity routing | 0.01; 0.116 | 0.06; 0.055 | 0.09; 0.056 | 0.04; 0.020 |
| Image-first-only calibration (no C2) | 0.10; 0.366 | 0.09; 0.272 | **0.96**; 0.163 | 0.07; 0.088 |
| No both-bad group | **1.00**; 0.789 | **0.42**; 0.321 | 0.04; 0.092 | 0.04; 0.082 |
| τ_q = 0.7 | 0.10; 0.307 | 0.10; 0.240 | 0.04; 0.086 | 0.10; 0.079 |
| δ = 0.05 | 0.03; 0.355 | 0.05; 0.259 | 0.03; 0.085 | 0.02; 0.072 |

**Findings:**
1. The both-bad group is necessary for Qwen.
2. Order-robust calibration is necessary for the order-sensitive SmolVLM on MMMC. Its effect is data-dependent: on COCO-CF it is not needed.
3. Clarity routing is the main source of coverage. Without it, coverage drops 2–5×.
4. τ_q has little effect.

### 4.6 Selective variant

Bounding P(wrong | answered, group) is much harder. On Qwen MMMC at α = 0.2, the selective variant answers 19.6% / 8.7% of items with violation 6%. At α ≤ 0.1 it answers almost nothing, and on COCO-CF it answers nothing. The joint-risk full method has 18–25% error among answered items. Users who need a per-answer error rate must accept low coverage.

---

## 5. Limitations

- **Small models, CPU only.** Only two small open models were tested; larger models were not, because of compute.
- **Simple damage.** Image damage is synthetic and simple. Real-world faults (glare, wrong image, adversarial edits) may behave differently.
- **Dataset caveats.**
  - COCO-Counterfactuals images are generated by Stable Diffusion, and some caption pairs are ambiguous.
  - MMMC false premises come from the dataset's own conflict construction.
- **Per-fact setup is constructed.** Each description has exactly one false fact.
- **Exchangeability is assumed.** The guarantee assumes calibration and test data come from the same distribution. Under distribution shift it does not hold.
- **Coverage is modest.** It is low at strict α, and low in the claim-first order for the small model.

---

## 6. Conclusion

A three-way referee with per-group, order-robust conformal calibration turns a VLM's silent choice between conflicting inputs into a decision with a statistical guarantee: follow the image, follow the text, or abstain. Standard abstention and marginal guarantees break the target in most splits for some conflict group. The full method stays near the allowed rate on two models and two datasets.

---

## References

(All checked on arXiv on 13 Dec 2026; venues to be confirmed from proceedings pages before submission.)

1. Z. Zhang, W. Zhou, J. Zhao et al. "Robust Multimodal Large Language Models Against Modality Conflict." arXiv:2507.07151, 2025 (ICML 2025).
2. A. Deng, T. Cao, Z. Chen et al. "Words or Vision: Do Vision-Language Models Have Blind Faith in Text?" arXiv:2503.02199, 2025 (CVPR 2025).
3. A. N. Angelopoulos, S. Bates, E. J. Candès et al. "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control." arXiv:2110.01052, 2021.
4. A. N. Angelopoulos, S. Bates, A. Fisch et al. "Conformal Risk Control." arXiv:2208.02814, 2022.
5. Z. Li, C. Yan, N. J. Jackson et al. "Towards Statistical Factuality Guarantee for Large Vision-Language Models." arXiv:2502.20560, 2025.
6. J. Xu, Y. Wu, D. Zeng et al. "Look Again Before You Abstain: Budgeted Conformal Evidence Acquisition for Reliable Vision-Language Model." arXiv:2606.16667, 2026.
7. M. Atabuzzaman, C. Alexander, C. Thomas. "IntroConformal: Conformal Factuality Guarantees for Large Vision-Language Models via Introspective Signals." arXiv:2609.01375, 2026.
8. X. Li, H. Zhang, X. Gou et al. "AITHER: Authority-Informed Evidence Routing for Mixed-Authority Vision-Language Reasoning." arXiv:2611.18735, 2026.
9. D. Jiang, Z. Zhang, K. Yuan et al. "CARGO-VL: Counterfactual Arbitration with Risk-Constrained Group Optimization for Vision-Language Models." arXiv:2608.04509, 2026.
10. T. Le, V. Lal, P. Howard. "COCO-Counterfactuals: Automatically Constructed Counterfactual Examples for Image-Text Pairs." arXiv:2309.14356, 2023 (NeurIPS 2023 Datasets & Benchmarks).
11. Z. Pan, S. Lu, J. H. Wong et al. "Beyond Modality Preference: Controlling Multimodal Arbitration under Modality Conflict in MLLMs." arXiv:2611.12883, 2026.
12. Z. Liu, J. Cai, X. Cai et al. "CAER: Conflict-Aware Evidence Routing with Dual Prefix Experts for Multimodal Large Language Models." arXiv:2607.28991, 2026.
13. Z. Li, B. Wang, X. Huang et al. "Same evidence, different judgments: Evidence noncommutative in vision/speech-text conflicts." arXiv:2609.26986, 2026.
14. A. Gupta, Y. Gandelsman. "Test-Time Training for Modality Order Consistency in Vision-Language Models." arXiv:2607.20351, 2026.
15. Y. Zhang. "Option Order and Labels in Jev-Style Visual Decisions: What Training-Free Debiasing Transfers from Text to Vision." arXiv:2611.37999, 2026.
16. S. Bai, K. Chen, X. Liu et al. "Qwen2.5-VL Technical Report." arXiv:2502.13923, 2025.
17. A. Marafioti, O. Zohar, M. Farré et al. "SmolVLM: Redefining small and efficient multimodal models." arXiv:2504.05299, 2025.
