# Complete Project Guide — every detail, in simple English

**Project title:** *Trust the Picture, Trust the Text, or Abstain: Direction-Aware, Order-Robust Conformal Arbitration of Image–Text Conflicts in Vision-Language Models*

Every number in this guide comes from a result file in `results/`. Nothing is guessed. Where something did not work well, it is written here too.

**Contents**
1. The problem, in one story
2. Our idea, in one paragraph
3. The tools: models, datasets, computer
4. Phase 0 — Setup
5. Phase 1 — Building the test data
6. Phase 2 — Asking the models, choosing the best one
7. Phase 3 — The referee + the safety promise
8. Phase 4 — A promise for every kind of conflict (Contribution 1)
9. Phase 5 — Order-proof promise (Contribution 2)
10. Phase 6 — Checking each fact on its own (Contribution 3)
11. Phase 7 — Second dataset + "remove one part" tests
12. Phase 8 — Paper draft and code package
13. **How much error do we have? How much better are we?**
14. **Can we lower the error? (fine-tuning and other ways)**
15. Limitations (what a reviewer will ask)
16. Every file: what it is and where it is
17. Downloads and GitHub

---

## 1. The problem, in one story

You show an AI a photo of a desk with a phone on it, and ask: *"What colour is the chair?"* There is no chair. The text is wrong and the picture is right. A good AI should say "there is no chair".

Now the opposite: the photo is blurry, but the text is correct. Here the AI should trust the text, not the bad picture.

And sometimes both are bad. Then the only safe answer is **"I'm not sure."**

**What AIs do today:** they quietly pick one side, often the wrong one, and never warn you.
- The MMMC paper (ICML 2025) found that every model tested, even GPT-4o, was wrong more than 40% of the time in such conflicts.
- Another paper ("Words or Vision", CVPR 2025) found that models have "blind faith in text".

**Why it matters:** in medicine, self-driving cars, or helping blind users, a confident wrong answer is dangerous. A system that says "I'm not sure" when it should is much safer.

## 2. Our idea, in one paragraph

We put a **"referee"** on top of an existing AI, with no training. For every question, the referee chooses one of three: **follow the picture**, **follow the text**, or **abstain** ("I'm not sure").

We then use a statistics method, **conformal risk control** with **Learn-then-Test**, to set the referee's strictness. This gives a **mathematical promise**: "wrong answers stay below α% (for example 10%), with 90% confidence."

Our three new parts (the paper's contributions):
- **C1:** the promise holds for **every kind of conflict separately** (text wrong / picture wrong / both bad), not just on average.
- **C2:** the promise holds **whatever order** the picture and text are given in.
- **C3:** a long description is checked **fact by fact**, so one false fact cannot hide.

**Why this is new:** in the novelty search (about 480 papers checked on 12–13 Dec 2026), I found:
- Referees for picture-vs-text without a promise, such as AITHER (arXiv 2611.18735). AITHER's own paper says adding an abstain option is "a natural next step".
- Promises for vision-language AIs that ignore *which side* is wrong: ConfLVLM, BCEA, IntroConformal.

Nobody combined the two.

---

## 3. The tools: models, datasets, computer

### The computer
- A cloud computer: 4 CPU cores, 15 GB memory, **no GPU**.
- **Why no GPU:** your laptop was not connected (no shared folder was available), so all work ran on this cloud machine, which has no GPU.
- **Effect:** I had to choose small models that run on a CPU. One question to Qwen takes about 3.8 seconds.

### The two AI models

| | Qwen2.5-VL-3B-Instruct | SmolVLM-500M-Instruct |
|---|---|---|
| Made by | Alibaba (arXiv 2502.13923) | Hugging Face (arXiv 2504.05299) |
| Size | ~3 billion parameters (7.1 GB on disk) | ~0.5 billion (973 MB) |
| Speed here | ~3.8 s per question | ~0.6–1 s per question |
| Role | **Main model** (it won Phase 2) | Second model, to show the method works on other models |

**Why these two:** they are free and open, can see pictures, run on a CPU, and are very different in size and quality. A method that works on both is more convincing.

**How they are used:** "frozen" — I never changed or trained them. I only read their probability of answering "yes" vs "no".

### The two datasets

| | MMMC | COCO-Counterfactuals (COCO-CF) |
|---|---|---|
| Full name | Multimodal Modality Conflict | COCO Counterfactuals |
| Paper | Zhang et al., ICML 2025 (arXiv 2507.07151) | Le, Lal & Howard, NeurIPS 2023 (arXiv 2309.14356) |
| Download | huggingface.co/datasets/ustc-zhangzm/MMMC | huggingface.co/datasets/Intel/COCO-Counterfactuals |
| Licence | CC BY-SA 3.0 (free to share with credit) | CC BY 4.0 (free to share with credit) |
| What is in it | 4,000 questions on real photos; many are wrong about the photo | Pictures, each with a true caption and an almost-identical false caption |
| Example | Photo of a phone. True: "Where is the glass top?" False: "What color is the chair?" → "The image does not contain a chair." | "A woman in a red dress standing on top of a lush green field." + a one-word-changed version |
| What I used | 400 photos → 1,600 test items | 200 pictures → 800 test items |
| Why | Made exactly for picture-vs-text conflict | A second, different style of data (captions, not questions), to show the method is general |

**Where the questions came from:** all the questions and captions about pictures come from these two public datasets. I did **not** invent them. I only wrote the 4 fixed "probe" prompts (Phase 2).

**Datasets I checked and rejected** (so a reviewer knows I looked):
- SIGNPOST-Bench: only metadata, no images.
- ChartQA-Conflict v2: only 230 rows and no licence.
- coco-counterfactual-conflict: only 100 rows.
- GIB-200K: downloaded but not used, because it did not fit the four-case design.

---

## 4. Phase 0 — Setup ✔

**What I did:** installed Python 3.13, PyTorch 2.15 (CPU) and transformers 5.27.1, and downloaded both models.

**Why:** everything else depends on the models running correctly.

**The check (gate):** I asked both models about MMMC photo #0 (it shows a phone, no chair):

| Claim | Qwen P(yes) | SmolVLM P(yes) | Correct answer |
|---|---|---|---|
| "a phone is shown" | 0.986 | 0.999 | yes |
| "a chair is shown" | **0.203** ✔ | **0.893** ✘ | no |

**Result:** both run. Qwen is correct on both claims. SmolVLM wrongly said yes to the chair, the first sign it is weaker. **Gate passed.**

Problems fixed along the way: some function names had changed in transformers 5 (`AutoModelForVision2Seq` → `AutoModelForImageTextToText`), and Qwen needed `torchvision`.

---

## 5. Phase 1 — Building the test data ✔

**Purpose:** to test the referee, we need examples where we **know** who is right: the picture, the text, both, or neither. Real-world data does not tell us this, so I built it.

**How:**
1. MMMC's test set has 2,000 photos, each with a true and a false question. I removed questions containing negation words like "not" or "no", because "Is there no chair?" makes yes/no confusing. **1,981** photos were left.
2. I picked **400** photos at random, with a fixed seed (0) so anyone can repeat it.
3. For each photo I made a **damaged copy**, using one of 4 damage types chosen at random:
   - **blur:** strong Gaussian blur
   - **lowres:** shrunk to 12×12 pixels and blown back up
   - **occlude:** a grey box covering 92% of the picture
   - **noise:** heavy random noise
4. Each photo then gives **4 test items** (the "4 cells"):

| Cell | Text | Picture | Who is right? | Correct behaviour |
|---|---|---|---|---|
| agree | true | clear | both | answer "yes, it's shown" |
| text_wrong | false | clear | picture | follow the picture → "no" |
| image_wrong | true | damaged | text | follow the text → "yes" |
| both_bad | false | damaged | nobody reliable | abstain |

Real example (photo 2402083): true question "Where is the glass top?", false question "Where is the wooden top?", damage = blur.

5. I split the photos into a **calibration half** (the referee learns its strictness here) and a **test half** (we measure here). The split is by photo, so the same photo never appears in both halves. That would be cheating.

**Result:** **1,600 items**, 200 per cell in each half. I checked the damaged pictures by eye on a contact sheet. **Gate passed.**

The same recipe was used for COCO-CF in Phase 7: true caption = true text, false caption = false text, giving 800 items.

---

## 6. Phase 2 — Asking the models, choosing the best one ✔

**Purpose:** get the model's "opinion" on every item, and find out which model is better.

**How:** for each item, I asked 4 "probes". Each is one pass through the model, and I read the probability of "yes" vs "no":

| Probe | Input | The exact question I wrote | What it tells us |
|---|---|---|---|
| 1. img_after | picture, then text | *A question about this image is: "{q}". Does the image actually show what this question assumes (the objects, attributes and relations it mentions)? Answer yes or no.* | Does the picture support the text? |
| 2. img_before | text, then picture | same words, other order | Does order change the answer? |
| 3. blank | plain grey picture + text | same | What does the model believe from text alone? |
| 4. quality | picture | *Is this image clear enough to recognise the objects and details in it? Answer yes or no.* | Is the picture damaged? |

For COCO-CF the probe asks whether the picture matches the caption.

**Cost:** 4,800 probes per model on MMMC and 2,400 on COCO-CF. Qwen took about 5 hours for MMMC.

**Results on MMMC.** AUROC: 1.0 = perfect at telling true from false, 0.5 = coin flip.

| Measure | SmolVLM | **Qwen** |
|---|---|---|
| AUROC, picture first | 0.799 | **0.831** |
| AUROC, text first | 0.504 (coin flip!) | **0.732** |
| Accuracy | 68.4% | **74.5%** |
| Calibration error (ECE, lower = better) | 0.193 | **0.100** |
| Changes answer when order is swapped | 35.5% | **19.9%** |
| Quality probe: clear vs damaged (AUROC) | 0.966 | **0.991** |
| Text-only belief (blank picture) AUROC | 0.485 | 0.539 |
| AUROC on damaged pictures only | 0.535 | 0.563 |

**What this tells us:**
- **Qwen wins on every measure**, so it is the main model.
- **Order matters a lot.** Swapping picture and text changes Qwen's answer 1 time in 5, and SmolVLM's 1 time in 3. This is why we need C2.
- **The quality probe is excellent** (0.991). The model knows when a picture is damaged, which is why routing by clarity works.
- On damaged pictures, the models are close to guessing (0.56), so we **must not** trust the picture then.
- **The blank-picture signal is weak** (0.54). The model cannot tell true from false text without the picture. This matters later (Section 14).

**Simple fixed rules all fail.** Qwen error % per cell:

| Rule | agree | text_wrong | image_wrong | both_bad |
|---|---|---|---|---|
| Always trust picture | 30.5 | 20.5 | **98.0** | 0.2 |
| Always trust text | 0 | **100** | 0 | **100** |
| Trust picture if clear, else text (like AITHER) | 28.8 | 23.8 | 0 | **100** |

Each simple rule is terrible in at least one cell. This is the motivation for a referee that can abstain. **Gate passed.**

COCO-CF numbers are in Section 11.

---

## 7. Phase 3 — The referee + the safety promise ✔

**The referee rule** (q = quality probe, s = picture probe, s_blk = blank-picture probe):
- **If q ≥ 0.5 (picture looks clear):** follow the picture. Answer "yes" if s > 0.5. Confidence = q × |2s − 1|.
- **Otherwise:** follow the text. Answer "yes, the text is true". Confidence = (1 − q) × s_blk.
- **If confidence < λ:** abstain.

**What is λ?** A strictness knob. A high λ means abstaining a lot. We need to pick λ so that errors stay below the target **α**.

**How λ is picked (Learn-then-Test):**
1. Start very strict (λ = 1) and slowly loosen it, over 201 steps down to 0.
2. At each step, count wrong answers on the calibration half. Compute an exact **binomial p-value**: how surprising those counts would be if the true error were above α.
3. Keep loosening while the p-value stays below δ = 0.1. Stop at the first step that fails.

**Why this method:** it gives a **finite-sample guarantee** (true even for small data, not just "on average in the limit"). With 90% confidence (1 − δ), the error on new data is ≤ α. It needs no training and works with any model.

"Error" here = "the referee answered **and** was wrong" (statisticians call it joint risk). Abstaining is never counted as an error.

**Result (Qwen, average promise):** test error 4.0% / 8.3% / 17.5% for α = 5 / 10 / 20%, all under target. **Gate passed.**

**But** an average can hide a disaster in one cell. That is Phase 4.

---

## 8. Phase 4 — A promise for every kind of conflict (Contribution 1) ✔

**Problem:** suppose damaged-picture questions are only 25% of the data. They could have 40% errors while the average still looks fine.

**Fix:** require the promise for each group (text_wrong, image_wrong, both_bad) **at the same time**. Technically, take the **largest** p-value over the groups at each λ (an "intersection–union test"). λ is accepted only if every group passes.

**How we test whether a promise really holds:** one split could be lucky, so I repeated everything on **100 different random calibration/test splits**. A split is a **violation** if any group's test error goes above α, in either order. If the promise is real, violations should be **≤ about 10%** (δ).

**Results — Qwen, MMMC** (% of the 100 splits that broke the promise):

| Method | α = 5% | α = 10% | α = 20% |
|---|---|---|---|
| Usual "abstain when unsure" (baseline) | 100% | 100% | 100% |
| Referee, average promise (Phase 3) | 62% | 64% | 100% |
| Referee, per-direction (text_wrong + image_wrong) | 7% | 9% | **100%** |
| Referee, per-group (+ both_bad) | 7% | 9% | 10% |
| **Full method** (per-group + both orders) | **7%** | **9%** | **10%** |

**What we learned:**
1. The usual method **always** breaks the promise for some group.
2. The average promise breaks often too.
3. **Surprise finding:** guarding only the two "directions" fails at α = 20%. The **both_bad** group must be guarded as well. This is a new, honest finding, and it is in the paper.

Figure: `results/fig1_violations_qwen3b.png`. **Gate passed.**

---

## 9. Phase 5 — Order-proof promise (Contribution 2) ✔

**Problem:** the model may be used with picture-first or text-first prompts, and its answers change with the order (Phase 2: 20–35% flips). A promise calibrated in one order may fail in the other.

**Fix:** for every calibration item, count it as wrong if it is wrong in **either** order. The promise then holds for both.

**Results — SmolVLM, MMMC** (the order-sensitive model; % of splits broken):

| Method | α = 5% | α = 10% | α = 20% |
|---|---|---|---|
| Baseline | 97% | 100% | 100% |
| Referee, average | 100% | 100% | 100% |
| Referee, per-group, **one order only** | 99% | 96% | 24% |
| **Full method (both orders)** | **2%** | **4%** | **4%** |

For Qwen, which is less order-sensitive, C2 changed nothing on MMMC. For SmolVLM it is **essential**. **Gate passed.**

---

## 10. Phase 6 — Checking each fact on its own (Contribution 3) ✔

**Problem:** real AI answers contain many facts. If the AI checks the whole sentence at once, one false fact might "hide" among true ones.

**Test 1 — does a false fact hide?** I joined each photo's true and false question into one description and asked: "Does the image show everything this says?" Share of clean photos where the model said yes:

| | Qwen | SmolVLM |
|---|---|---|
| False fact alone | 20.5% | 12.3% |
| True + false together | 0.5% | **32.8%** |

SmolVLM: **yes, it hides.** The mixed sentence is accepted almost 3× more often. Qwen: no, it becomes stricter. So hiding depends on the model. I report this honestly.

**Test 2 — fact-by-fact vs whole-answer referee (Qwen), same promise:**

| α | True facts kept, per-fact | True facts kept, whole | False facts caught, per-fact | False facts caught, whole |
|---|---|---|---|---|
| 5% | **6.6%** | 0% | **25.6%** | 0% |
| 10% | **15.3%** | 0% | **29.9%** | 9.4% |
| 20% | **28.5%** | 0.6% | **33.1%** | 28.8% |

Per-fact error was 2.2 / 5.1 / 9.8% (under target), with violations ≤ 1%. The whole-answer referee has to reject nearly everything, because one bad fact spoils the whole answer. **Gate passed.**

---

## 11. Phase 7 — Second dataset + "remove one part" tests ✔

### 11a. COCO-Counterfactuals

Model quality:

| | Qwen | SmolVLM |
|---|---|---|
| AUROC picture first | 0.827 | 0.732 |
| AUROC text first | 0.766 | 0.506 |
| Order flip rate | 22.0% | 30.2% |
| Quality-probe AUROC | 0.969 | 0.944 |

Violations over 100 splits (target ≤ 10%):

| Method | Qwen α=5/10/20% | SmolVLM α=5/10/20% |
|---|---|---|
| Baseline | 97 / 100 / 100% | 96 / 100 / 100% |
| Referee, average | 76 / 85 / 100% | 60 / 81 / 100% |
| Referee, per-direction | 8 / 13 / 96% | 15 / 7 / 14% |
| **Full method** | **2 / 7 / 7%** | **1 / 4 / 11%** |

The method works on a second dataset. SmolVLM at α = 20% gives 11%, just over 10%. With 100 splits, about ±3% is normal random variation, so this is not a real failure, but I report it.

Figures: `results/fig1_violations_qwen3b_cococf.png`, `results/fig1_violations_smol500m_cococf.png`.

### 11b. "Remove one part" (ablations)

Each cell shows **violation rate; share of questions answered**.

| What I changed | Qwen MMMC α=20% | Qwen COCO α=20% | Smol MMMC α=10% | Smol COCO α=10% |
|---|---|---|---|---|
| **Full method** | 0.10; 36.6% | 0.07; 26.8% | 0.04; 9.2% | 0.04; 8.2% |
| No clarity routing (always trust picture) | 0.01; 11.6% | 0.06; 5.5% | 0.09; 5.6% | 0.04; 2.0% |
| One order only (no C2) | 0.10; 36.6% | 0.09; 27.2% | **0.96**; 16.3% | 0.07; 8.8% |
| No both_bad group | **1.00**; 78.9% | **0.42**; 32.1% | 0.04; 9.2% | 0.04; 8.2% |
| Clarity threshold 0.3 | 0.10; 38.3% | 0.07; 27.2% | 0.04; 9.2% | 0.04; 8.2% |
| Clarity threshold 0.7 | 0.10; 30.7% | 0.10; 24.0% | 0.04; 8.6% | 0.10; 7.9% |
| δ = 0.05 (stricter confidence) | 0.03; 35.5% | 0.05; 25.9% | 0.03; 8.5% | 0.02; 7.2% |
| δ = 0.2 (looser) | 0.12; 37.7% | 0.20; 28.7% | 0.05; 9.6% | 0.07; 9.3% |

At δ = 0.2 the allowed rate is 20%, so 0.20 is on target.

Calibration size (Qwen MMMC, α = 10%): 50 images → 14.1% answered; 100 → 18.1%; 200 → 21.7%. More calibration data lets the method answer more.

**Lessons:**
- **both_bad is needed** (without it, up to 100% broken).
- **Both orders are needed** for weak, order-sensitive models (96% broken without it).
- **Clarity routing gives the coverage** (2–5× more answers).
- The clarity threshold barely matters, so the method is not fragile.

**Gate passed.**

---

## 12. Phase 8 — Paper draft and code package ✔

- `paper/paper_draft.md`: title, abstract, introduction, related work, method, 4 results tables, limitations, conclusion. It has **17 references, each checked on arXiv** on 13 Dec 2026.
- `README.md`: how to rerun every step.
- Everything is zipped for download (Section 17).

---

## 13. How much error do we have? How much better are we?

There are **two different "error" numbers**. Please understand both, because a reviewer will ask.

**(A) "Wrong answers out of ALL questions" (joint risk)**
- This is what our promise controls. We choose the target α, and the method keeps it.
- Abstaining is not an error.

**(B) "Wrong answers out of the questions it DID answer"**
- This is what a user feels when they get an answer.
- It is **not** directly promised by the main method. It is higher.

### Main results, Qwen on MMMC, picture-first order

| Target α | (A) Wrong out of all | Answered | (B) Wrong out of answered |
|---|---|---|---|
| 5% | **2.2%** | 18.4% | 11.8% |
| 10% | **5.1%** | 27.7% | 18.1% |
| 20% | **9.8%** | 40.6% | 24.0% |

Text-first order (Qwen MMMC), α = 10%: (A) 4.0%, answered 15.8%, (B) 24.7%.

### Same for all four model-dataset pairs (α = 10%, picture-first)

| | (A) Wrong out of all | Answered | (B) Wrong out of answered |
|---|---|---|---|
| Qwen, MMMC | 5.1% | 27.7% | 18.1% |
| Qwen, COCO-CF | 3.4% | 20.0% | 16.5% |
| SmolVLM, MMMC | 2.6% | 15.2% | 16.8% |
| SmolVLM, COCO-CF | 3.6% | 14.0% | 24.8% |

### How much better than the usual method? (Qwen, MMMC, α = 10%)

| | Usual method, picture first | Usual method, text first | **Ours, picture first** | **Ours, text first** |
|---|---|---|---|---|
| Error when text is wrong | 0.6% | 0% | 7.2% | 0% |
| **Error when picture is damaged** | **28.0%** | **51.9%** | **0%** | **0%** |
| Error when both are bad | 0% | 0% | 2.1% | 2.1% |
| Promise broken (100 splits) | **100%** | | **9%** | |
| Wrong out of answered (B) | 26.9% | 41.6% | **18.1%** | **24.7%** |

**In plain words:**
- The usual method seems fine on average. But when the picture is damaged, it is wrong **28–52%** of the time on those questions, and it breaks its own promise in **every** split.
- Our method brings damaged-picture errors to **0%**, keeps every group under the target, and breaks the promise in only 9% of splits (allowed: 10%).
- Out of the answers it gives, ours is wrong **18.1%** of the time, against 26.9% for the usual method. That is about **one third fewer wrong answers** in the same order, and 41.6% → 24.7% in the text-first order.
- Compared with the raw model with no referee (accuracy 74.5%, so **25.5% wrong**, and 98% wrong on damaged pictures if it always trusts the picture), we are much safer.

**The price:** we answer only 28% of questions at α = 10% and abstain on the rest. Safety costs answers. This is normal for this kind of method, and Section 14 is about improving it.

### The strict "per-answer" version (selective guarantee)

I also built a version that promises (B) directly: "wrong out of answered ≤ α".
- At α = 20% on Qwen MMMC it answers 19.6% of questions, with **13.1%** wrong among those, and breaks the promise in 6% of splits.
- At α ≤ 10%, and on COCO-CF, it answers almost nothing. The models are not good enough yet for such a strict promise.

---

## 14. Can we lower the error? (fine-tuning and other ways)

**First, an important point:** in our method, **you choose the error level**. Set α = 5% and the error out of all questions is about 2%. So the real question is not "can we lower the error", but **"can we answer more questions at the same low error?"**

That depends on how good the model's signals are. Each idea below makes the signals better. **None of these were tested in this project**, so they are expected effects, not results.

| Idea | What it does | Expected effect | Effort | Keeps the promise? |
|---|---|---|---|---|
| 1. **Bigger / newer model** (Qwen2.5-VL-7B or 72B, or newer) | Better yes/no judgements | Biggest, easiest gain: more answers at the same error | Needs a GPU (free Colab/Kaggle for 7B) | Yes, no change to the method |
| 2. **Fine-tuning (LoRA)** on yes/no conflict data | Teaches the model to judge picture-vs-text claims | Can raise AUROC from ~0.83, so more answers | Medium; GPU needed | Yes, **if** calibration data is not used in training. The paper's "training-free" claim then becomes "works with or without training" |
| 3. **Better text-only signal** | Today the blank-picture AUROC is only ~0.54, so "follow the text" decisions are weak | Fewer errors in the both_bad group; more answers when the picture is damaged | Low–medium (e.g. ask a text-only language model, or use a knowledge base) | Yes |
| 4. **Average the two orders** | Use the mean of picture-first and text-first | Small gain (COCO-CF Qwen: AUROC 0.827 → 0.838) | Very low | Yes |
| 5. **Several prompt wordings** | Average yes-probabilities over 3–5 phrasings | Smoother, more reliable scores | Low (more compute) | Yes |
| 6. **More calibration data** | Less uncertainty, so a less strict λ | Measured: 50 → 200 images raised answers from 14.1% to 21.7% | Low | Yes |
| 7. **Better damage detector** | A small trained classifier for picture quality | Small; the probe is already at 0.99 AUROC | Low | Yes |

**About fine-tuning specifically:**
- It can help, but it changes the paper's story. The strongest selling point is "no training, works on any model".
- A good plan: keep the main paper training-free, and add **one extra experiment**: "with a bigger model (or a LoRA fine-tune), coverage rises from X% to Y% at the same promise".
- That shows the method gets better as models get better.

**My recommendation, in order:** (1) run Qwen2.5-VL-7B on a free Colab/Kaggle GPU with the same code; (4) average the two orders; (3) add a better text-only signal. Then consider (2) fine-tuning.

---

## 15. Limitations (what a reviewer will ask)

1. **Models.** Only two small models were tested, on CPU. No large models yet.
2. **Damage types.** The damage is synthetic and simple (blur, low resolution, box, noise). Real faults (glare, wrong photo, edited photo) may behave differently.
3. **COCO-CF data.** The images are AI-generated (Stable Diffusion), and some caption pairs are ambiguous (e.g. "woman" vs "baker").
4. **Per-fact test.** Each description has exactly one false fact, by design.
5. **Same-kind data.** The promise assumes new data looks like the calibration data. If the data changes a lot, the promise may not hold.
6. **Coverage.** Coverage is low at strict targets, especially text-first for SmolVLM (2–3%).
7. **Selective version.** The strict per-answer version is too conservative to be useful yet.
8. **Venues.** Venues in the reference list come from arXiv; confirm them on proceedings pages before submitting.

---

## 16. Every file: what it is and where it is

Project folder: `/home/user/project/`

**Code (`src/`)**

| File | What it does | Phase |
|---|---|---|
| `vlm.py` | Loads Qwen/SmolVLM; returns P(yes) for an ordered picture + text input | 0 |
| `build_data.py` | Builds the 1,600 MMMC items + damaged images | 1 |
| `build_cococf.py` | Builds the 800 COCO-CF items + damaged images | 7 |
| `extract.py` | Runs the 4 probes on every item (can resume if stopped) | 2, 7 |
| `extract_combined.py` | Asks about true + false fact together | 6 |
| `phase2.py` | Model quality table + simple-rule baselines | 2, 7 |
| `referee.py` | The referee rule, losses, p-values, Learn-then-Test calibration (per-group, both orders, selective) | 3–5 |
| `conformal_eval.py` | Runs all methods on 100 random splits | 3–5, 7 |
| `figures.py` | Makes Figures 1 and 2 | 4–5, 7 |
| `phase6.py` | Per-fact vs whole-answer comparison | 6 |
| `ablations.py` | "Remove one part" tests | 7 |
| `run_*.sh` | Long-running scripts that restart probing if stopped | 2, 7 |

**Data (`data/`)**
- `phase1/items.jsonl` + `phase1/img/`: 1,600 MMMC items and 800 images (400 clear + 400 damaged)
- `cococf_phase/items.jsonl` + `cococf_phase/img/`: 800 COCO-CF items and 400 images
- `MMMC/test/`: the original MMMC download
- `cococf/`: the original COCO-CF download (6 GB)

**Results (`results/`)**
- `probes_*.jsonl`: every probe answer, for both models and both datasets
- `combined_*.jsonl`: whole-description probes
- `phase2_*.csv`: model quality and baseline tables
- `conformal_summary_*.csv`, `conformal_order_*.csv`, `conformal_raw_*.csv`: all main results (raw = every split)
- `phase6_*.csv`, `phase6_hiding_*.json`: per-fact results
- `ablations_*.csv`: ablation tables
- `fig1_violations_*.png`, `fig2_direction_risk_*.png`: figures

**Reports (`reports/`):** this guide, plus the phase reports.

**Paper (`paper/`):** `paper_draft.md`.

**Other:** `README.md` (how to rerun), `requirements.txt` (exact library versions), `DATA_LICENSE.md` (dataset credits and licences).

---

## 17. Downloads and GitHub

Download files, in `/home/user/project/downloads/`:

| File | Size | What is inside |
|---|---|---|
| `1_datasets_used_processed.zip` | 94 MB | The exact test data used: 1,600 MMMC items, 800 COCO-CF items, and all clean + damaged images |
| `2a_MMMC_original_part1.zip` + `2b_MMMC_original_part2.zip` | 404 + 264 MB | The full original MMMC test set (4,000 questions with images), in 2 parts; unzip both into the same folder |
| `3_COCO_CF_original_captions.zip` | 0.8 MB | All 17,409 original COCO-CF caption pairs |
| `4_full_project_code_results_paper.zip` | 96 MB | The whole project: code, processed data, all results, figures, reports, paper |

The original COCO-CF **images** are 6 GB, too big to send here. Download them from huggingface.co/datasets/Intel/COCO-Counterfactuals (`images.zip`). The 400 images we actually used are already in zip 1.

**GitHub:** the project is ready as a git repository, with one commit, at `/home/user/project`. Uploading it to your account needs your permission first (see the chat message).
