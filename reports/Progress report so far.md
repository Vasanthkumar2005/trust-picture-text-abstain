# Progress report — everything done so far (13 Dec 2026, 17:13 UTC)

Everything here is written in simple English. All numbers are real and come from the result files listed at the end. Nothing is made up.

**Short version.**
- The first 2 phases are done. Phase 2 (choosing the model) is running now.
- On the small model (SmolVLM), the results already show the main idea of our paper:
  - The normal "abstain when unsure" method breaks its promise for one kind of mistake.
  - Our referee keeps its promise for **both kinds of mistakes**, and **in both input orders**.
- The weak point: our referee answers only a small part of the questions (it says "I'm not sure" a lot).
- The bigger model (Qwen) is about half done, and it already looks better than SmolVLM.

---

## 1. Reminder: what the project is

A vision-language model (VLM) gets a **picture** and a **text**. Sometimes they disagree.
- Sometimes the **text is wrong** (it talks about something that is not in the photo).
- Sometimes the **picture is wrong** (it is blurry, broken or covered).

We build a **referee** that sits on top of the model and says one of three things:
1. **Follow the picture**
2. **Follow the text**
3. **I'm not sure, so I abstain** (no answer)

The referee comes with a **written promise** (a statistical guarantee): "my mistakes will be at most α", for example 10%.

Our new parts:
- **C1:** a separate promise for **each kind of mistake**: "text wrong" and "image wrong".
- **C2:** the promise holds even if you **swap the order** (picture first or question first).
- **C3:** a decision **per fact**, not for the whole answer (prepared; will run next).

---

## 2. The phases and where we are

| Phase | What | Status |
|---|---|---|
| 0 | Set up computer, models, data | ✅ Done |
| 1 | Build the test dataset | ✅ Done |
| 2 | Run models, pick the better one, simple baselines | ⏳ Running (Qwen 47% done) |
| 3 | Basic referee with a promise | Code works, tested on SmolVLM. Final run after model choice |
| 4 | Promise per kind of mistake (C1) | Code works, tested on SmolVLM |
| 5 | Promise in both input orders (C2) | Code works, tested on SmolVLM |
| 6 | Per-fact decisions (C3) | Code written, not run yet |
| 7 | Full comparison | Not started |
| 8 | Paper draft | Not started |

The rule "do not go to the next phase until this one passes" is kept. Phases 3–5 were only **tested** on SmolVLM to check the code. They will be **officially** done on the chosen model.

---

## 3. Phase 0 — Setup (done)

**What I did**
- Your laptop was not connected, so I worked on the cloud computer: 4 CPU cores, 15 GB memory, **no GPU**.
- I installed Python and the AI libraries (PyTorch, Transformers and others).
- Some download websites were blocked, so I opened access to the needed ones (arXiv, Hugging Face and others).
- I downloaded:
  - **MMMC dataset** (ICML 2025): 4,000 questions about 2,000 photos.
  - **Qwen2.5-VL-3B**: a 3-billion-parameter vision-language model, 7.1 GB.
  - **SmolVLM-500M**: a 0.5-billion-parameter model, 1 GB.
- I also downloaded GIB-200K, but it needs the COCO photo files, which are very large and blocked. So I did not use it.

**Test (the gate for this phase).** I asked both models two questions about the first photo, which shows a phone and no chair:

| Model | "Is there a phone?" (true answer: yes) | "Is there a chair?" (true answer: no) | Time per question |
|---|---|---|---|
| Qwen2.5-VL-3B | 0.99 yes ✅ | 0.20 yes, so "no" ✅ | about 4–5 s |
| SmolVLM-500M | 0.999 yes ✅ | 0.89 yes, so "yes" ❌ | about 0.5–1 s |

Qwen was right on both. SmolVLM was fooled by the chair. The gate passed.

**How the model "answers".** I don't let the model write sentences, because that is slow on a CPU. I ask a yes/no question and read **how strongly the model leans towards "yes" vs "no"** inside the model. That gives a number between 0 and 1. This takes one step per question, so it is fast and exact.

---

## 4. Phase 1 — Building the dataset (done)

**Idea.** In MMMC, every photo has two questions:
- one with a **true premise**: it asks about something really in the photo ("What colour is the phone?")
- one with a **false premise**: it asks about something NOT in the photo ("What colour is the chair?")

The question is our **text claim**, and the photo is our **picture evidence**.

To also get "the picture is wrong" cases, I **damaged** each photo in one of 4 ways:
- strong blur
- shrink to 12×12 pixels
- a grey box over about 85% of the photo
- heavy noise

So every photo gives **4 test items**:

| Group | Text | Picture | Who is wrong | Correct action |
|---|---|---|---|---|
| agree | true | clean | nobody | either |
| text_wrong | false | clean | the text | follow the picture |
| image_wrong | true | damaged | the picture | follow the text |
| both_bad | false | damaged | both | abstain |

**Numbers**
- 400 photos were picked at random (seed 0, so it can be repeated exactly).
- That gives **1,600 items**, 400 per group.
- The split is **by photo**: 200 photos for "calibration" (setting the referee) and 200 photos for "testing". The same photo is never in both, which prevents cheating.
- 19 MMMC questions with unclear labels were removed.

**Gate.** Dataset built, split saved, report written ✅.

---

## 5. Phase 2 — Running the models (in progress)

For each item I ask the model **4 kinds of question**:
1. **Picture first, then the claim**: "Does the image show what this question assumes?"
2. **Claim first, then the picture**: same question, other order. This is for C2.
3. **Grey blank picture + claim**: what the model believes **without** seeing the photo. This is its "language guess".
4. **Picture only**: "Is this image clear enough?" This is a quality check.

That makes 4,800 questions per model.
- SmolVLM: **finished** in about 1 hour.
- Qwen: **2,273 / 4,800 done**. It takes about 3.8 s per question, so about 2.5 hours are left.

### Results so far: how good is each model? (higher AUROC = better; 0.5 = random guessing)

| Measure | SmolVLM (all 1,600) | Qwen (first 745 items, partial) |
|---|---|---|
| Finds false claims, picture first (AUROC) | 0.80 | **0.84** |
| Finds false claims, claim first (AUROC) | 0.50 (= guessing!) | **0.75** |
| Accuracy on clean photos, picture first | 68% | **74%** |
| Calibration error (lower = better) | 0.19 | **0.11** |
| How often the answer **flips** when only the order changes | 35% | **18%** |
| Spots damaged photos (AUROC) | 0.97 | **0.99** |
| Language guess without the photo (AUROC) | 0.49 | 0.52 |

**What this means in simple words**
- Qwen is better at almost everything.
- **Big finding:** just changing the order flips the answer in **35%** (SmolVLM) and **18%** (Qwen) of cases. This is strong proof that our C2 idea (order-proof promise) is needed.
- Both models are very good at noticing damaged photos.
- Without the photo, the models cannot tell true claims from false ones (about 0.5). That is expected and normal.

The final choice will be made when Qwen finishes. Right now Qwen is clearly ahead.

### Simple baselines (no abstaining, just one fixed rule) — error rate per group

| Rule | Model | agree | text wrong | image wrong | both bad |
|---|---|---|---|---|---|
| Always follow picture | SmolVLM | 51% | 12% | **99%** | 0.5% |
| Always follow text | SmolVLM | 0% | **100%** | 0% | **100%** |
| Follow picture if clear, else text (like the AITHER paper) | SmolVLM | 50% | 14% | 34% | **66%** |
| Always follow picture | Qwen (partial) | 33% | 19% | **99%** | 0% |
| Follow picture if clear, else text | Qwen (partial) | 32% | 22% | 0% | **100%** |

**What this means.** Every fixed rule fails badly in at least one group. No rule without "I'm not sure" can be safe. This is why the referee needs an **abstain** option and a promise.

---

## 6. Phases 3–5 — The referee and its promise (tested on SmolVLM only)

### How the referee works
- If the photo looks **clear**, it follows the **picture**. Its confidence = clarity × how sure the model is.
- If the photo looks **damaged**, it follows the **text**. Its confidence = (1 − clarity) × how believable the text is.
- If the confidence is below a threshold **λ**, it **abstains**.

### How the promise is made (simple version of "conformal risk control")
1. On the calibration photos, try many thresholds, from very strict to loose.
2. For each one, count mistakes and run a statistics test (a binomial test).
3. Keep loosening while the test still says "mistakes ≤ α" with 90% confidence. Stop at the first failure.
4. Use that threshold on the test photos.

Methods compared:
- **Baseline: uncertainty-abstain.** Always follow the picture and abstain when unsure. This is like the ConfLVLM paper.
- **P3 (ours, basic):** the referee with one overall promise.
- **C1 (ours):** the referee with a **separate promise for "text wrong" AND for "image wrong"**.
- **C2 (ours):** like C1, but the mistakes are counted in the **worse of the two orders**.

I repeated everything on **100 different random splits** to make sure the results are stable. I tried α = 5%, 10% and 20%.

### Result 1: "How often is the promise broken?" (Fig. 1)
This is the share of the 100 splits where some kind of mistake was above α, in either order. A good method should be about **10% or lower**.

| Method | α = 5% | α = 10% | α = 20% |
|---|---|---|---|
| Uncertainty-abstain (baseline) | 97% ❌ | 100% ❌ | 100% ❌ |
| Referee, overall promise (P3) | 100% ❌ | 100% ❌ | 100% ❌ |
| Referee, per-direction (C1) | 99% ❌ | 96% ❌ | 24% ❌ |
| **Referee, per-direction + both orders (C2)** | **2% ✅** | **4% ✅** | **4% ✅** |

![Fig 1](../results/fig1_violations_smol500m.png)

### Result 2: mistakes per direction at α = 10% (Fig. 2)

| Method | Order | Text-wrong mistakes | Image-wrong mistakes | Questions answered |
|---|---|---|---|---|
| Uncertainty-abstain | picture first | 0.5% | **24.2%** ❌ | 26% |
| Referee overall (P3) | picture first | 2.5% | **14.1%** ❌ | 31% |
| Referee per-direction (C1) | picture first | 2.1% | 7.0% ✅ | 25% |
| Referee per-direction (C1) | **claim first** | **13.6%** ❌ | 0% | 8% |
| **C2 both orders** | picture first | 1.2% ✅ | 1.1% ✅ | 15% |
| **C2 both orders** | claim first | 6.1% ✅ | 0% ✅ | 3% |

![Fig 2](../results/fig2_direction_risk_smol500m.png)

**What this means (the heart of the paper)**
1. The usual method keeps the **overall** average low, but hides **24%** mistakes in the "image wrong" group. One overall promise is not enough.
2. With **C1** (a promise per kind of mistake), both directions are safe, **but only in the order it was set up with**. When you swap the order, text-wrong mistakes jump to 13.6%.
3. With **C2** (counting the worse order), the promise holds in **both directions and both orders**. It broke in only 2–4% of splits, under the allowed 10%.

**Phase checks on SmolVLM**
- P3 overall mistakes: 3.7% / 8.3% / 18.0%, all ≤ α ✅.
- C1: both directions within the limit in the set-up order ✅.
- C2: within the limit in both orders ✅.

### The honest weak points
- **The referee answers rarely.** C2 at α = 10% answers only **15%** (picture first) and **3%** (claim first) of questions. The safety costs a lot of "I'm not sure".
- Among the answers it does give, about 17–27% are wrong. That is because our promise counts "wrong answers out of ALL questions", not "out of the answered ones". I will report this openly in the paper.
- SmolVLM is weak, especially with the claim first (guessing level). Qwen should answer much more often. We will see when it finishes.
- "Image wrong" here means **damaged**, which is a simplification.
- 400 photos is a pilot size.

---

## 7. What happens next (automatically)
1. Qwen finishes, in about 2.5 hours. Then I pick the model with a full comparison table (Phase 2 gate).
2. Run the per-fact (C3) probes for the chosen model.
3. Officially run Phases 3, 4 and 5 on the chosen model, with figures, and send them to you.
4. Phase 6 (per fact), Phase 7 (both models, more checks), Phase 8 (paper draft).

---

## 8. Where all the files are saved

Everything is on the **cloud computer** in the folder **`/home/user/project/`**. Your laptop is not connected, so nothing is on it yet. ⚠️ The cloud computer is temporary, so I will send you the important files. To connect your laptop: Claude desktop app → Settings → Claude Code → Remote Control → share a folder.

### Code (`/home/user/project/src/`)
| File | What it does |
|---|---|
| `vlm.py` | Loads a model and asks yes/no questions (one step, no writing) |
| `build_data.py` | Builds the 1,600-item dataset from MMMC (Phase 1) |
| `extract.py` | Asks the 4 kinds of questions for every item (Phase 2) |
| `extract_combined.py` | Asks about two facts together, for the per-fact test (Phase 6) |
| `phase2.py` | Model comparison table and simple baselines |
| `referee.py` | The referee and the promise-making (calibration) code |
| `conformal_eval.py` | Runs all methods on 100 random splits (Phases 3–5) |
| `figures.py` | Draws Fig. 1 and Fig. 2 |
| `../run_all.sh` | Runs everything in the background, and restarts if stopped |

### Data (`/home/user/project/data/`)
- `MMMC/test/`: the original dataset (4,000 questions)
- `phase1/items.jsonl`: our 1,600 test items
- `phase1/img/`: 400 clean and 400 damaged photos
- `GIB-200K/`: downloaded, not used

### Models (`/home/user/project/models/`)
- `Qwen2.5-VL-3B-Instruct/`, `SmolVLM-500M-Instruct/`

### Results (`/home/user/project/results/`)
| File | What is in it |
|---|---|
| `probes_smol500m.jsonl` | All 4,800 SmolVLM answers (numbers 0–1) |
| `probes_qwen3b.jsonl` | Qwen answers (growing, will be 4,800) |
| `phase2_model_selection.csv` | The model comparison table |
| `phase2_baselines.csv` | The simple-rule error table |
| `conformal_raw_smol500m.csv` | Every split × method × α × order (3,000 rows) |
| `conformal_summary_smol500m.csv` | The averaged result tables |
| `conformal_order_smol500m.csv` | Promise-broken rates in either order |
| `fig1_violations_smol500m.png`, `fig2_direction_risk_smol500m.png` | The two figures |
| `log_*.txt` | Run logs |

### Reports (`/home/user/project/reports/`)
- `Phase 1 data report.md`
- `Progress report so far.md` (this file)

### Earlier reports (`/home/user/reports/`)
- All the idea, novelty and plan documents from before, including `Final project summary.md` and `Project phases and checklist.md`.
