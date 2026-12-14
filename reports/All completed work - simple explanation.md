# All completed work — simple explanation

## First: why you saw results for Phases 3–6

You are right that one report said "only Phases 0 and 1 are done". That was the **"Progress report so far"**, written at about **17:13 UTC on 13 Dec**. It was true at that time.

After that report, I kept working, and the remaining phases finished one by one:

| Time (13 Dec, UTC) | What finished |
|---|---|
| 14:32 | Phase 0 and Phase 1 (report: "Phase 1 data report") |
| 17:13 | "Progress report so far": Phases 0–1 done, Phase 2 still running |
| about 21:15 | Phases 2, 3, 4 and 5 done (report: "Phases 2-5 results") |
| about 23:38 | Phases 6 and 7 done (report: "Phases 6-7 results") |
| about 23:40 | Phase 8 done (paper draft and code package) |

In the old report, Phases 3–5 were marked **"tested on SmolVLM only, not official"**. They were made official later, on the Qwen model, and I only moved on after each phase passed its check.

**So today, all phases 0 to 8 are complete.** Everything below is finished work. Nothing is planned or guessed.

---

## Part A — The words you asked about

### What is a "VLM"?
A Vision-Language Model is an AI that looks at a picture and reads text, then answers. ChatGPT with images is one example.

### What is MMMC?
- **MMMC = Multimodal Modality Conflict.** It is a public dataset made by other researchers. Paper: *"Robust Multimodal Large Language Models Against Modality Conflict"*, Zhang et al., ICML 2025 (arXiv 2507.07151).
- It has **4,000 questions about real photos**. Many questions are on purpose **wrong about the photo**.
  - Real example from the data: a photo shows a phone, but no chair. The question is *"What color is the chair?"*. The correct answer is *"The image does not contain a chair."*
- This is exactly our problem: **the text says one thing, the picture says another**. Who should the AI trust?
- I downloaded it free from Hugging Face (the website where researchers share AI models and data).

### What is Qwen?
- **Qwen2.5-VL-3B** is a free, open AI model made by Alibaba (paper: arXiv 2502.13923).
- It can look at a picture and answer questions. "3B" means about 3 billion numbers inside it, so it is medium-small.
- It is the **better** of our two models. I chose it as the main model after testing (Phase 2).

### What is SmolVLM?
- **SmolVLM-500M** is a free, very small open model made by Hugging Face (paper: arXiv 2504.05299). ("Smol" is an internet word for "small".)
- It has about 500 million numbers, so it is 6 times smaller than Qwen and much faster, but weaker.
- I used it as the **second model**, to show the method works on more than one model.

### What is COCO-Counterfactuals (COCO-CF)?
- A second public dataset (Le, Lal & Howard, NeurIPS 2023, free licence CC BY 4.0).
- Each picture has one **true caption** and one almost-the-same **false caption**.
  - Real example: *"A woman in a red dress standing on top of a lush green field."* and a version with one thing changed.
- I used it to check that the method also works on different data.

---

## Part B — Where all the questions came from

I did **not** write the questions about the pictures myself. They come from the two public datasets:

1. **MMMC:** for each photo there is a **true question** (fits the photo) and a **false question** (does not fit the photo).
   - Real example: true *"Where is the glass top?"*, false *"Where is the wooden top?"*.
   - I took 400 photos, using a fixed random choice (seed 0) so anyone can repeat it.
2. **COCO-CF:** I took 200 pictures with their true and false captions.

I **did** write 4 short "probe" questions. These are the fixed ways I ask the AI. Each gives a "yes" probability:

| Probe | What is asked | Why |
|---|---|---|
| 1. Picture first | picture, then: *"Does the image actually show what this question assumes? Answer yes or no."* | Does the picture support the claim? |
| 2. Claim first | the same, but the text comes before the picture | Does the order change the answer? |
| 3. Blank picture | a plain grey picture + the claim | What does the AI believe from the text alone? |
| 4. Clarity | picture + *"Is this image clear enough to recognise the objects and details in it? Answer yes or no."* | Is the picture damaged? |

---

## Part C — Each completed phase

### Phase 0 — Setup ✔
- Installed Python tools and downloaded Qwen (7.1 GB) and SmolVLM (973 MB).
- **Check:** for the phone photo, the "phone" claim should get yes and the "chair" claim should get no.
  - Qwen: phone 0.986 (yes), chair 0.203 (no) → **correct**.
  - SmolVLM: phone 0.999, chair 0.893 → wrong on the chair. This was the first sign it is weaker.

### Phase 1 — Building the test data ✔
- For each photo I made **4 cases**:

| Case | Text | Picture |
|---|---|---|
| agree | true | clear |
| text wrong | false | clear |
| image wrong | true | damaged |
| both bad | false | damaged |

- To damage a picture I used one of 4 kinds: blur, very low resolution (12×12 pixels), a big grey box over it, or heavy noise.
- Result: **1,600 test items** from MMMC (400 photos × 4), split by photo into a "learning" half and a "testing" half.
- **Check:** equal numbers in each case; I looked at the damaged pictures by eye. Passed.

### Phase 2 — Running the models and choosing the best ✔
- I asked all 4 probes for every item: 4,800 questions per model. Qwen took about 3.8 seconds per question on this computer.

| Measure (MMMC) | SmolVLM | Qwen |
|---|---|---|
| Can tell true vs false text (AUROC; 1.0 = perfect, 0.5 = guessing), picture first | 0.799 | **0.831** |
| Same, claim first | 0.504 (guessing) | **0.732** |
| Accuracy | 68.4% | **74.5%** |
| Changes its answer when the order is swapped | 35.5% | **19.9%** |
| Can tell clear vs damaged pictures | 0.966 | **0.991** |

- **Qwen won** on every measure, so it became the main model.
- Simple fixed rules all fail somewhere. For example, "always trust the picture" is wrong **98%** of the time when the picture is damaged.

### Phase 3 — The basic referee ✔
- The referee decides: **follow the picture / follow the text / say "I'm not sure"**.
  - If the picture looks clear → trust the picture.
  - If not → trust the text.
  - If its confidence is too low → it says "I'm not sure".
- Then a math method called **conformal risk control** sets the confidence cut-off. It uses the learning half, so that the error rate stays below a target, called **α** (5%, 10% or 20%).
- **Check:** on average, the error stayed under the target (Qwen: 4.0 / 8.3 / 17.5%). Passed.

### Phase 4 — A promise for every type of conflict (our idea 1) ✔
- **Problem found:** an average can hide failures. With an average-only promise, the "damaged picture" cases were often bad.
- **Fix:** the promise must hold for **each** case group (text wrong, image wrong, both bad) at the same time.
- To test this, I repeated the whole experiment on **100 random splits**. A good method should break its promise in at most about **10%** of splits.

| Method (Qwen) | Breaks at α=5% | at 10% | at 20% |
|---|---|---|---|
| Usual "abstain when unsure" | 100% | 100% | 100% |
| Referee, average promise only | 62% | 64% | 100% |
| **Our method** | **7%** | **9%** | **10%** |

- **New finding:** guarding only "text wrong" and "image wrong" is not enough. The **"both bad"** group must be included too. Passed.

### Phase 5 — Order-proof promise (our idea 2) ✔
- The AI can give different answers when the picture comes first or the text comes first.
- **Fix:** calibrate on the **worse** of the two orders.
- SmolVLM with our full method: breaks only 2 / 4 / 4% of splits. The other methods break in 24–100%. Passed.

### Phase 6 — Checking each fact separately (our idea 3) ✔
- I joined one true and one false fact into one sentence and asked the AI about the whole sentence.
- SmolVLM said "yes" to the mixed sentence **32.8%** of the time, but only **12.3%** to the false fact alone. So the false fact "hides" inside the longer sentence.
- Qwen did not show this (0.5% vs 20.5%). I report this honestly.
- Checking **fact by fact** kept far more true facts. At α = 20%: **28.5%** of true facts kept, against **0.6%** when judging the whole sentence. Passed.

### Phase 7 — Second dataset and "remove one part" tests ✔
- **COCO-CF, 100 splits.** Breaks at α = 5 / 10 / 20%:
  - Qwen: 2 / 7 / 7%.
  - SmolVLM: 1 / 4 / 11%. The 11% is just above 10%, which is normal noise for 100 splits; I wrote it down honestly.
  - The usual method broke in 96–100%.
- **Removing one part at a time:**
  - Without "both bad" → Qwen breaks in up to **100%** of splits.
  - Without the order-proof part → SmolVLM breaks in **96%** of splits on MMMC.
  - Without the clarity check → still safe, but answers 2–5 times fewer questions.

### Phase 8 — Paper draft ✔
- I wrote a full first draft of the paper with real tables from these results.
- It has **17 references**, and I checked each one on arXiv, so none are fake.
- I also wrote a README and made a zip with all code, results and figures.

---

## Part D — Where every file is saved

All on the cloud computer, in `/home/user/project/`, and already sent to you in this chat:

| What | Where |
|---|---|
| This explanation | `reports/All completed work - simple explanation.md` |
| Phase reports | `reports/Phase 1 data report.md`, `reports/Phases 2-5 results.md`, `reports/Phases 6-7 results.md` |
| Old progress report (written at 17:13) | `reports/Progress report so far.md` |
| Paper draft | `paper/paper_draft.md` |
| Everything in one zip | `paper/code_package.tar.gz` |
| Code | `src/` (one file per step; see `README.md`) |
| Results tables and figures | `results/` (`.csv` tables, `fig1_...png`, `fig2_...png`) |
| Test data | `data/phase1/` (MMMC items) and `data/cococf_phase/` (COCO-CF items) |
| Earlier idea and novelty reports | `/home/user/reports/` |

**Important:** this cloud computer is deleted after some time without use. Please download the zip `code_package.tar.gz` that I sent you, so you keep everything.
