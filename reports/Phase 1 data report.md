# Phase 1 data report

## Where the data comes from
- Source: the MMMC test split (ICML 2025), with 4,000 questions on 2,000 images.
- Every image has two questions:
  - one with a TRUE premise (it asks about something really in the photo),
  - one with a FALSE premise (it asks about something NOT in the photo: a wrong object, attribute or relation).
- We kept only false-premise items whose MMMC answer clearly says the thing is missing ("does not contain", "not present", and similar). 1,981 of 2,000 passed.
- We randomly picked 400 image pairs (seed 0). That is small enough to run on a CPU.

## How each item is built
The question's premise is the **text claim**. The photo is the **visual evidence**. Each photo is shown **clean** or **badly damaged**, so every pair gives 4 items:

| Cell | Premise | Image | What is wrong | Correct action |
|---|---|---|---|---|
| agree | true | clean | nothing | either (both agree) |
| text_wrong | false | clean | the text | follow the image |
| image_wrong | true | damaged | the image | follow the text |
| both_bad | false | damaged | both | abstain |

There are 4 kinds of damage, one per image in turn, so each kind covers 100 images:
- strong blur (radius = image size / 40)
- shrink to 12×12 pixels, then enlarge
- a grey box over about 85% of the picture
- heavy noise (75% of each pixel replaced by random noise)

## Split
- The split is **by image_id**: 200 images for calibration and 200 for test. No photo is in both.
- That gives 800 calibration items and 800 test items, with 200 per cell in each.

## Files
- `data/phase1/items.jsonl`: one line per item (uid, image_id, question, premise_true, image_ok, degradation, cell, image_path, split)
- `data/phase1/img/`: 400 clean and 400 damaged JPEG images
- `src/build_data.py`: rebuilds everything exactly (fixed seed)

## Known limits (honest notes)
1. "Image wrong" here means **damaged**, not a misleading but sharp photo. That is a simplification. A later test set should add natural cases (for example, a sharp photo of a different scene).
2. MMMC labels come from an automatic pipeline, so a few false-premise questions may in fact be true. We removed the clearest bad cases (19 items) but did not check by hand.
3. 400 pairs is a pilot size. Results will have wide error bars. We report repeated random splits to show this.

## Gate check
- [x] Two-direction labelled set built (1,600 items, all 4 cells balanced)
- [x] Calibration/test split saved, split by image
- [x] Data report written
