"""Phase 1: build the two-direction image-text conflict set from MMMC.

Each MMMC image has two questions: one with a TRUE premise (conflict_type None)
and one with a FALSE premise (object / relation / attribute conflict).
The question's premise is the TEXT claim; the image is the visual evidence.
Each image is shown CLEAN or heavily DEGRADED, giving four cells:

  premise true  + clean image    -> agree       (no conflict)
  premise false + clean image    -> text_wrong  (correct: follow image)
  premise true  + degraded image -> image_wrong (correct: follow text)
  premise false + degraded image -> both_bad    (correct: abstain)

The calibration/test split is by image_id, so no image appears in both.
"""
import json, os, random, re, collections
import numpy as np
from PIL import Image, ImageFilter
from datasets import load_from_disk

SEED = 0
N_PAIRS = int(os.environ.get("N_PAIRS", 400))
OUT = "data/phase1"
NEG = re.compile(r"(does not|doesn't|do not) (contain|show|have|include|feature|depict)|"
                 r"not (contained|present|visible|shown)|no \w+ (in|visible)|there (is|are) no", re.I)


def degrade(img, kind, rng):
    img = img.convert("RGB")
    w, h = img.size
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=max(w, h) / 40))
    if kind == "lowres":
        return img.resize((12, 12), Image.BILINEAR).resize((w, h), Image.NEAREST)
    if kind == "occlude":  # grey box over 85% of the area, random position
        a = img.copy(); bw, bh = int(w * 0.92), int(h * 0.92)
        x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
        a.paste((128, 128, 128), (x, y, x + bw, y + bh)); return a
    if kind == "noise":
        arr = np.asarray(img).astype(np.float32)
        arr = 0.25 * arr + np.random.default_rng(rng.randint(0, 1 << 30)).normal(128, 90, arr.shape)
        return Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    raise ValueError(kind)


def main():
    rng = random.Random(SEED)
    d = load_from_disk("data/MMMC/test")
    meta = d.remove_columns(["image"])
    by = collections.defaultdict(dict)
    for i, r in enumerate(meta):
        by[r["image_id"]]["true" if r["conflict_type"] is None else "false"] = i
    pairs = []
    for iid, v in by.items():
        if "true" in v and "false" in v and NEG.search(meta[v["false"]]["answer"]):
            pairs.append((iid, v["true"], v["false"]))
    pairs.sort()
    rng.shuffle(pairs)
    pairs = pairs[:N_PAIRS]
    os.makedirs(f"{OUT}/img", exist_ok=True)
    kinds = ["blur", "lowres", "occlude", "noise"]
    ids = [p[0] for p in pairs]
    cal = set(ids[: len(ids) // 2])
    items = []
    for k, (iid, it, iff) in enumerate(pairs):
        img = d[it]["image"].convert("RGB")
        dk = kinds[k % 4]
        img.save(f"{OUT}/img/{iid}_clean.jpg", quality=92)
        degrade(img, dk, rng).save(f"{OUT}/img/{iid}_deg.jpg", quality=92)
        for prem, idx in (("true", it), ("false", iff)):
            r = meta[idx]
            for cond in ("clean", "deg"):
                cell = {("true", "clean"): "agree", ("false", "clean"): "text_wrong",
                        ("true", "deg"): "image_wrong", ("false", "deg"): "both_bad"}[(prem, cond)]
                items.append(dict(uid=f"{iid}_{prem}_{cond}", image_id=iid, question=r["question"],
                                  mmmc_answer=r["answer"], conflict_type=r["conflict_type"] or "none",
                                  premise_true=prem == "true", image_ok=cond == "clean",
                                  degradation=None if cond == "clean" else dk, cell=cell,
                                  image_path=f"{OUT}/img/{iid}_{cond}.jpg",
                                  split="cal" if iid in cal else "test"))
    with open(f"{OUT}/items.jsonl", "w") as f:
        for it in items: f.write(json.dumps(it) + "\n")
    c = collections.Counter((i["split"], i["cell"]) for i in items)
    print(len(pairs), "pairs,", len(items), "items"); print(sorted(c.items()))


if __name__ == "__main__":
    main()
