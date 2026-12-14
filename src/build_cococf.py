"""Phase 7: second dataset from COCO-Counterfactuals (Le, Lal & Howard, NeurIPS 2023 D&B; CC BY 4.0).

Each example: image_0 matches caption_0; caption_1 changes ONE word (a noun) and does
not match image_0. Same four cells as Phase 1:
  caption_0 + clean image_0  -> agree
  caption_1 + clean image_0  -> text_wrong
  caption_0 + damaged image_0 -> image_wrong
  caption_1 + damaged image_0 -> both_bad
One example per COCO image id (no near-duplicate photos), split by example id.
"""
import json, os, random, sys, zipfile, io, collections
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from build_data import degrade

SEED, N = 0, int(os.environ.get("N_PAIRS", 200))
SRC, OUT = "data/cococf", "data/cococf_phase"


def main():
    rng = random.Random(SEED)
    ex = [json.loads(l) for l in open(f"{SRC}/examples.jsonl")]
    by = collections.defaultdict(list)
    for e in ex: by[e["id"].split("_")[0]].append(e)
    keys = sorted(by); rng.shuffle(keys)
    pick = [rng.choice(sorted(by[k], key=lambda e: e["id"])) for k in keys[:N]]
    z = zipfile.ZipFile(f"{SRC}/images.zip")
    os.makedirs(f"{OUT}/img", exist_ok=True)
    kinds = ["blur", "lowres", "occlude", "noise"]
    cal = {e["id"] for e in pick[: N // 2]}
    items = []
    for k, e in enumerate(pick):
        iid = e["id"]
        img = Image.open(io.BytesIO(z.read(e["image_0"] + ".jpg"))).convert("RGB")
        dk = kinds[k % 4]
        img.save(f"{OUT}/img/{iid}_clean.jpg", quality=92)
        degrade(img, dk, rng).save(f"{OUT}/img/{iid}_deg.jpg", quality=92)
        for prem, cap in (("true", e["caption_0"]), ("false", e["caption_1"])):
            for cond in ("clean", "deg"):
                cell = {("true", "clean"): "agree", ("false", "clean"): "text_wrong",
                        ("true", "deg"): "image_wrong", ("false", "deg"): "both_bad"}[(prem, cond)]
                items.append(dict(uid=f"{iid}_{prem}_{cond}", image_id=iid, question=cap,
                                  claim_type="caption", conflict_type="noun_swap" if prem == "false" else "none",
                                  premise_true=prem == "true", image_ok=cond == "clean",
                                  degradation=None if cond == "clean" else dk, cell=cell,
                                  image_path=f"{OUT}/img/{iid}_{cond}.jpg",
                                  split="cal" if iid in cal else "test"))
    with open(f"{OUT}/items.jsonl", "w") as f:
        for it in items: f.write(json.dumps(it) + "\n")
    print(len(pick), "examples,", len(items), "items")


if __name__ == "__main__":
    main()
