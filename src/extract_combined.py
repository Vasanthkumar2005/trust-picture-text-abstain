"""Phase 6 (C3): whole-description probe.

For each image (clean and damaged) we join its TRUE-premise question and its
FALSE-premise question into one two-fact description (order randomised by seed),
and ask the model once whether the image supports EVERYTHING in it.
This is the "whole-answer" decision that per-fact referees are compared with.
Output: results/combined_<model>.jsonl
"""
import json, os, sys, random
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from vlm import load

PROMPT = ('Two questions about this image are:\n1. "{a}"\n2. "{b}"\n'
          'Does the image actually show everything these questions assume '
          '(all objects, attributes and relations they mention)? Answer yes or no.')


def main(model):
    items = [json.loads(l) for l in open("data/phase1/items.jsonl")]
    q = {}
    for it in items: q[(it["image_id"], it["premise_true"])] = it["question"]
    out = f"results/combined_{model}.jsonl"
    done = {json.loads(l)["key"] for l in open(out)} if os.path.exists(out) else set()
    m = load(model); rng = random.Random(0)
    with open(out, "a") as f:
        for iid in sorted({it["image_id"] for it in items}):
            a, b = q[(iid, True)], q[(iid, False)]
            if rng.random() < .5: a, b = b, a
            for cond in ("clean", "deg"):
                key = f"{iid}_{cond}"
                if key in done: continue
                p = m.p_yes(Image.open(f"data/phase1/img/{iid}_{cond}.jpg"),
                            [("image", None), ("text", PROMPT.format(a=a, b=b))])
                f.write(json.dumps({"key": key, "p": p}) + "\n"); f.flush()


if __name__ == "__main__":
    main(sys.argv[1])
