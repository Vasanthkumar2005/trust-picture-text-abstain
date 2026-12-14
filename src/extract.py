"""Phase 2: run the yes/no probes for one model over the Phase 1 items.

Probes (each is one forward pass; output = P(yes)):
  img_after   : [image] then [claim]       - does the image support the premise?
  img_before  : [claim] then [image]       - same question, other input order (for C2)
  blank       : grey image + claim         - language prior / text-only belief
  quality     : image only                 - is the image clear enough to trust?
Results are appended to results/probes_<model>.jsonl and the run can resume.
"""
import json, os, sys, time
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from vlm import load

CLAIM = ('A question about this image is: "{q}"\n'
         'Does the image actually show what this question assumes '
         '(the objects, attributes and relations it mentions)? Answer yes or no.')
CAPTION = ('A caption for this image says: "{q}"\n'
           'Does the image actually show what this caption says '
           '(the objects, attributes and relations it mentions)? Answer yes or no.')
QUAL = "Is this image clear enough to recognise the objects and details in it? Answer yes or no."


DATASETS = {"mmmc": ("data/phase1/items.jsonl", ""), "cococf": ("data/cococf_phase/items.jsonl", "_cococf")}


def main(model_name, ds="mmmc"):
    path, suf = DATASETS[ds]
    items = [json.loads(l) for l in open(path)]
    os.makedirs("results", exist_ok=True)
    out = f"results/probes_{model_name}{suf}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["key"] for l in open(out)}
    m = load(model_name)
    blank = Image.new("RGB", (448, 448), (128, 128, 128))
    jobs = []
    for it in items:
        c = (CAPTION if it.get("claim_type") == "caption" else CLAIM).format(q=it["question"])
        jobs.append((f"{it['uid']}|img_after", it["image_path"], [("image", None), ("text", c)]))
        jobs.append((f"{it['uid']}|img_before", it["image_path"], [("text", c), ("image", None)]))
        jobs.append((f"{it['image_id']}_{'true' if it['premise_true'] else 'false'}|blank", None, [("image", None), ("text", c)]))
        jobs.append((f"{it['image_path']}|quality", it["image_path"], [("image", None), ("text", QUAL)]))
    seen, uniq = set(), []
    for j in jobs:
        if j[0] not in seen and j[0] not in done: seen.add(j[0]); uniq.append(j)
    print(model_name, len(uniq), "probes to run", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for n, (key, path, parts) in enumerate(uniq):
            img = blank if path is None else Image.open(path)
            p = m.p_yes(img, parts)
            f.write(json.dumps({"key": key, "p": p}) + "\n"); f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(uniq)} {time.time()-t0:.0f}s", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "mmmc")
