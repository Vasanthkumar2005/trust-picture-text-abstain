"""Phase 2: model selection metrics + simple baselines, per direction.

Usage: python src/phase2.py smol500m qwen3b
Writes results/phase2_model_selection.csv and results/phase2_baselines.csv
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from referee import load_items, arrays


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0: return np.nan
    allv = np.concatenate([pos, neg]); r = pd.Series(allv).rank().values
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ece(p, y, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def model_metrics(name, A):
    c = A["cell"]; clean = np.isin(c, ["agree", "text_wrong"])
    y = A["y"]
    r = dict(model=name, n_items=len(c))
    for k, lab in [("s_img", "image_first"), ("s_bef", "claim_first")]:
        s = A[k]
        r[f"AUROC_premise_{lab}"] = auroc(s[clean & y], s[clean & ~y])
        r[f"Acc_premise_{lab}"] = ((s[clean] > .5) == y[clean]).mean()
        r[f"ECE_{lab}"] = ece(s[clean], y[clean].astype(float))
    avg = (A["s_img"] + A["s_bef"]) / 2
    r["AUROC_premise_avg_orders"] = auroc(avg[clean & y], avg[clean & ~y])
    r["order_gap_mean_abs"] = np.abs(A["s_img"] - A["s_bef"]).mean()
    r["order_flip_rate"] = ((A["s_img"] > .5) != (A["s_bef"] > .5)).mean()
    r["AUROC_quality_clean_vs_damaged"] = auroc(A["q"][clean], A["q"][~clean])
    r["AUROC_blank_prior_true_vs_false"] = auroc(A["s_blk"][y], A["s_blk"][~y])
    # degraded-image premise score: lower AUROC = image gives less info (expected)
    deg = ~clean
    r["AUROC_premise_on_damaged"] = auroc(A["s_img"][deg & y], A["s_img"][deg & ~y])
    return r


def baselines(name, A):
    """Error rate per cell of fixed policies (no abstention)."""
    c, y = A["cell"], A["y"]
    pol = {
        "always_image": (A["s_img"] > .5),
        "always_text": np.ones_like(y, dtype=bool),
        "route_by_quality(AITHER-like)": np.where(A["q"] >= .5, A["s_img"] > .5, True),
        "avg_orders_image": ((A["s_img"] + A["s_bef"]) / 2 > .5),
    }
    rows = []
    for p, ans in pol.items():
        r = dict(model=name, policy=p, err_all=(ans != y).mean())
        for cell in ["agree", "text_wrong", "image_wrong", "both_bad"]:
            m = c == cell; r[f"err_{cell}"] = (ans[m] != y[m]).mean()
        rows.append(r)
    return rows


if __name__ == "__main__":
    ms, bs = [], []
    args = sys.argv[1:]; ds = "mmmc"
    if args and args[-1] in ("mmmc", "cococf"): ds = args.pop()
    suf = "" if ds == "mmmc" else f"_{ds}"
    for name in args:
        A = arrays(load_items(name, ds)); ms.append(model_metrics(name, A)); bs += baselines(name, A)
    os.makedirs("results", exist_ok=True)
    M = pd.DataFrame(ms).set_index("model").T; B = pd.DataFrame(bs)
    M.to_csv(f"results/phase2_model_selection{suf}.csv"); B.to_csv(f"results/phase2_baselines{suf}.csv", index=False)
    pd.set_option("display.width", 200)
    print(M.round(3)); print(B.round(3).to_string(index=False))
