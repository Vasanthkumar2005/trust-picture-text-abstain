"""Phase 7 ablations for the full method (per-group + both orders).

Usage: python src/ablations.py <model> [alpha]
Each row: violation rate (any conflict group, either order) and mean coverage over
both orders, over 100 random splits by image.
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from referee import load_items, arrays, calibrate, evaluate

ALL_BAD = ["text_wrong", "image_wrong", "both_bad"]


def one(A, alpha, delta=0.1, tau_q=0.5, policy="referee", orders=("s_img", "s_bef"), n_cal=None,
        n_splits=100, seed=0, groups=ALL_BAD):
    ids = np.unique(A["image_id"]); rng = np.random.default_rng(seed)
    viol, cov, cov_ag = [], [], []
    for s in range(n_splits):
        perm = rng.permutation(ids); half = len(ids) // 2
        cal_ids = set(perm[: (n_cal or half)]); test_ids = set(perm[half:])
        cal = np.isin(A["image_id"], list(cal_ids)); test = np.isin(A["image_id"], list(test_ids))
        lam = calibrate(A, cal, alpha, delta, groups, orders, tau_q=tau_q, policy=policy)
        v, c, ca = False, [], []
        for o in ("s_img", "s_bef"):
            r = evaluate(A, test, lam, A[o], tau_q=tau_q, policy=policy)
            v |= max(r["risk_text_wrong"], r["risk_image_wrong"], r["risk_both_bad"]) > alpha
            c.append(r["coverage"]); ca.append(r["cov_agree"])
        viol.append(v); cov.append(np.mean(c)); cov_ag.append(np.mean(ca))
    return dict(viol=np.mean(viol), coverage=np.mean(cov), cov_agree=np.mean(cov_ag))


def main(model, alpha=0.10, ds="mmmc"):
    A = arrays(load_items(model, ds))
    rows = []
    add = lambda name, **kw: rows.append(dict(ablation=name, **one(A, alpha, **kw)))
    add("full method (default: tau_q=.5, delta=.1, 200 cal images)")
    for t in (0.3, 0.7): add(f"quality threshold tau_q={t}", tau_q=t)
    add("no quality routing (always follow image, per-group calibration)", policy="image_only")
    add("calibrate on picture-first order only (no C2)", orders=("s_img",))
    add("only two directions (no both-bad group)", groups=["text_wrong", "image_wrong"])
    for n in (50, 100): add(f"calibration size {n} images", n_cal=n)
    for d in (0.05, 0.2): add(f"delta={d}", delta=d)
    R = pd.DataFrame(rows)
    suf = "" if ds == "mmmc" else f"_{ds}"
    R.to_csv(f"results/ablations_{model}{suf}_a{alpha}.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.10,
         sys.argv[3] if len(sys.argv) > 3 else "mmmc")
