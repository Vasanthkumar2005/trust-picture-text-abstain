"""Phases 3-5: repeated random calibration/test splits (by image) for every method.

Usage: python src/conformal_eval.py <model> [n_splits]
For each split and alpha: calibrate lambda on the calibration half, then measure on
the test half, in BOTH input orders. Reports mean risk, coverage and the
VIOLATION RATE = share of splits where a test risk is above alpha. A valid
guarantee at delta=0.1 should show a violation rate of about 0.1 or less.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from referee import load_items, arrays, calibrate, calibrate_selective, evaluate

CONFLICT = ["text_wrong", "image_wrong"]
ALL_BAD = ["text_wrong", "image_wrong", "both_bad"]
METHODS = {
    # name: (policy, groups, orders used in calibration)
    "B: uncertainty-abstain (marginal)": ("image_only", None, ("s_img",)),
    "Ours-P3: referee, marginal CRC":    ("referee", None, ("s_img",)),
    "Ours-C1: referee, per-direction":   ("referee", CONFLICT, ("s_img",)),
    "Ours-C1+: per-direction + both-bad": ("referee", ALL_BAD, ("s_img",)),
    "Ours-C2: per-direction, both orders": ("referee", CONFLICT, ("s_img", "s_bef")),
    "Ours-full: per-direction + both-bad, both orders": ("referee", ALL_BAD, ("s_img", "s_bef")),
    # selective promise: wrong answers among ANSWERED items
    "Sel-B: uncertainty-abstain (selective)": ("image_only", None, ("s_img",), "sel"),
    "Sel-full: per-group selective, both orders": ("referee", ALL_BAD, ("s_img", "s_bef"), "sel"),
}


def run(model, n_splits=100, alphas=(0.05, 0.10, 0.20), delta=0.1, seed=0, ds="mmmc"):
    A = arrays(load_items(model, ds))
    ids = np.unique(A["image_id"]); rng = np.random.default_rng(seed)
    recs = []
    for s in range(n_splits):
        cal_ids = set(rng.permutation(ids)[: len(ids) // 2])
        cal = np.array([i in cal_ids for i in A["image_id"]]); test = ~cal
        for a in alphas:
            for name, spec in METHODS.items():
                pol, groups, orders = spec[:3]
                cal_fn = calibrate_selective if len(spec) > 3 else calibrate
                lam = cal_fn(A, cal, a, delta, groups, orders, policy=pol)
                for o in ("s_img", "s_bef"):
                    r = evaluate(A, test, lam, A[o], policy=pol)
                    recs.append(dict(model=model, split=s, alpha=a, method=name,
                                     order="image_first" if o == "s_img" else "claim_first", **r))
    D = pd.DataFrame(recs)
    for c in ["all"] + ["agree", "text_wrong", "image_wrong", "both_bad"]:
        col = "risk" if c == "all" else f"risk_{c}"
        D[f"viol_{c}"] = D[col] > D["alpha"]
    # worst direction / worst order per split
    D["risk_worst_dir"] = D[["risk_text_wrong", "risk_image_wrong"]].max(axis=1)
    D["viol_worst_dir"] = D["risk_worst_dir"] > D["alpha"]
    D["risk_worst_group"] = D[["risk_text_wrong", "risk_image_wrong", "risk_both_bad"]].max(axis=1)
    D["viol_worst_group"] = D["risk_worst_group"] > D["alpha"]
    D["sel_worst_group"] = D[["sel_text_wrong", "sel_image_wrong", "sel_both_bad"]].max(axis=1)
    D["viol_sel_worst_group"] = D["sel_worst_group"] > D["alpha"]
    D["viol_sel_all"] = D["sel_err"] > D["alpha"]
    return D


def summarise(D):
    g = D.groupby(["alpha", "method", "order"])
    S = g.agg(risk=("risk", "mean"), viol_all=("viol_all", "mean"),
              risk_text_wrong=("risk_text_wrong", "mean"), risk_image_wrong=("risk_image_wrong", "mean"),
              risk_both_bad=("risk_both_bad", "mean"), viol_both_bad=("viol_both_bad", "mean"),
              cov_both_bad=("cov_both_bad", "mean"),
              viol_text_wrong=("viol_text_wrong", "mean"), viol_image_wrong=("viol_image_wrong", "mean"),
              viol_worst_dir=("viol_worst_dir", "mean"),
              coverage=("coverage", "mean"), cov_agree=("cov_agree", "mean"),
              cov_text_wrong=("cov_text_wrong", "mean"), cov_image_wrong=("cov_image_wrong", "mean"),
              sel_err=("sel_err", "mean"), sel_text_wrong=("sel_text_wrong", "mean"),
              sel_image_wrong=("sel_image_wrong", "mean"), sel_both_bad=("sel_both_bad", "mean"))
    # worst over both orders, per split: does the per-direction promise hold in BOTH orders?
    W = D.groupby(["alpha", "method", "split"])[["viol_worst_dir", "viol_worst_group", "viol_all", "viol_sel_worst_group", "viol_sel_all"]].max() \
         .groupby(["alpha", "method"]).mean().add_suffix("_any_order")
    return S.reset_index(), W.reset_index()


if __name__ == "__main__":
    model = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    ds = sys.argv[3] if len(sys.argv) > 3 else "mmmc"
    D = run(model, n, ds=ds)
    if ds != "mmmc": model = f"{model}_{ds}"
    os.makedirs("results", exist_ok=True)
    D.to_csv(f"results/conformal_raw_{model}.csv", index=False)
    S, W = summarise(D)
    S.to_csv(f"results/conformal_summary_{model}.csv", index=False)
    W.to_csv(f"results/conformal_order_{model}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S.round(3).to_string(index=False)); print(W.round(3).to_string(index=False))
