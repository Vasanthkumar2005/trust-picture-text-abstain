"""Referee + conformal risk control (Learn-then-Test, fixed-sequence).

Per item the referee sees four probe scores from the VLM:
  s_img : P(premise holds | image)   (image-after order by default)
  s_bef : same, claim shown before the image
  s_blk : P(premise holds | grey image)  = text-only prior
  q     : P(image is clear)
It picks one action and a confidence:
  route = image  if q >= tau_q  else text
  image : answer = (s_img > .5),  conf = q * |2 s_img - 1|
  text  : answer = premise true,   conf = (1 - q) * s_blk
It ANSWERS only when conf >= lambda; otherwise it ABSTAINS.

Loss for an item = 1 if the referee answered AND the answer is wrong.
Methods differ only in which lambda they pick:
  marginal  : P(loss) <= alpha over all items          (standard CRC/LTT)
  per_dir   : P(loss | text-wrong) <= alpha  AND  P(loss | image-wrong) <= alpha
              (intersection-union test: p = max of the group p-values)   [C1]
  order     : losses taken as the worse of the two input orders          [C2]
"""
import json, numpy as np
from scipy.stats import binom

LAMBDAS = np.round(np.linspace(1.0, 0.0, 201), 4)   # tested from strict to loose


DATASETS = {"mmmc": ("data/phase1/items.jsonl", ""), "cococf": ("data/cococf_phase/items.jsonl", "_cococf")}


def load_items(model, ds="mmmc"):
    path, suf = DATASETS[ds]
    items = [json.loads(l) for l in open(path)]
    pr = {}
    for l in open(f"results/probes_{model}{suf}.jsonl"):
        r = json.loads(l); pr[r["key"]] = r["p"]
    rows = []
    for it in items:
        k = f"{it['image_id']}_{'true' if it['premise_true'] else 'false'}|blank"
        keys = (f"{it['uid']}|img_after", f"{it['uid']}|img_before", k, f"{it['image_path']}|quality")
        if not all(x in pr for x in keys): continue
        rows.append(dict(it, s_img=pr[keys[0]], s_bef=pr[keys[1]], s_blk=pr[keys[2]], q=pr[keys[3]]))
    return rows


def arrays(rows):
    g = lambda k: np.array([r[k] for r in rows], dtype=float)
    return dict(s_img=g("s_img"), s_bef=g("s_bef"), s_blk=g("s_blk"), q=g("q"),
                y=g("premise_true").astype(bool), cell=np.array([r["cell"] for r in rows]),
                image_id=np.array([r["image_id"] for r in rows]))


def referee(A, s_img=None, tau_q=0.5, policy="referee"):
    """Return (route_is_image, answer, conf) arrays.
    policy="image_only" is the uncertainty-abstention baseline (ConfLVLM-style):
    always follow the image, confidence = |2 s - 1|."""
    s = A["s_img"] if s_img is None else s_img
    if policy == "image_only":
        return np.ones_like(s, bool), s > 0.5, np.abs(2 * s - 1)
    img = A["q"] >= tau_q
    ans = np.where(img, s > 0.5, True)
    conf = np.where(img, A["q"] * np.abs(2 * s - 1), (1 - A["q"]) * A["s_blk"])
    return img, ans, conf


def losses(A, lam, s_img=None, tau_q=0.5, policy="referee"):
    img, ans, conf = referee(A, s_img, tau_q, policy)
    answered = conf >= lam
    return (answered & (ans != A["y"])).astype(float), answered


def pval(loss_sum, n, alpha):
    """Exact binomial p-value for H0: mean loss > alpha (0/1 losses)."""
    if n == 0: return 1.0
    return float(binom.cdf(loss_sum, n, alpha))


def calibrate(A, mask, alpha, delta=0.1, groups=None, orders=("s_img",), tau_q=0.5,
              policy="referee"):
    """Fixed-sequence LTT: walk lambda from strict to loose, stop at the first
    lambda whose null cannot be rejected. Returns the loosest certified lambda
    (1.01 = abstain on everything).
    groups=None  -> marginal risk  P(loss) <= alpha
    groups=[...] -> P(loss | cell=g) <= alpha for EVERY g (intersection-union test:
                    reject only if every group's p-value <= delta)
    orders       -> the loss is the WORSE of the listed input orders (C2)."""
    best = 1.01
    cells = A["cell"][mask]
    for lam in LAMBDAS:
        L = np.max([losses(A, lam, A[o], tau_q, policy)[0] for o in orders], axis=0)[mask]
        if groups is None:
            p = pval(L.sum(), len(L), alpha)
        else:
            p = max(pval(L[cells == g].sum(), (cells == g).sum(), alpha) for g in groups)
        if p <= delta: best = lam
        else: break
    return best


def evaluate(A, mask, lam, s_img=None, tau_q=0.5, policy="referee"):
    L, ans = losses(A, lam, s_img, tau_q, policy)
    L, ans, cells = L[mask], ans[mask], A["cell"][mask]
    out = dict(lam=float(lam), risk=L.mean(), coverage=ans.mean(),
               sel_err=(L.sum() / max(ans.sum(), 1)))
    for c in ["agree", "text_wrong", "image_wrong", "both_bad"]:
        m = cells == c
        out[f"risk_{c}"] = L[m].mean(); out[f"cov_{c}"] = ans[m].mean()
        out[f"sel_{c}"] = L[m].sum() / ans[m].sum() if ans[m].sum() else 0.0
    return out


SEL_GRID = np.round(np.linspace(0.05, 0.95, 19), 3)


def calibrate_selective(A, mask, alpha, delta=0.1, groups=None, orders=("s_img",), tau_q=0.5,
                        policy="referee", min_answered=1):
    """Selective promise: P(wrong | answered [, group g]) <= alpha.
    Bonferroni over the 19-value grid (valid whatever the order); for each lambda the
    answered calibration items of a group are i.i.d. from the conditional law, so an
    exact binomial test on them is valid given their count. Across groups, the
    intersection-union test (max p-value). Picks the certified lambda that answers most.
    Returns 1.01 (abstain on everything) when no lambda is certified."""
    best, best_cov = 1.01, -1
    cells = A["cell"][mask]
    for lam in SEL_GRID:
        Ls, As = [], []
        for o in orders:
            L, ans = losses(A, lam, A[o], tau_q, policy); Ls.append(L[mask]); As.append(ans[mask])
        ps = []
        gl = [None] if groups is None else groups
        for L, ans in zip(Ls, As):
            for g in gl:
                m = ans if g is None else ans & (cells == g)
                n = int(m.sum())
                ps.append(pval(L[m].sum(), n, alpha) if n >= min_answered else 0.0 if g is not None and n == 0 else 1.0)
        if max(ps) <= delta / len(SEL_GRID):
            cov = np.mean([a.mean() for a in As])
            if cov > best_cov: best, best_cov = lam, cov
    return best
