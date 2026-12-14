# Trust the Picture, Trust the Text, or Abstain — code

A training-free three-way referee (follow image / follow text / abstain) for image–text conflicts in vision-language models. It gives Learn-then-Test conformal risk guarantees that hold for each conflict group and in either input order.

The paper draft is in `paper/paper_draft.md`. Plain-English reports are in `reports/`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install torch torchvision transformers pillow numpy pandas scipy matplotlib
```

```bash
export HF_HUB_DISABLE_XET=1
```

Models go in `models/`: Qwen2.5-VL-3B-Instruct and SmolVLM-500M-Instruct. Data goes in `data/`: MMMC test, and COCO-Counterfactuals (`examples.jsonl` + `images.zip`). The tested versions were torch 2.15 (CPU), torchvision 0.29.2 and transformers 5.27.1.

## Steps (in order)

| Step | Command | Output |
|---|---|---|
| 1. Build MMMC 4-cell set | `python src/build_data.py` | `data/phase1/items.jsonl` |
| 1b. Build COCO-CF set | `python src/build_cococf.py` | `data/cococf_phase/items.jsonl` |
| 2. Run probes (resumable) | `python src/extract.py qwen3b [mmmc\|cococf]` (also `smol500m`) | `results/probes_*.jsonl` |
| 2b. Whole-description probe | `python src/extract_combined.py qwen3b` | `results/combined_*.jsonl` |
| 3. Model quality and fixed rules | `python src/phase2.py qwen3b smol500m [cococf]` | `results/phase2_*.csv` |
| 4. Conformal evaluation, 100 splits | `python src/conformal_eval.py qwen3b 100 [cococf]` | `results/conformal_*.csv` |
| 5. Figures | `python src/figures.py qwen3b` (or `qwen3b_cococf`) | `results/fig*.png` |
| 6. Per-fact vs whole-answer | `python src/phase6.py qwen3b` | `results/phase6_*` |
| 7. Ablations | `python src/ablations.py qwen3b 0.1 [cococf]` | `results/ablations_*.csv` |

On a 4-core CPU, probing takes about 3.8 s per probe for Qwen and about 0.6–1 s for SmolVLM. MMMC needs 4,800 probes per model; COCO-CF needs 2,400. Steps 3–7 take minutes.

## Main files

- `src/vlm.py`: P(yes) from yes/no logits, with ordered image/text parts.
- `src/referee.py`: the referee rule, losses, binomial p-values, and LTT calibration. It includes the per-group intersection–union test and the max over input orders. Also the selective variant.
- `src/conformal_eval.py`: all methods and baselines, with violation rates over random splits.

## Licences of the data used

- MMMC: see its dataset page.
- COCO-Counterfactuals: CC BY 4.0 (Le, Lal & Howard, 2023).
