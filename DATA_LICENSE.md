# Data sources and licences

This repository contains small processed subsets of two public datasets, plus damaged copies of their images made by `src/build_data.py` and `src/build_cococf.py`.

| Folder | Built from | Original source | Licence |
|---|---|---|---|
| `data/phase1/` | MMMC (test split), 400 images, 1,600 items | https://huggingface.co/datasets/ustc-zhangzm/MMMC — Zhang et al., "Robust Multimodal Large Language Models Against Modality Conflict", ICML 2025 (arXiv:2507.07151) | CC BY-SA 3.0 (the processed subset is shared under the same licence) |
| `data/cococf_phase/` | COCO-Counterfactuals, 200 images, 800 items | https://huggingface.co/datasets/Intel/COCO-Counterfactuals — Le, Lal & Howard, NeurIPS 2023 Datasets & Benchmarks (arXiv:2309.14356) | CC BY 4.0 |

The full original datasets are not stored here because they are large (MMMC test is about 640 MB; COCO-Counterfactuals images are about 6 GB). Download them from the links above into `data/MMMC/test` and `data/cococf/` to rebuild everything from scratch.

The code in `src/` is the project's own work. Please credit the dataset authors when you use the data.
