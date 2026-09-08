# External assets and repository shells

This repository contains the source code required by the 5-part CRSkeleton pipeline. Large datasets, checkpoints, generated annotations, and visual results are intentionally excluded from Git.

## Required external assets

| Repository path | Required content | Status in the original workspace |
| --- | --- | --- |
| `data/` | NTU, MARS, MMFi, or HumanML3D input data and generated token archives | Excluded; about 42.5 GB |
| `experiments/` | Trained tokenizer checkpoints, especially the 5-part `ckpt-best.pth` | Excluded; about 21.1 GB |
| `checkpoints/` | Additional model checkpoints | Excluded; about 227 MB |
| `annotation_bone_update_5p_final/` | Generated GIF material for codebook annotation | Shell only; current workspace uses a dated variant of about 1.6 GB |
| `annotation_tools_final/Gemini_responses_5p_final_final_250305/` | Per-token annotation responses | Shell only |
| `results/` | LLM inference and evaluation outputs | Excluded; about 13 MB |
| `visualizations/` | Generated images and GIFs | Shell only |

## Missing source referenced by README

The current local workspace does not contain `third_party_a_mmfitq/`. The pipeline imports:

- `third_party_a_mmfitq/Ours/model.py`
- `third_party_a_mmfitq/Ours/train_ours_mmfi.py`
- `third_party_a_mmfitq/MARS/model.py`

Place those source files in the supplied directory shell before running the complete radar-to-skeleton pipeline.

## Optional baselines not uploaded

The full `third_party/` directory is about 524 MB. Only the common evaluation utilities and directory shells are included. Add the HuPR, mmMesh, RAPTR, and MARS implementations locally when reproducing baseline experiments.

The following large, non-core directories were not uploaded: `third_party_b_kz/`, raw annotation-material directories, verification output directories, and training logs.

## Secrets

API keys are not stored in this repository. Set `GEMINI_API_KEY` in the environment before running annotation or inference scripts.
