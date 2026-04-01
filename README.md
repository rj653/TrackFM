# Track-FM and TextAE

Paper showcase page for text-controlled layered animation with editable transformation tracks.

## Teaser

![Overall Effect Showcase](pic/ani4.png)

Figure T1. Overall effect showcase of the project.

## Abstract

Layered animation is a common representation in motion graphics and interface design, but authoring high-quality motion remains manual and iteration-heavy. Existing multimodal generation systems often target pixel-space video synthesis or full animation-program generation, which is a limited match for workflows that start from an existing visual layer and require lightweight, editable motion control.

We study text-controlled layered animation with editable transformation tracks: given a static image layer, a text instruction, and an initial transformation state, the goal is to generate a temporally coherent transformation track that can be further edited in professional animation tools.

To support empirical study of this setting, we introduce TextAE, a benchmark built from 9,585 real animation projects and 75,520 expert-designed layer-wise transformation tracks, with a text-annotated subset of 17,774 layers. We also present Track-FM, a flow-matching baseline that jointly predicts full transformation tracks from multimodal conditions while encouraging smooth and loopable motion.

Experiments indicate that TextAE is a useful testbed for controllable layered animation generation and that Track-FM provides a strong baseline for faithful, smooth, and editable animation effects.

## Problem Setting

Input:
- Static layer image
- Text instruction
- Initial transformation state

Output:
- A full editable transformation track across time (position, size, rotation, opacity)

Target property:
- Temporal coherence, controllability, smoothness, and loopability

## Why This Matters

- Matches real production workflows where designers start from existing visual layers.
- Keeps motion editable instead of collapsing output into pixels only.
- Bridges text-driven generation and professional animation pipelines.

## Contributions

- TextAE benchmark for text-controlled layered animation.
- Track-FM baseline with flow matching for full-track prediction.
- A practical setup focused on editable transformation tracks rather than end-to-end video-only generation.

## Method Overview

![Paper Structure](pic/structure.png)

Figure M1. Paper structure and method organization.

## Dataset Overview: TextAE

![Dataset Workflow](pic/datasw.png)

Figure D1. Dataset workflow and exchange format.

Key numbers:
- 9,585 real animation projects
- 75,520 expert-designed layer-wise transformation tracks
- 17,774 text-annotated layers

## Main Results

![Qualitative Results](pic/result3.png)

Figure R1. Qualitative experimental results.

![Quantitative Placeholder](docs/figures/quantitative_table.png)

Figure R2. Replace with main table (faithfulness, smoothness, editability, and loopability metrics).

## Editable Track Representation

![Track Placeholder](docs/figures/track_representation.png)

Figure E1. Replace with channel-level visualization of transformation tracks and editing examples.

## Repo Roadmap

This repository will be organized as a paper-facing public release.

Planned sections:
- `docs/` for figures, appendix notes, and update logs
- `data/` for benchmark metadata and release notes
- `src/` for training/inference code and evaluation
- `configs/` for reproducible experiment settings

## Citation

```bibtex
@article{trackfm_textae_2026,
  title   = {Track-FM and TextAE: Text-Controlled Layered Animation with Editable Transformation Tracks},
  author  = {Anonymous Authors},
  journal = {arXiv preprint arXiv:xxxx.xxxxx},
  year    = {2026}
}
```

## Project Status

This README is the paper-style landing page draft. Figures and final links will be filled in the next update.

For figure placement and expected filenames, see `docs/figures/README.md`.