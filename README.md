# Naturalistic Crops: where do self-supervised models look in driving scenes?

Random crops, the usual way to build views for self-supervised learning, assume one centered object. Driving scenes contain many small ones. This project explores which regions of [BDD100K](https://www.vis.xyz/bdd100k/) images could guide better crops, using network activations and monocular depth.

It builds on [ContrastiveCrop](https://github.com/xyupeng/ContrastiveCrop) (Peng et al., CVPR 2022), which localizes crops from activation heatmaps.

## Added in this work

- **Heatmap comparison:** a dilated ResNet-50 with DINO weights trained on BDD100K, next to a standard ResNet-50 with ImageNet weights ([`heatmaps/`](bdd100k_analysis/heatmaps))
- **Region refinement:** a bounding region around strong DINO activations ([`refinement/`](bdd100k_analysis/refinement))
- **Depth cues (exploratory):** depth discontinuities from [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) as a second signal, and a first attempt at combining them with heatmaps ([`depth/`](bdd100k_analysis/depth))

## Examples

| DINO (BDD100K) | ImageNet |
|---|---|
| ![DINO heatmap](bdd100k_analysis/results/heatmaps/001b428f-059bac33_DINO.jpg) | ![ImageNet heatmap](bdd100k_analysis/results/heatmaps/001b428f-059bac33_ImageNet.jpg) |

| Depth map | Depth discontinuities |
|---|---|
| ![Depth map](bdd100k_analysis/results/depth/06e13d56-00000000_depth.png) | ![Depth shifts](bdd100k_analysis/results/depth/06e13d56-00000000_shift.png) |

The "overlap score" printed on the heatmap figures is a preliminary diagnostic, not a validated metric.

## Repository layout

```
bdd100k_analysis/   analysis added in this repo
  heatmaps/         DINO vs. ImageNet visualizations
  refinement/       activation-based region refinement
  depth/            depth maps, discontinuities, heatmap combination
  results/          example outputs
contrastivecrop/    original ContrastiveCrop code by its authors (see its README)
```

## Running

The scripts were written for an HPC cluster with SLURM. Dataset, checkpoint and container paths are hard-coded, so edit them first. The DINO BDD100K checkpoint is not included.

- Heatmaps: from `bdd100k_analysis/heatmaps/`, run `python main.py`
- Refinement: from `bdd100k_analysis/refinement/`, run `python visualize_dilated_BDD100k.py`
- Depth: copy the scripts from `bdd100k_analysis/depth/` into a [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) checkout, add the ViT-L checkpoint under `checkpoints/`, then run `python depth_shifts.py` or `python depth_heatmap.py`

## Credits

The code in `contrastivecrop/` is from [xyupeng/ContrastiveCrop](https://github.com/xyupeng/ContrastiveCrop), released under the [MIT License](LICENSE), with minor changes.

```
@article{peng2022crafting,
  title={Crafting Better Contrastive Views for Siamese Representation Learning},
  author={Peng, Xiangyu and Wang, Kai and Zhu, Zheng and You, Yang},
  journal={arXiv preprint arXiv:2202.03278},
  year={2022}
}
```
