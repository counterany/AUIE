# AUIE: All-Round Underwater Image Enhancement Based on Long-Range Compensated Mamba

**Wenhui Wu, Zhenshen Li, Yuemiao Wang, Xu Wang, and Sam Kwong**

IEEE Transactions on Circuits and Systems for Video Technology (TCSVT), 2026

[Paper](https://doi.org/10.1109/TCSVT.2026.3714473) · [Method](#method) · [Results](#results) · [Reproduction guide](#reproduction-guide) · [Citation](#citation)

Underwater images often suffer from color casts, poor contrast, and low brightness at the same time. Correcting a color cast requires information from across the scene, while recovering fine structures requires preserving local relationships. We propose **AUIE**, a Mamba-based framework that addresses both challenges through spatially continuous scanning, state caching, and feature-level color correction.

## Method

![Fig. 3. Architecture of AUIE](assets/paper/fig03.png)

### Preserving spatial continuity and long-range information

Consider what happens when a scan reaches the right edge of an image. If it resumes at the left edge of the next row, two distant pixels become consecutive elements in the sequence. Our snake-like scan instead moves down one pixel and reverses direction. This keeps neighboring scan positions adjacent in the image, including at row and column boundaries.

A continuous path still leaves distant regions many steps apart. To compensate for information that attenuates over long sequences, we maintain a state cache across successive blocks. A momentum update accumulates information from earlier blocks, and a gated affine transformation controls how that information influences the current readout. Together, these operations form our **Spatially-Continuous and State-Cached SS2D (S²C-SS2D)**.

![Fig. 5. Snake-like scanning, state caching and merging in S²C-SS2D](assets/paper/fig05.png)

### Correcting color from the image itself

Underwater reference images can retain a color cast. To reduce our reliance on their color accuracy, we introduce a **Color Correction Block (CCB)** at the bottleneck of the encoder–decoder. Our **Underwater Gray World (UGW)** algorithm estimates a shared reference from the relationships between feature channels. We then use spatial attention to adjust the strength of the additive correction at each location.

## Results

### Paired benchmarks · Table I

On UIEB and LSUI, AUIE achieves the highest PSNR and SSIM and the lowest LPIPS among the methods we compare. We also include URanker to assess perceptual quality independently of the reference image.

![Table I. UIEB and LSUI benchmark results](assets/paper/table1.png)

![Fig. 7. Visual comparison on UIEB](assets/paper/fig07.png)

*Fig. 7. Visual comparison on UIEB. Red indicates the highest PSNR for each scene.*

### Unpaired benchmarks · Table II

We evaluate generalization to unseen underwater environments on U45 and SeaThru. AUIE ranks first in URanker on both datasets and achieves the highest UIQM on SeaThru. Figures 9 and 10 show how the methods differ in color, contrast, and detail across individual scenes.

![Table II. U45 and SeaThru benchmark results](assets/paper/table2.png)

![Fig. 10. Visual comparison on SeaThru](assets/paper/fig10.png)

*Fig. 10. Visual comparison on SeaThru. Red indicates the highest UIQM for each scene.*

### What does each component contribute? · Table III

On UIEB, switching from zigzag to snake-like scanning raises PSNR from 24.63 to 24.88 dB. Adding the state cache brings it to 25.46 dB, and the Color Correction Block raises it to **25.73 dB**. We further examine the choice of color correction in Table IV and the contribution of triplet perceptual loss in Table V.

![Table III. Ablation study of AUIE components](assets/paper/table3.png)

#### Tables IV and V · Color correction and loss ablations

![Table IV. Color correction ablations](assets/paper/table4.png)

![Table V. Loss ablations](assets/paper/table5.png)

## Reproduction guide

The [network](models/network.py) combines the [scan paths](models/scan.py), [state cache](models/cache.py), and [color correction block](models/color.py). To run the experiments, start with the environment below, then follow the instructions for [training](#training), [evaluation](#inference-and-evaluation), or [ablations](#ablations).

### Environment

Use Linux with an NVIDIA GPU. The example environment uses Python 3.10, PyTorch 2.1.1 with CUDA 11.8, and torchvision 0.16.1. The selective scan requires a compatible build of Mamba.

```bash
git clone https://github.com/counterany/AUIE.git
cd AUIE
python -m pip install "numpy<2" packaging ninja
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install "torchmetrics==1.6.1" -r requirements.txt
python -m pip install causal-conv1d==1.5.0.post8 --no-build-isolation
python -m pip install mamba-ssm==2.2.4 --no-build-isolation
```

If you build the CUDA extensions from source, use a matching CUDA toolkit with `nvcc`. To check the installation without downloading a dataset or pretrained weights, run

```bash
python -m tests.smoke
python -m unittest tests.test_ablations
```

### Training

For UIEB, we use 800 image pairs for training and 90 for testing. To match the evaluation split, check the [90 test filenames](configs/uieb_test.txt). Arrange each split as shown below. Each input and reference must have the same filename and dimensions.

```text
datasets/UIEB/
├── train/
│   ├── raw/
│   └── ref/
└── test/
    ├── raw/
    └── ref/
```

Train the full model on a single GPU with

```bash
CUDA_VISIBLE_DEVICES=0 python train.py datasets/UIEB/train --experiment full --epochs 400 --batch-size 4
```

We train on paired 256 × 256 crops with random horizontal flips and 90° rotations. We use Adam and a cosine schedule that reduces the learning rate from 2 × 10⁻⁵ to 10⁻⁶. Our [training objective](losses/objective.py) combines L1, SSIM, and [triplet perceptual loss](losses/perceptual.py). In the triplet, the enhanced image is the anchor, the reference is the positive, and the degraded input is the negative.

The first run may download VGG19 weights. Each epoch updates `runs/full/latest.pt`. The same directory contains the run settings in `config.json` and the training history in `history.jsonl`. To repeat an experiment, choose a fresh output root with `--out`.

### Inference and evaluation

**UIEB checkpoint** · [Download AUIE_UIEB.pth](https://github.com/counterany/AUIE/raw/refs/heads/main/checkpoints/AUIE_UIEB.pth)

The examples below use the pretrained UIEB weights included in this repository. To evaluate your own model, replace `checkpoints/AUIE_UIEB.pth` with the checkpoint saved during training.

To enhance a folder at the original resolution, run

```bash
python infer.py checkpoints/AUIE_UIEB.pth datasets/UIEB/test/raw results/UIEB/native
```

The model pads the right and bottom edges to multiples of eight when needed and crops the output back to the input dimensions. The script saves each prediction as a PNG, so `reef.jpg` becomes `reef.jpg.png`.

For paired evaluation, add `--ref`. For example, to evaluate at 256 × 256, run

```bash
python infer.py checkpoints/AUIE_UIEB.pth datasets/UIEB/test/raw results/UIEB/256 --ref datasets/UIEB/test/ref --size 256
```

With `--size 256`, we resize the input and reference with OpenCV `INTER_AREA`. We apply min–max normalization across all channels of each input and run the model in BGR order. We compute metrics in RGB against the reference scaled by 1/255, before rounding the prediction for PNG export. Omit `--size` to evaluate at native resolution. When comparing methods, use the same split and resolution throughout. The [evaluation script](engine/evaluation.py) averages per-image PSNR, SSIM, and LPIPS (AlexNet) over the test set. For U45 and SeaThru, omit `--ref` and use the saved images for separate no-reference evaluation.

### Ablations

The [experiment presets](configs/experiments.json) follow the rows of Tables III–V. For example, to study the contribution of the Color Correction Block, compare `full` with `iii_5` under the same training settings.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py datasets/UIEB/train --experiment iii_5
```

| Experiment | Presets | What changes |
|:--|:--|:--|
| Table III | `iii_1` vs. `iii_2` | Zigzag vs. snake-like scanning with both caching and color correction disabled |
| Table III | `iii_2`, `iii_3`, `iii_4`, `iii_5` | No cache, gated affine transformation only, momentum update only, or both, with color correction disabled |
| Table III | `iii_6` vs. `full` | State caching off vs. on with color correction enabled |
| Table IV | `iii_5`, `iv_2`, `iv_3`, `full` | No correction, spatial attention alone, Gray World, or Underwater Gray World |
| Table V | `v_1`, `v_2`, `full` | No perceptual term, perceptual loss, or triplet perceptual loss |

Each preset writes to its own directory under `runs/`. During inference, the checkpoint supplies the model configuration automatically.

## Citation

If you use AUIE in your research, please cite our paper.

```bibtex
@article{wu2026auie,
  title   = {{AUIE}: All-Round Underwater Image Enhancement Based on Long-Range Compensated {Mamba}},
  author  = {Wu, Wenhui and Li, Zhenshen and Wang, Yuemiao and Wang, Xu and Kwong, Sam},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  doi     = {10.1109/TCSVT.2026.3714473}
}
```
