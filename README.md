<div align="center">
    <h1>
    Enhancing Temporal Consistency in Diffusion-Based Video Super-Resolution via Motion Guidance
    </h1>
    <p><em>Built on top of <a href="https://github.com/NJU-PCALab/STAR">STAR</a> (ICCV 2025)</em></p>
</div>

This repository extends the STAR video super-resolution framework with two targeted modules that address the two distinct root causes of temporal inconsistency in text-to-video (T2V) diffusion-based VSR:

1. **Optical Flow Guided Warping Module (OGWM)** — injects cross-frame latent guidance at each denoising step via RAFT optical flow warping, suppressing inter-chunk flickering.
2. **Motion-Aware Clip Splitting** — detects camera shake and zoom boundaries before VAE decoding, ensuring the temporal decoder operates on motion-coherent segments only.

## Method Overview

![Architecture](assets/architecture.png)

STAR denoises long videos in overlapping chunks independently, causing two failure modes: **cross-chunk flickering** (no feature propagation across chunk boundaries) and **VAE decoder distortion** (incoherent input when segments span large motion). We address each with one targeted module.

**OGWM** extends STAR's ControlNet hint from 4 to 8 channels. The extra 4 channels carry a RAFT-warped noise-free latent from the preceding frame, providing explicit cross-frame guidance at every denoising step. Since T2V models denoise all frames jointly, we use two-pass denoising: Pass 1 produces a rough `pred_x0` with zero-padded warp channels; Pass 2 reruns with the OGWM-enhanced hint built from that prediction. Extra channels are zero-initialized so the model learns the temporal signal gradually without destabilizing pretrained weights.

**Motion-Aware Clip Splitting** detects camera shake and zoom boundaries (Shi-Tomasi corners + Lucas-Kanade tracking + affine decomposition) before VAE decoding, then decodes each motion-coherent segment independently to prevent reconstruction artifacts from propagating across motion boundaries.

## Results

### REDS4

```bash
python video_super_resolution/scripts/inference_sr.py --input_path input/video/000.mp4 --model_path pretrained_weight/model.pt --save_dir results/reds4 --file_name 000.mp4 --upscale 4 --solver_mode normal --steps 50 --max_chunk_len 32 --temporal_overlap 0.5 --minimal_segment_length 9
# repeat for clips 011, 015, 020
```

- Results:

```
PSNR: 24.14, SSIM: 0.667, LPIPS: 0.181, MUSIQ: 62.97, tLPIPS: 7.32, tOF: 6.33
000: PSNR=19.64, SSIM=0.462, LPIPS=0.209, MUSIQ=71.04, tLPIPS=13.55, tOF=8.43
011: PSNR=25.08, SSIM=0.705, LPIPS=0.190, MUSIQ=55.64, tLPIPS=3.08,  tOF=3.48
015: PSNR=27.76, SSIM=0.800, LPIPS=0.145, MUSIQ=65.44, tLPIPS=7.89,  tOF=9.12
020: PSNR=24.09, SSIM=0.702, LPIPS=0.182, MUSIQ=59.75, tLPIPS=4.77,  tOF=4.28
```

### Vid4

```bash
python video_super_resolution/scripts/inference_sr.py --input_path input/video/calendar.mp4 --model_path pretrained_weight/model.pt --save_dir results/vid4 --file_name calendar.mp4 --upscale 4 --solver_mode normal --steps 50 --max_chunk_len 32 --temporal_overlap 0.5 --minimal_segment_length 9
# repeat for clips city, foliage, walk
```

- Results:

```
PSNR: 19.68, SSIM: 0.511, LPIPS: 0.283, MUSIQ: 65.52, tLPIPS: 12.78, tOF: 1.35
calendar: PSNR=17.19, SSIM=0.486, LPIPS=0.298, MUSIQ=68.98, tLPIPS=13.27, tOF=0.81
city:     PSNR=21.46, SSIM=0.504, LPIPS=0.307, MUSIQ=68.23, tLPIPS=11.51, tOF=1.24
foliage:  PSNR=18.91, SSIM=0.380, LPIPS=0.327, MUSIQ=64.68, tLPIPS=16.84, tOF=0.92
walk:     PSNR=21.14, SSIM=0.674, LPIPS=0.200, MUSIQ=60.20, tLPIPS=9.49,  tOF=2.45
```

## Dependencies and Installation

```bash
git clone https://github.com/your-username/STAR_MOTION_GUIDANCE.git  # TODO: replace with actual URL
cd STAR_MOTION_GUIDANCE

conda create -n star python=3.10
conda activate star
pip install -r requirements.txt
sudo apt-get update && sudo apt-get install ffmpeg libsm6 libxext6 -y
```

## Inference

### Model Weight

Download the fine-tuned checkpoint and place it in `pretrained_weight/model.pt`. The fine-tuned checkpoint (trained on REDS ×4 bicubic, 30 epochs) is not yet publicly released.

The base pretrained STAR weights (I2VGen-XL heavy degradation) are available at [HuggingFace](https://huggingface.co/SherryX/STAR).

### Running Inference

```bash
python video_super_resolution/scripts/inference_sr.py \
    --input_path path/to/input.mp4 \
    --model_path pretrained_weight/model.pt \
    --save_dir results/ \
    --file_name output.mp4 \
    --upscale 4 \
    --solver_mode normal \
    --steps 50 \
    --max_chunk_len 32 \
    --temporal_overlap 0.5 \
    --minimal_segment_length 9
```

Key arguments:
- `--upscale`: spatial upscale factor (default: 4)
- `--max_chunk_len`: temporal chunk/tile size (default: 32 frames)
- `--temporal_overlap`: overlap fraction between tiles for Gaussian-weighted blending (default: 0.5)
- `--minimal_segment_length`: minimum frames per motion-aware segment for VAE decoding (default: 9)
- `--solver_mode fast|normal`: `fast` uses 15 steps; `normal` uses `--steps` value

## Training

### Step 1: Prepare training data

```
/dataset/
    ├── gt/        # Ground-truth high-quality videos
    ├── lq/        # Low-quality (×4 bicubic downscaled) videos
    └── text/      # Text prompts (one .txt per video; can be empty)
```

We train on the REDS dataset (266 clips total, 100 frames each, 1280×720) with ×4 bicubic degradation. Following standard protocol, REDS4 test clips are excluded from training, leaving 236 training clips and 30 validation clips. Follow the [original STAR data preparation instructions](https://github.com/NJU-PCALab/STAR/tree/main/utils_data) as a reference for the pipeline structure.

### Step 2: Run training

```bash
bash video_super_resolution/scripts/train_sr.sh
```

Key training details:
- Starts from the pretrained STAR (I2VGen-XL heavy degradation) checkpoint
- Expands `input_hint_block` from 4→8 channels; pretrained 4ch weights preserved, new 4ch zero-initialized
- `VideoControlNet` parameters and `local` temporal attention layers in the T2V U-Net are trained; all other U-Net layers are frozen
- Two-pass training: Pass 1 (no-grad, zero hint) → build OGWM enhanced hint → Pass 2 (grad, enhanced hint)
- Warp direction (forward/backward) is randomly selected per training step for robustness
- 30 epochs on a single NVIDIA A100-80G, AdamW lr=5×10⁻⁵, 32 frames per sample

## Acknowledgments

This project builds on [STAR](https://github.com/NJU-PCALab/STAR) (ICCV 2025), [DGAF-VSR](https://github.com/tszssong/DGAF-VSR), and [STCDiT](https://github.com/JyChen9811/STCDiT). The OGWM design follows DGAF-VSR; the Gaussian-weighted tiling blender is adapted from STCDiT. Optical flow estimation uses [RAFT](https://github.com/princeton-vl/RAFT).
