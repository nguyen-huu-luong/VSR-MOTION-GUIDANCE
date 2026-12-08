"""
Generate text prompt .txt files for all videos in a training dataset.
Scans gt/ for existing .mp4 files and writes one matching .txt per video,
using the default STAR inference positive prompt.

This ensures the text/ folder exactly mirrors gt/ — correct even when
some clips are excluded (e.g. REDS4 clips 000, 011, 015, 020).

Usage:
    python generate_default_prompts.py --output_dir /path/to/dataset
"""

import os
import argparse

DEFAULT_PROMPT = (
    'Cinematic, High Contrast, highly detailed, taken using a Canon EOS R camera, '
    'hyper detailed photo - realistic maximum detail, 32k, Color Grading, ultra HD, '
    'extreme meticulous detailing, skin pore detailing, hyper sharpness, '
    'perfect without deformations.'
)


def write_prompts(output_dir):
    gt_dir = os.path.join(output_dir, "gt")
    text_dir = os.path.join(output_dir, "text")

    assert os.path.isdir(gt_dir), f"gt/ folder not found at {gt_dir}"
    os.makedirs(text_dir, exist_ok=True)

    mp4_files = sorted(f for f in os.listdir(gt_dir) if f.endswith(".mp4"))
    assert mp4_files, f"No .mp4 files found in {gt_dir}"

    for mp4 in mp4_files:
        stem = os.path.splitext(mp4)[0]
        with open(os.path.join(text_dir, f"{stem}.txt"), "w") as f:
            f.write(DEFAULT_PROMPT)

    print(f"Wrote {len(mp4_files)} prompt files to {text_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True,
                        help="Root dir containing gt/, lq/, text/ subdirs")
    args = parser.parse_args()
    write_prompts(args.output_dir)
