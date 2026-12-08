import os
import random
import glob
import torch
from einops import rearrange
from torch.utils import data as data
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import av

def _read_video_av(path):
    """Read all frames from an mp4 using PyAV. Returns (frames, fps) where
    frames is a uint8 tensor of shape [T, C, H, W]."""
    container = av.open(path)
    stream = container.streams.video[0]
    fps = float(stream.average_rate)
    frames = []
    for frame in container.decode(stream):
        frames.append(torch.from_numpy(frame.to_ndarray(format='rgb24')))
    container.close()
    # frames: list of [H, W, C] → stack to [T, H, W, C] → permute to [T, C, H, W]
    frames = torch.stack(frames).permute(0, 3, 1, 2)
    return frames, fps


class PairedCaptionVideoDataset(data.Dataset):
    def __init__(
            self,
            root_folders=None,
            null_text_ratio=0.5,
            num_frames=16
    ):
        super(PairedCaptionVideoDataset, self).__init__()

        self.null_text_ratio = null_text_ratio
        self.lr_list = []
        self.gt_list = []
        self.tag_path_list = []
        self.num_frames = num_frames

        # root_folders = root_folders.split(',')
        for root_folder in root_folders:
            lr_path = root_folder +'/lq'
            tag_path = root_folder +'/text'
            gt_path = root_folder +'/gt'

            self.lr_list += glob.glob(os.path.join(lr_path, '*.mp4'))
            self.gt_list += glob.glob(os.path.join(gt_path, '*.mp4'))
            if os.path.isdir(tag_path):
                self.tag_path_list += glob.glob(os.path.join(tag_path, '*.txt'))

        self.lr_list = sorted(self.lr_list)
        self.gt_list = sorted(self.gt_list)
        self.tag_path_list = sorted(self.tag_path_list)
        if self.tag_path_list:
            assert len(self.tag_path_list) == len(self.lr_list), (
                f"Mismatch: {len(self.tag_path_list)} text prompts vs {len(self.lr_list)} videos. "
                f"Each video in lq/ must have a matching .txt in text/."
            )
        self.use_text = len(self.tag_path_list) == len(self.lr_list)

        if not self.use_text:
            print("WARNING: no text/ folder found — training with empty text conditioning.")
        elif self.null_text_ratio >= 1.0:
            print("INFO: null_text_ratio=1.0 — training with empty text conditioning (text files ignored).")
        elif self.null_text_ratio <= 0.0:
            print(f"INFO: null_text_ratio=0.0 — training with text prompts for all samples.")
        else:
            print(f"INFO: null_text_ratio={self.null_text_ratio} — {self.null_text_ratio*100:.0f}% of samples use empty text, {(1-self.null_text_ratio)*100:.0f}% use text prompts.")

        assert len(self.lr_list) == len(self.gt_list)

    def __getitem__(self, index):

        gt_path = self.gt_list[index]
        vframes_gt, fps = _read_video_av(gt_path)
        vframes_gt = (rearrange(vframes_gt, "T C H W -> C T H W") / 255) * 2 - 1

        lq_path = self.lr_list[index]
        vframes_lq, _ = _read_video_av(lq_path)
        vframes_lq = (rearrange(vframes_lq, "T C H W -> C T H W") / 255) * 2 - 1

        if not self.use_text or random.random() < self.null_text_ratio:
            tag = ''
        else:
            tag_path = self.tag_path_list[index]
            with open(tag_path, 'r', encoding='utf-8') as file:
                tag = file.read()

        total_frames = vframes_gt.shape[1]
        if total_frames <= self.num_frames:
            start = 0
        else:
            start = random.randint(0, total_frames - self.num_frames)

        return {"gt": vframes_gt[:, start:start+self.num_frames, :, :], "lq": vframes_lq[:, start:start+self.num_frames, :, :], "text": tag, 'fps': fps}

    def __len__(self):
        return len(self.gt_list)


class PairedCaptionImageDataset(data.Dataset):
    def __init__(
            self,
            root_folder=None,
    ):
        super(PairedCaptionImageDataset, self).__init__()

        self.lr_list = []
        self.gt_list = []
        self.tag_path_list = []

        lr_path = root_folder +'/sr_bicubic'
        gt_path = root_folder +'/gt'

        self.lr_list += glob.glob(os.path.join(lr_path, '*.png'))
        self.gt_list += glob.glob(os.path.join(gt_path, '*.png'))

        assert len(self.lr_list) == len(self.gt_list)

        self.img_preproc = transforms.Compose([       
            transforms.ToTensor(),
        ])

        # Define the crop size (e.g., 256x256)
        crop_size = (720, 1280)

        # CenterCrop transform
        self.center_crop = transforms.CenterCrop(crop_size)

    def __getitem__(self, index):

        gt_path = self.gt_list[index]
        gt_img = Image.open(gt_path).convert('RGB')
        gt_img = self.center_crop(self.img_preproc(gt_img))
        
        lq_path = self.lr_list[index]
        lq_img = Image.open(lq_path).convert('RGB')
        lq_img = self.center_crop(self.img_preproc(lq_img))

        example = dict()
        
        example["lq"] = (lq_img.squeeze(0) * 2.0 - 1.0).unsqueeze(1)
        example["gt"] = (gt_img.squeeze(0) * 2.0 - 1.0).unsqueeze(1)
        example["text"] = ""

        return example

    def __len__(self):
        return len(self.gt_list)