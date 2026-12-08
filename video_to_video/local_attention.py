import torch
import numpy as np
from math import exp, sqrt, pi


class LocalAttention3D:
    """
    Gaussian-weighted 3D tiling blender adapted from STCDiT.
    Replaces hard-cut torch.concat in STAR's chunked diffusion with smooth overlap blending.

    latent_channels=4 for STAR's SVD VAE (vs. 16 in STCDiT's Wan2.1 VAE).
    Set kernel_size=(max_chunk_len, h, w) and overlap=(0.5, 0, 0) for temporal-only tiling.
    """

    def __init__(self, kernel_size=(32, 90, 160), overlap=(0.5, 0.0, 0.0), latent_channels=4):
        self.kernel_size = kernel_size
        self.overlap = overlap
        self.latent_channels = latent_channels

    def grids(self, x):
        b, c, f, h, w = x.shape
        self.original_size = (b, c, f, h, w)
        kf, kh, kw = self.kernel_size

        kf = min(kf, f)
        kh = min(kh, h)
        kw = min(kw, w)

        self.tile_weights = self._gaussian_weights(kf, kh, kw)

        step_f = kf if f == kf else max(1, int(kf * self.overlap[0]))
        step_h = kh if h == kh else max(1, int(kh * self.overlap[1]))
        step_w = kw if w == kw else max(1, int(kw * self.overlap[2]))

        parts = []
        idxes = []

        for fi in range(0, f, step_f):
            if fi + kf > f:
                fi = f - kf
            for hi in range(0, h, step_h):
                if hi + kh > h:
                    hi = h - kh
                for wi in range(0, w, step_w):
                    if wi + kw > w:
                        wi = w - kw
                    parts.append(x[:, :, fi:fi + kf, hi:hi + kh, wi:wi + kw])
                    idxes.append({'f': fi, 'h': hi, 'w': wi})
                    if wi + kw >= w:
                        break
                if hi + kh >= h:
                    break
            if fi + kf >= f:
                break

        self.idxes = idxes
        return torch.cat(parts, dim=0)

    def _gaussian_weights(self, tile_depth, tile_height, tile_width):
        var = 0.01
        midpoint_d = (tile_depth - 1) / 2
        midpoint_h = (tile_height - 1) / 2
        midpoint_w = (tile_width - 1) / 2

        d_probs = [exp(-(d - midpoint_d) * (d - midpoint_d) / (tile_depth * tile_depth) / (2 * var)) / sqrt(2 * pi * var) for d in range(tile_depth)]
        h_probs = [exp(-(h - midpoint_h) * (h - midpoint_h) / (tile_height * tile_height) / (2 * var)) / sqrt(2 * pi * var) for h in range(tile_height)]
        w_probs = [exp(-(w - midpoint_w) * (w - midpoint_w) / (tile_width * tile_width) / (2 * var)) / sqrt(2 * pi * var) for w in range(tile_width)]

        weights = np.outer(np.outer(d_probs, h_probs).reshape(-1), w_probs).reshape(tile_depth, tile_height, tile_width)
        return torch.tensor(weights, device=torch.device('cuda')).unsqueeze(0).repeat(self.latent_channels, 1, 1, 1)

    def grids_inverse(self, outs):
        b, c, f, h, w = self.original_size
        preds = torch.zeros(self.original_size, device=outs.device)
        count_mt = torch.zeros((b, self.latent_channels, f, h, w), device=outs.device)
        kf, kh, kw = self.kernel_size

        for cnt, each_idx in enumerate(self.idxes):
            fi = each_idx['f']
            hi = each_idx['h']
            wi = each_idx['w']
            preds[:, :, fi:fi + kf, hi:hi + kh, wi:wi + kw] += outs[cnt, :, :, :, :] * self.tile_weights
            count_mt[:, :, fi:fi + kf, hi:hi + kh, wi:wi + kw] += self.tile_weights

        del outs
        torch.cuda.empty_cache()
        return preds / count_mt
