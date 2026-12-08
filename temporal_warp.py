import torch
import torch.nn.functional as F


def compute_flows(of_model, frames):
    """
    Compute forward and backward optical flows at pixel resolution.

    Args:
        of_model:  RAFT model (frozen, eval)
        frames:    [F, C, H, W] float tensor in [0,1] or [-1,1]

    Returns:
        forward_flows:  list of (F-1) tensors [1, H, W, 2]  flow from frame i to i+1 (pixel-scale)
        backward_flows: list of (F-1) tensors [1, H, W, 2]  flow from frame i+1 to i (pixel-scale)
    """
    device = frames.device
    dtype = frames.dtype
    F_num = frames.shape[0]

    frames_255 = frames.float()
    if frames_255.min() < 0:
        frames_255 = (frames_255 + 1.0) / 2.0
    frames_255 = frames_255.clamp(0, 1) * 255.0

    forward_flows = []
    backward_flows = []

    with torch.no_grad():
        for i in range(F_num - 1):
            f1 = frames_255[i].unsqueeze(0)
            f2 = frames_255[i + 1].unsqueeze(0)

            flow_fwd = of_model(f1, f2)[-1].permute(0, 2, 3, 1)  # [1, H, W, 2]
            flow_bwd = of_model(f2, f1)[-1].permute(0, 2, 3, 1)

            forward_flows.append(flow_fwd.to(dtype=dtype))
            backward_flows.append(flow_bwd.to(dtype=dtype))

    return forward_flows, backward_flows



def flow_warp(latent, flow):
    """
    Warp a latent frame using a flow field (bilinear grid sample).

    Args:
        latent: [B, C, H, W]
        flow:   [B, H, W, 2]  pixel displacements (dx, dy)

    Returns:
        warped: [B, C, H, W]
    """
    B, C, H, W = latent.shape
    device = latent.device

    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=device, dtype=latent.dtype),
        torch.arange(W, device=device, dtype=latent.dtype),
        indexing='ij'
    )
    # flow: [B, H, W, 2] where flow[...,0]=dx, flow[...,1]=dy
    grid_x = grid_x.unsqueeze(0) + flow[..., 0]
    grid_y = grid_y.unsqueeze(0) + flow[..., 1]

    # Normalize to [-1, 1]
    grid_x = 2.0 * grid_x / (W - 1) - 1.0
    grid_y = 2.0 * grid_y / (H - 1) - 1.0

    grid = torch.stack([grid_x, grid_y], dim=-1)  # [B, H, W, 2]
    warped = F.grid_sample(latent, grid, mode='bilinear',
                           padding_mode='border', align_corners=True)
    return warped


def warp_latent_ogwm(latent, flow_px):
    """
    OGWM warp following DGAF-VSR: upsample latent to pixel resolution → warp with
    pixel-space flow → downsample back to latent resolution.

    Args:
        latent:   [B, C, Hl, Wl]
        flow_px:  [1, H, W, 2]  pixel-space displacements from compute_flows

    Returns:
        warped: [B, C, Hl, Wl]
    """
    Hl, Wl = latent.shape[2], latent.shape[3]
    H, W = flow_px.shape[1], flow_px.shape[2]

    # Upsample latent to pixel resolution
    lat_up = F.interpolate(latent, size=(H, W), mode='nearest')

    # Warp at pixel resolution
    flow_b = flow_px.expand(latent.shape[0], -1, -1, -1)
    warped_up = flow_warp(lat_up, flow_b)

    # Downsample back to latent resolution
    warped = F.interpolate(warped_up, size=(Hl, Wl), mode='nearest')
    return warped


def build_enhanced_hint(lq_feature, pred_x0, forward_flows, backward_flows=None, use_forward=True):
    """
    Build 8-channel enhanced hint for VideoControlNet:
      ch 0-3: original LQ latent
      ch 4-7: OGWM-warped pred_x0 of temporal neighbor (zeros at boundaries)

    Args:
        lq_feature:     [B, 4, F, Hl, Wl]
        pred_x0:        [B, 4, F, Hl, Wl]  should be detached
        forward_flows:  list of (F-1) tensors [1, H, W, 2]  pixel-space flow i → i+1
        backward_flows: list of (F-1) tensors [1, H, W, 2]  pixel-space flow i+1 → i, or None
        use_forward:    True  → warp from frame i-1 (forward temporal direction)
                        False → warp from frame i+1 (backward temporal direction)

    Returns:
        hint_enhanced: [B, 8, F, Hl, Wl]
    """
    B, C, F_num, Hl, Wl = lq_feature.shape
    hint_enhanced = torch.zeros(B, 8, F_num, Hl, Wl,
                                device=lq_feature.device,
                                dtype=lq_feature.dtype)

    for i in range(F_num):
        hint_enhanced[:, :4, i] = lq_feature[:, :, i]

        if use_forward:
            # Reference is frame i-1, warped forward to frame i position
            # forward_flows[i-1] is flow from frame i-1 → frame i
            if i == 0:
                hint_enhanced[:, 4:, i] = 0  # no previous frame
            else:
                hint_enhanced[:, 4:, i] = warp_latent_ogwm(
                    pred_x0[:, :, i - 1], forward_flows[i - 1]
                )
        else:
            # Reference is frame i+1, warped backward to frame i position
            # backward_flows[i] is flow from frame i+1 → frame i
            if i == F_num - 1 or backward_flows is None:
                hint_enhanced[:, 4:, i] = 0  # no next frame or no backward flows
            else:
                hint_enhanced[:, 4:, i] = warp_latent_ogwm(
                    pred_x0[:, :, i + 1], backward_flows[i]
                )

    return hint_enhanced

