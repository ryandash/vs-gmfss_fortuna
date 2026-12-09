import torch
import torch.nn.functional as F

from .geometry import coords_grid, generate_window_grid, normalize_coords


def global_correlation_softmax(feature0, feature1,
                               pred_bidir_flow=False,
                               return_prob=True,
                               ):
    # Global matching. The fused path computes softmax(QK^T / sqrt(C)) @ grid
    # without materializing the quadratic correlation tensor. This is the only
    # result GMFlow inference consumes; retain the original probability-returning
    # path for callers that explicitly need the correlation probabilities.
    b, c, h, w = feature0.shape
    init_grid = coords_grid(b, h, w).to(feature0)
    grid = init_grid.view(b, 2, -1).permute(0, 2, 1)

    if not return_prob:
        query = feature0.flatten(2).transpose(1, 2).contiguous()
        key = feature1.flatten(2).transpose(1, 2).contiguous()
        # Pad the 2D coordinate values to an 8-wide head dimension so CUDA
        # fused-attention backends that require aligned value dimensions can
        # be selected. The six padded channels are zero and are discarded.
        value = F.pad(grid, (0, 6))

        if pred_bidir_flow:
            query = torch.cat((query, key), dim=0)
            key = torch.cat((key, query[:b]), dim=0)
            value = value.repeat(2, 1, 1)
            init_grid = init_grid.repeat(2, 1, 1, 1)

        correspondence = F.scaled_dot_product_attention(
            query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1), dropout_p=0.0
        ).squeeze(1)[..., :2].view(-1, h, w, 2).permute(0, 3, 1, 2)
        return correspondence - init_grid, None

    feature0 = feature0.view(b, c, -1).permute(0, 2, 1)
    feature1 = feature1.view(b, c, -1)
    correlation = torch.matmul(feature0, feature1).view(b, h, w, h, w) / (c ** 0.5)
    correlation = correlation.view(b, h * w, h * w)

    if pred_bidir_flow:
        correlation = torch.cat((correlation, correlation.permute(0, 2, 1)), dim=0)
        init_grid = init_grid.repeat(2, 1, 1, 1)
        grid = grid.repeat(2, 1, 1)

    prob = F.softmax(correlation, dim=-1)
    correspondence = torch.matmul(prob, grid).view(-1, h, w, 2).permute(0, 3, 1, 2)
    return correspondence - init_grid, prob


def local_correlation_softmax(feature0, feature1, local_radius,
                              padding_mode='zeros',
                              ):
    b, c, h, w = feature0.size()
    coords_init = coords_grid(b, h, w).to(feature0)  # [B, 2, H, W]
    coords = coords_init.view(b, 2, -1).permute(0, 2, 1)  # [B, H*W, 2]

    local_h = 2 * local_radius + 1
    local_w = 2 * local_radius + 1

    window_grid = generate_window_grid(-local_radius, local_radius,
                                       -local_radius, local_radius,
                                       local_h, local_w, device=feature0.device).to(feature0.dtype)  # [2R+1, 2R+1, 2]
    window_grid = window_grid.reshape(-1, 2).repeat(b, 1, 1, 1)  # [B, 1, (2R+1)^2, 2]
    sample_coords = coords.unsqueeze(-2) + window_grid  # [B, H*W, (2R+1)^2, 2]

    sample_coords_softmax = sample_coords

    # exclude coords that are out of image space
    valid_x = (sample_coords[:, :, :, 0] >= 0) & (sample_coords[:, :, :, 0] < w)  # [B, H*W, (2R+1)^2]
    valid_y = (sample_coords[:, :, :, 1] >= 0) & (sample_coords[:, :, :, 1] < h)  # [B, H*W, (2R+1)^2]

    valid = valid_x & valid_y  # [B, H*W, (2R+1)^2], used to mask out invalid values when softmax

    # normalize coordinates to [-1, 1]
    sample_coords_norm = normalize_coords(sample_coords, h, w)  # [-1, 1]
    window_feature = F.grid_sample(feature1, sample_coords_norm,
                                   padding_mode=padding_mode, align_corners=True
                                   ).permute(0, 2, 1, 3)  # [B, H*W, C, (2R+1)^2]
    feature0_view = feature0.permute(0, 2, 3, 1).view(b, h * w, 1, c)  # [B, H*W, 1, C]

    corr = torch.matmul(feature0_view, window_feature).view(b, h * w, -1) / (c ** 0.5)  # [B, H*W, (2R+1)^2]

    # mask invalid locations
    corr[~valid] = -1e9 if feature0.dtype == torch.float else -1e4

    prob = F.softmax(corr, -1)  # [B, H*W, (2R+1)^2]

    correspondence = torch.matmul(prob.unsqueeze(-2), sample_coords_softmax).squeeze(-2).view(
        b, h, w, 2).permute(0, 3, 1, 2)  # [B, 2, H, W]

    flow = correspondence - coords_init
    match_prob = prob

    return flow, match_prob
