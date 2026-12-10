import torch


def warp(tenInput, tenFlow):
    orig_dtype = tenInput.dtype
    tenInput = tenInput.float()
    tenFlow = tenFlow.float()

    height, width = tenFlow.shape[2], tenFlow.shape[3]
    tenHorizontal = torch.arange(
        width, dtype=torch.float, device=tenFlow.device
    ) * (2.0 / (width - 1)) - 1.0
    tenHorizontal = tenHorizontal.view(1, 1, 1, width).expand(
        tenFlow.shape[0], -1, height, -1
    )
    tenVertical = torch.arange(
        height, dtype=torch.float, device=tenFlow.device
    ) * (2.0 / (height - 1)) - 1.0
    tenVertical = tenVertical.view(1, 1, height, 1).expand(
        tenFlow.shape[0], -1, -1, width
    )
    tenGrid = torch.cat([tenHorizontal, tenVertical], 1)

    tenFlow = torch.cat([
        tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
        tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
    ], 1)

    grid = (tenGrid + tenFlow).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput,
        grid=grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).to(orig_dtype)
