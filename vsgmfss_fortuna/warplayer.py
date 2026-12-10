import torch
from torch._subclasses.fake_tensor import is_fake


backwarp_tenGrid = {}


def warp(tenInput, tenFlow):
    orig_dtype = tenInput.dtype
    tenInput = tenInput.float()
    tenFlow = tenFlow.float()

    k = (str(tenFlow.device), str(tenFlow.size()))
    if is_fake(tenFlow):
        # Never retain FakeTensors in a module-global cache during torch.export.
        tenHorizontal = torch.linspace(
            -1.0, 1.0, tenFlow.shape[3], dtype=torch.float, device=tenFlow.device
        ).view(1, 1, 1, tenFlow.shape[3]).expand(
            tenFlow.shape[0], -1, tenFlow.shape[2], -1
        )
        tenVertical = torch.linspace(
            -1.0, 1.0, tenFlow.shape[2], dtype=torch.float, device=tenFlow.device
        ).view(1, 1, tenFlow.shape[2], 1).expand(
            tenFlow.shape[0], -1, -1, tenFlow.shape[3]
        )
        tenGrid = torch.cat([tenHorizontal, tenVertical], 1)
    else:
        if k not in backwarp_tenGrid:
            tenHorizontal = torch.linspace(
                -1.0, 1.0, tenFlow.shape[3], dtype=torch.float, device=tenFlow.device
            ).view(1, 1, 1, tenFlow.shape[3]).expand(
                tenFlow.shape[0], -1, tenFlow.shape[2], -1
            )
            tenVertical = torch.linspace(
                -1.0, 1.0, tenFlow.shape[2], dtype=torch.float, device=tenFlow.device
            ).view(1, 1, tenFlow.shape[2], 1).expand(
                tenFlow.shape[0], -1, -1, tenFlow.shape[3]
            )
            backwarp_tenGrid[k] = torch.cat([tenHorizontal, tenVertical], 1)
        tenGrid = backwarp_tenGrid[k]

    tenFlow = torch.cat([
        tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
        tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
    ], 1)

    g = (tenGrid + tenFlow).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput,
        grid=g,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).to(orig_dtype)
