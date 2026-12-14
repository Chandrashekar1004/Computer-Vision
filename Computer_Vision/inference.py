import numpy as np
import torch
from torch.utils.data import DataLoader
from Dataloader import TileDataset


@torch.no_grad()
def predict_volume(model, image, device, patch=(64, 64, 64), overlap=0.5, batch_size=4):
    """Slide a window over one volume, predict each tile, average the overlaps.
    image: numpy (C, D, H, W). Returns lesion probability, shape (D, H, W)."""
    model.eval()
    dl = DataLoader(TileDataset(image, patch, overlap), batch_size=batch_size, shuffle=False)

    _, D, H, W = image.shape
    pd, ph, pw = patch
    prob  = np.zeros((D, H, W), dtype=np.float32)     # running sum of predictions
    count = np.zeros((D, H, W), dtype=np.float32)     # how many tiles covered each voxel

    for x, corners in dl:
        p = model(x.to(device)).softmax(dim=1)[:, 1].cpu().numpy()      # lesion probability per tile
        for b in range(p.shape[0]):
            z0, y0, x0 = corners[b].tolist()
            prob [z0:z0 + pd, y0:y0 + ph, x0:x0 + pw] += p[b]
            count[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw] += 1

    assert count.min() >= 1, "some voxels were never covered by a tile"
    return prob / count