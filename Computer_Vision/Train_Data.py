import os, sys, shutil

try:                                    # running as a file
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:                       # running inside a notebook cell
    HERE = "/Workspace/Users/detectronbro@gmail.com/Computer_Vision"
sys.path.append(HERE)

# Python imports are case-sensitive, so check the names first
NEEDED = ["Load_data.py", "Dataloader.py", "inference.py", "NNUnet.py"]
if os.path.isdir(HERE):
    present = os.listdir(HERE)
    missing = [f for f in NEEDED if f not in present]
    if missing:
        raise FileNotFoundError(f"Missing in {HERE}: {missing}. Files found: {present}")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from NNUnet import UNet
from Dataloader import PatchDataset3D
from inference import predict_volume
from Load_data import DataConfig, load_patients

QUICK_TEST = True                       # first run: True. When it finishes without errors: False

TRAIN_IDS, VAL_IDS = [1, 2, 3], [4]     # patient 5 stays untouched for the final test
EPOCHS    = 2 if QUICK_TEST else 100
VAL_EVERY = 1 if QUICK_TEST else 5
N_PATCHES = 8 if QUICK_TEST else 200
LOCAL_DIR = "/tmp/ms_run"
SAVE_DIR  = "/Volumes/images/default/patientdata"


def dice_loss(pred, target, smooth=1e-6):
    pred = F.softmax(pred, dim=1)
    target = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (pred * target).sum(dim=dims)
    dice = (2 * inter + smooth) / (pred.sum(dim=dims) + target.sum(dim=dims) + smooth)
    return 1 - dice.mean()


def validate(model, patients, ids, device):
    scores = []
    for pid in ids:
        gt = patients[pid]["lesion"]
        if gt.sum() == 0:
            continue
        pred = predict_volume(model, patients[pid]["image"], device, overlap=0.25) > 0.5
        scores.append(2 * (pred & gt).sum() / (pred.sum() + gt.sum() + 1e-8))
    return float(np.mean(scores)) if scores else float("nan")


def save(model, name):
    """Save locally, then copy to the volume so it survives a cluster restart."""
    local = os.path.join(LOCAL_DIR, name)
    torch.save(model.state_dict(), local)
    try:
        shutil.copy(local, os.path.join(SAVE_DIR, name))
    except OSError as err:
        print(f"could not copy {name} to {SAVE_DIR}: {err} (still saved at {local})")


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(LOCAL_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model = UNet(channels=[2, 16, 32, 64, 128])
    model.final = nn.Conv3d(model.final.in_channels, 2, kernel_size=1)
    model = model.to(device)

    with torch.no_grad():               # fail in seconds if the model is wrong
        out = model(torch.zeros(1, 2, 64, 64, 64, device=device))
    if out.shape != (1, 2, 64, 64, 64):
        raise ValueError(f"UNet output is {tuple(out.shape)}, expected (1, 2, 64, 64, 64)")

    patients = load_patients(DataConfig(cache_dir="/tmp/ms_cache"))
    train_dl = DataLoader(PatchDataset3D(patients, ids=TRAIN_IDS, n_per_epoch=N_PATCHES),
                          batch_size=2, num_workers=0, pin_memory=device.type == "cuda")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ce_loss_fn = nn.CrossEntropyLoss()
    best = -1.0

    for e in range(EPOCHS):
        model.train()
        total = 0.0
        for x, target in train_dl:
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = ce_loss_fn(pred, target) + dice_loss(pred, target)
            loss.backward()
            optimizer.step()
            total += loss.item()

        msg = f"epoch {e+1}: train loss {total/len(train_dl):.4f}"
        save(model, "last.pth")
        if (e + 1) % VAL_EVERY == 0 or e + 1 == EPOCHS:
            d = validate(model, patients, VAL_IDS, device)
            msg += f" | val Dice {d:.3f}"
            if d > best:
                best = d
                save(model, "best.pth")
        print(msg)


if __name__ == "__main__":
    main()