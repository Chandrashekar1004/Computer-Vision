# import numpy as np
# import torch
# import nibabel as nib
# import torch.nn.functional as F

# def load(path):
#     return nib.load(path).get_fdata(dtype=np.float32)

# def downsample_xy(vol, size=256, is_mask=False):
#     t = torch.from_numpy(vol.astype(np.float32))[None]            # (1, D, 512, 512)
#     out = F.interpolate(t, size=(size, size), mode="area")[0].numpy()
#     return out > 0.5 if is_mask else out

# root = "/Volumes/images/default/patientdata/3D-MR-MS_patient01-05"
# patients = {}

# for pid in range(1, 6):
#     p = f"{root}/patient{pid:02d}/patient{pid:02d}"

#     t1     = load(p + "_T1W.nii.gz")    
#     t2     = load(p + "_T2W.nii.gz")
#     brain  = load(p + "_brainmask.nii.gz") > 0.5
#     lesion = load(p + "_consensus_gt.nii.gz") > 0.5

#     patients[pid] = {
#         "t1": downsample_xy(t1),
#         "t2": downsample_xy(t2),
#         "brain":  downsample_xy(brain,  is_mask=True),
#         "lesion": downsample_xy(lesion, is_mask=True),
#     }
#     print(pid, patients[pid]["t1"].shape, "lesion voxels:", patients[pid]["lesion"].sum())




"""Load, preprocess and cache the 3D-MR-MS patients (T1, T2, brain mask, consensus lesion mask)."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataConfig:
    root: str = "/Volumes/images/default/patientdata/3D-MR-MS_patient01-05"
    cache_dir: str = "/local_disk0/ms_cache"      # fast local disk; copy to a volume if you want to keep it
    size: int = 256                               # in-plane size after downsampling (512 -> 256)
    modalities: tuple = ("T1W", "T2W")            # channel order: the model learns this order, never change it


# ---------------------------------------------------------------- reading
def _path(cfg: DataConfig, pid: int, name: str) -> Path:
    return Path(cfg.root) / f"patient{pid:02d}" / f"patient{pid:02d}_{name}.nii.gz"


def load_raw(cfg: DataConfig, pid: int):
    """Read the 4 files of one patient and check that they live on the same grid."""
    names = [*cfg.modalities, "brainmask", "consensus_gt"]
    imgs = {}
    for n in names:
        p = _path(cfg, pid, n)
        if not p.exists():
            raise FileNotFoundError(f"missing file: {p}")
        imgs[n] = nib.load(str(p))

    ref = imgs[names[0]]
    for n, im in imgs.items():
        same_grid = (
            im.shape == ref.shape
            and np.allclose(im.affine[:3, :3], ref.affine[:3, :3], atol=1e-3)   # same spacing and direction
            and np.allclose(im.affine[:3, 3], ref.affine[:3, 3], atol=0.5)      # origin within 0.5 mm
        )
        if not same_grid:
            raise ValueError(f"patient {pid}: '{n}' is not aligned with '{names[0]}':\n{im.affine - ref.affine}")
    vols = {n: im.get_fdata(dtype=np.float32) for n, im in imgs.items()}
    meta = {
        "shape": tuple(int(s) for s in ref.shape),
        "zooms": tuple(float(z) for z in ref.header.get_zooms()[:3]),
        "affine": ref.affine,
    }
    return vols, meta


# ---------------------------------------------------------------- preprocessing
def downsample_xy(vol: np.ndarray, size: int, is_mask: bool = False) -> np.ndarray:
    """(D, H, W) -> (D, size, size). Area averaging; masks are averaged, then thresholded at 0.5."""
    t = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None]   # slices act as channels
    out = F.interpolate(t, size=(size, size), mode="area")[0].numpy()
    return out > 0.5 if is_mask else out


def zscore_in_mask(vol: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """MRI has no absolute units: z-score using brain voxels only, background set to 0."""
    if not mask.any():
        raise ValueError("empty brain mask")
    vals = vol[mask]
    out = (vol - vals.mean()) / (vals.std() + 1e-8)
    out[~mask] = 0
    return out.astype(np.float32)


def preprocess_patient(cfg: DataConfig, pid: int):
    vols, meta = load_raw(cfg, pid)

    brain = downsample_xy(vols["brainmask"] > 0.5, cfg.size, is_mask=True)
    lesion_full = vols["consensus_gt"] > 0.5
    lesion = downsample_xy(lesion_full, cfg.size, is_mask=True)
    image = np.stack([zscore_in_mask(downsample_xy(vols[m], cfg.size), brain) for m in cfg.modalities])

    scale = (meta["shape"][1] / cfg.size) ** 2                    # each new pixel covers this many old ones
    kept = lesion.sum() * scale / max(int(lesion_full.sum()), 1)
    log.info("patient %02d: image %s, lesion voxels %d (%.0f%% of the original volume kept)",
             pid, image.shape, lesion.sum(), 100 * kept)
    return {"image": image, "brain": brain, "lesion": lesion}, meta


# ---------------------------------------------------------------- caching
def cache_patient(cfg: DataConfig, pid: int, overwrite: bool = False) -> Path:
    """Preprocess once, save to disk. Written to a temp folder first, so a crash never leaves a half-written cache."""
    out = Path(cfg.cache_dir) / f"patient{pid:02d}"
    if out.exists() and not overwrite:
        return out

    data, meta = preprocess_patient(cfg, pid)
    tmp = out.with_name(out.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    np.save(tmp / "image.npy", data["image"])
    np.save(tmp / "brain.npy", data["brain"].astype(np.uint8))
    np.save(tmp / "lesion.npy", data["lesion"].astype(np.uint8))
    np.save(tmp / "affine.npy", meta["affine"])
    (tmp / "meta.json").write_text(json.dumps({"shape": meta["shape"], "zooms": meta["zooms"]}))
    if out.exists():
        for f in out.iterdir():
            f.unlink()
        out.rmdir()
    tmp.rename(out)
    return out


def load_patients(cfg: DataConfig, ids=range(1, 6), mmap: bool = False) -> dict:
    """Returns {pid: {"image": (C,D,H,W) float32, "brain": bool, "lesion": bool}}."""
    patients = {}
    for pid in ids:
        d = cache_patient(cfg, pid)
        patients[pid] = {
            "image": np.load(d / "image.npy", mmap_mode="r" if mmap else None),
            "brain": np.load(d / "brain.npy").astype(bool),
            "lesion": np.load(d / "lesion.npy").astype(bool),
        }
    return patients


# ---------------------------------------------------------------- writing predictions back
def save_prediction(pred: np.ndarray, cfg: DataConfig, pid: int, path: str) -> None:
    """Upsample a (D, size, size) mask to the original grid (nearest neighbour) and save as NIfTI."""
    d = Path(cfg.cache_dir) / f"patient{pid:02d}"
    meta = json.loads((d / "meta.json").read_text())
    affine = np.load(d / "affine.npy")
    t = torch.from_numpy(pred.astype(np.float32))[None, None]
    full = F.interpolate(t, size=tuple(meta["shape"]), mode="nearest")[0, 0].numpy().astype(np.uint8)
    nib.save(nib.Nifti1Image(full, affine), path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load_patients(DataConfig())