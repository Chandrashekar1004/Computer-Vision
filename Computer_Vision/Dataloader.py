# import numpy as np
# import torch
# from torch.utils.data import Dataset, DataLoader
# # import matplotlib.pyplot as plt
# from Load_data import patients

# def normalize(vol, brain):
#     vals = vol[brain]                                   
#     out = (vol - vals.mean()) / (vals.std() + 1e-8)      
#     out[~brain] = 0                                    
#     return out

# for d in patients.values():
#     d["image"] = np.stack([normalize(d["t1"], d["brain"]),
#                            normalize(d["t2"], d["brain"])]).astype(np.float32)   # (2, 192, 256, 256)


# class PatchDataset3D(Dataset):
#     def __init__(self, patients, ids, patch=(64, 64, 64), n_per_epoch=200, lesion_prob=0.5):
#         self.images  = [patients[i]["image"]  for i in ids]     
#         self.lesions = [patients[i]["lesion"] for i in ids]      
#         self.points  = [np.argwhere(l) for l in self.lesions]  
#         self.patch = patch
#         self.n = n_per_epoch
#         self.lesion_prob = lesion_prob

#     def __len__(self):
#         return self.n

#     def __getitem__(self, _):
#         rng = np.random.default_rng()

#         k = rng.integers(len(self.images))                     
#         image, lesion, points = self.images[k], self.lesions[k], self.points[k]

#         D, H, W = lesion.shape                                   # size of the  volume
#         pd, ph, pw = self.patch                                  # size of the cube

#         if len(points) > 0 and rng.random() < self.lesion_prob:
#             cz, cy, cx = points[rng.integers(len(points))]       
#         else:
#             cz, cy, cx = rng.integers(D), rng.integers(H), rng.integers(W)   

#         z0 = int(np.clip(cz - pd // 2, 0, D - pd))               
#         y0 = int(np.clip(cy - ph // 2, 0, H - ph))               
#         x0 = int(np.clip(cx - pw // 2, 0, W - pw))

#         x = image[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]         
#         y = lesion[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]           # (64, 64, 64)

#         return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


# class TileDataset(Dataset):             # new: for testing, tiles the volume in a fixed order
#     def __init__(self, image, patch=(64, 64, 64), overlap=0.5):
#         self.image, self.patch = image, patch                    # image: (C, D, H, W)
#         _, D, H, W = image.shape

#         def starts(size, p):
#             step = max(1, int(p * (1 - overlap)))
#             pos = list(range(0, size - p + 1, step))
#             if pos[-1] != size - p:
#                 pos.append(size - p)                             # the last tile must reach the end
#             return pos

#         self.corners = [(z, y, x) for z in starts(D, patch[0])
#                                   for y in starts(H, patch[1])
#                                   for x in starts(W, patch[2])]

#     def __len__(self):
#         return len(self.corners)

#     def __getitem__(self, i):
#         z0, y0, x0 = self.corners[i]
#         pd, ph, pw = self.patch
#         cube = self.image[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
#         return torch.from_numpy(cube), torch.tensor([z0, y0, x0])    # the tile and its corner
# # train_ds = PatchDataset3D(patients, ids=[1, 2, 3, 4])           
# # train_loader = DataLoader(train_ds, batch_size=2, num_workers=0)


# # x, y = next(iter(train_loader))
# # print(x.shape, y.shape)                  # (2, 2, 64, 64, 64) and (2, 64, 64, 64)
# # print(x.dtype, y.dtype)                  # float32 and int64
# # print("lesion fraction:", y.float().mean().item())

# # z = 32                                                           # a slice in the middle of the cube
# # plt.imshow(x[0, 1, z, :, :], cmap="gray")                        # item 0, channel 1 (T2), slice z
# # plt.imshow(np.ma.masked_where(y[0, z, :, :] == 0, y[0, z, :, :]), cmap="autumn", alpha=0.6)
# # plt.axis("off")
# # plt.show()

import numpy as np
import torch
from torch.utils.data import Dataset


def _check_fits(shape, patch, name):
    if any(s < p for s, p in zip(shape, patch)):
        raise ValueError(f"{name}: volume {tuple(shape)} is smaller than the patch {tuple(patch)}")


class PatchDataset3D(Dataset):
    """Training: every call returns one random cube, half of them centered on a lesion."""
    def __init__(self, patients, ids, patch=(64, 64, 64), n_per_epoch=200, lesion_prob=0.5):
        self.images  = [patients[i]["image"]  for i in ids]      # (2, D, H, W), already normalized
        self.lesions = [patients[i]["lesion"] for i in ids]      # (D, H, W) bool
        for i, l in zip(ids, self.lesions):
            _check_fits(l.shape, patch, f"patient {i}")
        self.points = [np.argwhere(l) for l in self.lesions]     # coordinates of every lesion voxel
        self.patch = patch
        self.n = n_per_epoch
        self.lesion_prob = lesion_prob

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        rng = np.random.default_rng()

        k = rng.integers(len(self.images))                       # random patient
        image, lesion, points = self.images[k], self.lesions[k], self.points[k]

        D, H, W = lesion.shape                                   # size of the volume
        pd, ph, pw = self.patch                                  # size of the cube

        if len(points) > 0 and rng.random() < self.lesion_prob:
            cz, cy, cx = points[rng.integers(len(points))]       # center on a random lesion voxel
        else:
            cz, cy, cx = rng.integers(D), rng.integers(H), rng.integers(W)

        z0 = int(np.clip(cz - pd // 2, 0, D - pd))
        y0 = int(np.clip(cy - ph // 2, 0, H - ph))
        x0 = int(np.clip(cx - pw // 2, 0, W - pw))

        x = image[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]         # (2, 64, 64, 64)
        y = lesion[z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]           # (64, 64, 64)

        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y).astype(np.int64)))


class TileDataset(Dataset):
    """Testing: tiles one volume in a fixed order, and returns each tile with its corner."""
    def __init__(self, image, patch=(64, 64, 64), overlap=0.5):
        self.image, self.patch = image, patch                    # image: (C, D, H, W)
        _, D, H, W = image.shape
        _check_fits((D, H, W), patch, "test volume")

        def starts(size, p):
            step = max(1, int(p * (1 - overlap)))
            pos = list(range(0, size - p + 1, step))
            if pos[-1] != size - p:
                pos.append(size - p)                             # the last tile must reach the end
            return pos

        self.corners = [(z, y, x) for z in starts(D, patch[0])
                                  for y in starts(H, patch[1])
                                  for x in starts(W, patch[2])]

    def __len__(self):
        return len(self.corners)

    def __getitem__(self, i):
        z0, y0, x0 = self.corners[i]
        pd, ph, pw = self.patch
        cube = self.image[:, z0:z0 + pd, y0:y0 + ph, x0:x0 + pw]
        return torch.from_numpy(np.ascontiguousarray(cube)), torch.tensor([z0, y0, x0])


if __name__ == "__main__":                 # a quick self-check, only runs when you execute this file directly
    import matplotlib.pyplot as plt
    from torch.utils.data import DataLoader
    from Load_data import DataConfig, load_patients

    patients = load_patients(DataConfig())
    train_ds = PatchDataset3D(patients, ids=[1, 2, 3, 4])
    x, y = next(iter(DataLoader(train_ds, batch_size=2)))
    print(x.shape, y.shape, x.dtype, y.dtype)                    # (2,2,64,64,64) (2,64,64,64) float32 int64
    print("lesion fraction:", y.float().mean().item())

    z = 32
    plt.imshow(x[0, 1, z], cmap="gray")
    plt.imshow(np.ma.masked_where(y[0, z] == 0, y[0, z]), cmap="autumn", alpha=0.6)
    plt.axis("off")
    plt.show()