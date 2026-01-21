import os
import numpy as np
import torch
from tqdm import tqdm
import nibabel as nib
from torch.utils.data import Dataset
import nibabel as nib

"""
volume: brain MRI volume
v_in: vertices of input white matter surface
f_in: faces of ground truth pial surface
v_gt: vertices of input white matter surface
f_gt: faces of ground truth pial surface
"""

class BrainData:
    def __init__(self, volume_path, v_in, v_gt, f_in, f_gt, affine, subid):
        self.v_in = torch.Tensor(v_in)
        self.v_gt = torch.Tensor(v_gt)
        self.f_in = torch.LongTensor(f_in)
        self.f_gt = torch.LongTensor(f_gt)
        # self.volume = torch.Tensor(volume).unsqueeze(0)  # [1, D, H, W]
        self.volume_path = volume_path

        self.affine = torch.Tensor(affine)               # [4, 4]
        self.subid = subid                               # ← 新增

class BrainDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, i):
        brain = self.data_list[i]

        img = nib.load(brain.volume_path)
        volume = img.get_fdata()
        volume = volume / volume.max()  # normalize
        volume = torch.Tensor(volume).unsqueeze(0)  # [1, D, H, W]

        return (
            volume,      # [1, D, H, W]
            brain.v_gt,        # [N, 3]
            brain.f_gt,        # [F, 3]
            brain.v_in,        # [N, 3]
            brain.f_in,        # [F, 3]
            brain.affine,      # [4, 4]
            brain.subid        # ← 新增
        )
    
def load_mri(path):
    
    brain = nib.load(path)
    brain_arr = brain.get_fdata()
    # brain_arr = brain_arr / 255.
    brain_arr = brain_arr / brain_arr.max()
    volume_shape = brain_arr.shape[:3]
    affine = brain.affine
    # # ====== change to your own transformation ======
    # # transpose and clip the data to [192,224,192]
    # brain_arr = brain_arr.transpose(1,2,0)
    # brain_arr = brain_arr[::-1,:,:]
    # brain_arr = brain_arr[:,:,::-1]
    # brain_arr = brain_arr[32:-32, 16:-16, 32:-32]
    # #================================================
    
    return brain_arr.copy(), volume_shape, affine


def load_surf(path, volume_shape, affine):
    v, f = nib.freesurfer.io.read_geometry(path)
    # ✅ 关键修复：显式转换为本地字节序的 float32 / int64
    v = np.array(v, dtype=np.float32)      # 自动处理字节序 + 转 float32
    f = np.array(f, dtype=np.int64)        # 自动处理字节序 + 转 int64（PyTorch LongTensor 需要 int64
    # ====== change to your own transformation ======
    # # transpose and clip the data to [192,224,192]
    # v = v[:,[0,2,1]]
    # v[:,0] = v[:,0] - 32
    # v[:,1] = - v[:,1] - 15
    # v[:,2] = v[:,2] - 32

    # # normalize to [-1, 1]
    # v = v + 128
    # v = (v - [96, 112, 96]) / 112
    # f = f.astype(np.int32)
    #================================================
    # Convert to voxel space
    v_tmp = np.ones([v.shape[0], 4])
    v_tmp[:, :3] = v
    v = v_tmp.dot(np.linalg.inv(affine).T)[:, :3]
    
    D, H, W = volume_shape   # 提取维度
    # 归一化因子：将体素坐标 [0, D-1] 映射到 [-1, 1]
    norm_scale = np.array([W - 1, H - 1, D - 1])  # (W, H, D)
    v = v.astype(np.float32)  # 👈 添加这行
    v = 2 * v / norm_scale - 1

    return v, f
    

def process_surface_inverse(v, f, volume_shape, affine):
    """
    inversed preprocessing to transform the surface to its original space
    """
    D, H, W = volume_shape
    norm_scale = np.array([W - 1, H - 1, D - 1])  # (W, H, D)
    # Step 1: [-1, 1] → 体素坐标（无偏移）
    v = (v + 1) * norm_scale / 2  # (N, 3)

    # 5T 体素坐标变成物理空间吧
    v_tmp = np.ones((v.shape[0], 4))
    v_tmp[:, :3] = v
    v = v_tmp.dot(affine.T)[:, :3]

    return v, f       


def load_data(config, subject_list):
    dataset = []
    data_path = config.data_path
    hemisphere = config.hemisphere
    surf_type = config.surf_type
    
    for subid in tqdm(subject_list, desc="Loading subjects"):
        try:
            # 构建所有必要文件路径
            mri_path = os.path.join(data_path, subid, "image", "brain_high.nii.gz")
            surf_path_gt = os.path.join(data_path, subid, "surf", f"{hemisphere}_low_signal_{surf_type}.white")
            
            if surf_type == "inner":
                surf_path_in = os.path.join(data_path, subid, "surf", f"{hemisphere}.white")
            elif surf_type == "outer":
                surf_path_in = os.path.join(data_path, subid, "surf", f"{hemisphere}.pial")
            else:
                raise ValueError(f"Unknown surf_type: {surf_type}")

            # 检查所有文件是否存在
            missing_files = []
            if not os.path.exists(mri_path):
                missing_files.append(mri_path)
            if not os.path.exists(surf_path_gt):
                missing_files.append(surf_path_gt)
            if not os.path.exists(surf_path_in):
                missing_files.append(surf_path_in)

            if missing_files:
                print(f"⚠️ Skipping subject {subid}: missing files:")
                for f in missing_files:
                    print(f"    - {f}")
                continue  # 跳过当前受试者

            # 加载数据
            volume, volume_shape, affine = load_mri(mri_path)
            v_gt, f_gt = load_surf(surf_path_gt, volume_shape, affine)
            v_in, f_in = load_surf(surf_path_in, volume_shape, affine)

            braindata = BrainData(
                volume_path=mri_path,
                v_in=v_in,
                v_gt=v_gt,
                f_in=f_in,
                f_gt=f_gt,
                affine=affine,
                subid=subid
            )
            dataset.append(braindata)

        except Exception as e:
            print(f"❌ Error loading subject {subid}: {e}")
            continue  # 跳过出错的受试者

    print(f"✅ Successfully loaded {len(dataset)} / {len(subject_list)} subjects.")
    return BrainDataset(dataset)