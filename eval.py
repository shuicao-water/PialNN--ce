import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from config import load_config
from data.dataload import load_data, BrainDataset, process_surface_inverse
from model.pialnn import PialNN
from utils import compute_normal, save_mesh_obj, compute_distance
import os
import pandas as pd
import nibabel as nib


if __name__ == '__main__':
    
    """set device"""
    if torch.cuda.is_available():
        device_name = "cuda:0"
    else:
        device_name = "cpu"
    device = torch.device(device_name)


    """load configuration"""
    config = load_config()


    """load dataset"""
    print("----------------------------")
    print("Start loading dataset ...")
    # test_data = load_data(data_path = config.data_path,
    #                       hemisphere = config.hemisphere)
    # n_data = len(test_data)
    # L,W,H = test_data[0].volume[0].shape  # shape of MRI
    # LWHmax = max([L,W,H])

    # test_set = BrainDataset(test_data)
    # testloader = DataLoader(test_set, batch_size=1, shuffle=True)
    # print("Finish loading dataset. There are total {} subjects.".format(n_data))
    # print("----------------------------")

    # --------------------------
    # read CSV to get train/valid subjects
    # --------------------------
    split_csv = os.path.join(config.datasplit_csv)
    split_df = pd.read_csv(split_csv)
    
    test_subjects = split_df[split_df["split"] == "test"]["subject_id"].tolist()
    print(f"{len(test_subjects)} test subjects")
    # --------------------------
    # load dataset
    # --------------------------
    print("load dataset ...")
    testset = load_data(config, subject_list=test_subjects)
    testloader = DataLoader(testset, batch_size=1, shuffle=True)

    # print("Finish loading dataset. There are total {} subjects.".format(n_data))
    print("----------------------------")


    """load model"""
    print("Start loading model ...")
    model = PialNN(config.nc, config.K, config.n_scale).to(device)
    model.load_state_dict(torch.load(f"{config.save_model_path}/pialnn_model_"+config.hemisphere+f"_{config.surf_type}_"+f"{config.n_epoch}epochs"+".pt",
                                     map_location=device))
    # model.initialize(L, W, H, device)
    print("Finish loading model")
    print("----------------------------")
    
    
    """evaluation"""
    print("Start evaluation ...")
    with torch.no_grad():
        CD = []
        AD = []
        HD = []
        for idx, data in tqdm(enumerate(testloader)):
            volume_in, v_gt, f_gt, v_in, f_in, affine, subid  = data
           
            # 注意：subid 是一个字符串，但 DataLoader 会把它变成 tuple 或 list（因为 batch_size=1）
            # 所以要取第一个元素
            subid = subid[0]  # 因为 batch_size=1

            volume_in = volume_in.to(device)
            v_gt = v_gt.to(device)
            f_gt = f_gt.to(device)
            v_in = v_in.to(device)
            f_in = f_in.to(device)
            affine = affine.to(device)
            B, _, D, H, W = volume_in.shape
            volume_shape = (D, H, W)   # 注意：这是 (Depth, Height, Width)，对应原始 MRI 的 (x,y,z) 轴顺序？

            # set n_smooth > 1 if the mesh quality is not good
            v_pred = model(v=v_in, f=f_in, volume=volume_in,
                           n_smooth=config.n_smooth, lambd=config.lambd)

            v_pred_eval = v_pred[0].cpu().numpy() #* LWHmax/2 + [L/2,W/2,H/2]
            f_pred_eval = f_in[0].cpu().numpy()
            v_gt_eval = v_gt[0].cpu().numpy() #* LWHmax/2 + [L/2,W/2,H/2]
            f_gt_eval = f_gt[0].cpu().numpy()
            affine = affine[0].cpu().numpy()  

             # === 反变换到物理空间（mm）===
            v_pred_phys, f_pred_phys = process_surface_inverse(
                v_pred[0].cpu().numpy(), f_in[0].cpu().numpy(), volume_shape, affine
            )
            v_gt_phys, f_gt_phys = process_surface_inverse(
                v_gt[0].cpu().numpy(), f_gt[0].cpu().numpy(), volume_shape, affine
            )

            # === 计算物理空间的距离指标 ===
            cd, assd, hd = compute_distance(
                v_pred_phys, v_gt_phys,
                f_pred_phys, f_gt_phys,
                config.n_test_pts
            )
            # # compute distance-based metrics
            # cd, assd, hd = compute_distance(v_pred_eval, v_gt_eval,
            #                                 f_pred_eval, f_gt_eval, config.n_test_pts)
            CD.append(cd)
            AD.append(assd)
            HD.append(hd)

            if config.save_mesh_eval:
                print(config.save_mesh_eval)
                # path_save_mesh = f"{config.save_surf_path}/pialnn_mesh_eval_"\
                #         +config.hemisphere+f"_{config.surf_type}"+"_subject"+str(idx)+".white"
                path_save_mesh = os.path.join(
                        config.save_surf_path,
                        f"pialnn_mesh_eval_{config.hemisphere}_{config.surf_type}_{subid}.white"
                )
                # normal = compute_normal(v_pred, f_in)
                # n_pred_eval = normal[0].cpu().numpy()
                # save_mesh_obj(v_pred_eval, f_pred_eval, n_pred_eval, path_save_mesh)

                v_pred, f_in = process_surface_inverse(v_pred_eval, f_pred_eval, volume_shape, affine)
                # 2. 保存为 FreeSurfer 格式（.white / .pial 等）
                nib.freesurfer.io.write_geometry(path_save_mesh, v_pred, f_in)
            # break
    print(f"{config.hemisphere}, {config.surf_type}")
    print("CD: Mean={}, Std={}".format(np.mean(CD), np.std(CD)))
    print("AD: Mean={}, Std={}".format(np.mean(AD), np.std(AD)))
    print("HD: Mean={}, Std={}".format(np.mean(HD), np.std(HD)))
    print("Finish evaluation.")
    print("----------------------------")

