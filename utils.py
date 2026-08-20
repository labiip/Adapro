import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops
import numpy as np
import scipy
import math
import os
import cv2

class qkv_transform(nn.Conv1d):
    """Conv1d for qkv_transform"""

def str2bool(v):
    if v.lower() in ['true', 1]:
        return True
    elif v.lower() in ['false', 0]:
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count



def get_largest_fillhole(binary_batch):
    """
    """
    B, C, H, W = binary_batch.shape
    # B = 1
    if B==1:
        binary_batch = binary_batch.squeeze()
        label_image = label(binary_batch, connectivity=2)
        regions = regionprops(label_image)
        
        area_list = [region.area for region in regions]
        if area_list:
            idx_max = np.argmax(area_list)
            binary_batch[label_image != idx_max + 1] = 0
        return scipy.ndimage.binary_fill_holes(np.asarray(binary_batch).astype(int))
    else:
        result = np.zeros_like(binary_batch, dtype=np.uint8)
        for i in range(B):
            binary = binary_batch[i, 0]  # shape: (H, W)

            label_image = label(binary, connectivity=2)
            regions = regionprops(label_image)

            area_list = [region.area for region in regions]
            if area_list:
                idx_max = np.argmax(area_list)
                binary[label_image != idx_max + 1] = 0

            filled = scipy.ndimage.binary_fill_holes(binary.astype(int))
            result[i, 0] = filled.astype(np.uint8)

    return result

def update_ema_variables(model, ema_model, alpha, global_step):
    # teacher network: ema_model
    # student network: model
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)
        

def get_lambda(iter_num, total_iter, max_lambda=1.0):
    """
    Gaussian warm-up function for unsupervised loss weight.
    Args:
        iter_num: current iteration
        total_iter: total training iterations (or ramp-up iterations)
        max_lambda: maximum weight
    """
    return max_lambda * math.exp(-5 * (1 - iter_num / total_iter) ** 2)

              

def post(output, threshold=0.7):
    device = output.device  
    output = torch.sigmoid(output).data.cpu().numpy()
    output_ = (output > 0.5).astype(int)
    mask   = (output > threshold).astype(np.uint8)         
    pseudo = output_ * mask
    # pseudo = output_
    #####
    output_ = get_largest_fillhole(pseudo).astype(np.uint8)
    output_ = torch.from_numpy(output_).float().unsqueeze(0).unsqueeze(0).to(device)
    
    return output_


def to_onehot(gt_seg, num_classes):
    mask_onehot = F.one_hot(gt_seg, num_classes=num_classes)  
    mask_onehot = mask_onehot.permute(0, 3, 1, 2).float()
    return mask_onehot
