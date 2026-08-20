import random
from matplotlib import pyplot as plt
import numpy as np
import torch
from PIL import Image
from perlin_noise import PerlinNoise
from scipy.ndimage import gaussian_filter


def genGaussianKernel(width, height, sigma):
    kernel = np.zeros([width, height])            # creating a blank matrix of kernel size
    for x in range(width):
      for y in range(height):
          kernel[x,y] = 1/(2*np.pi*sigma**2)*np.exp(-((x-width//2)**2+(y-height//2)**2)/(2*sigma**2))     # creating the kernel F = 1/(2*pi*sigma^2) exp(-(x^2+y^2)/(2*sigma^2))
    kernel_2d = kernel/np.sum(kernel)       # Normalizing the kernel
    return kernel_2d


def multi_sine_mask(H, W, num_scales=3, seed=None):
    if seed is not None:
        np.random.seed(seed)
    Y, X = np.mgrid[0:H, 0:W]
    mask = np.zeros((H, W), dtype=np.float32)
    for _ in range(num_scales):
        fx, fy = np.random.uniform(0.5, 3), np.random.uniform(0.5, 3)
        phase = np.random.uniform(0, 2*np.pi)
        mask += np.sin(fx * X / W * 2*np.pi + fy * Y / H * 2*np.pi + phase)
    mask = (mask - mask.min()) / (mask.max() - mask.min())
    return mask


def low_freq_mutate(amp_src, amp_trg, L=0.1, degree=1 ):
    a_src = np.fft.fftshift( amp_src, axes=(-2, -1) )
    a_trg = np.fft.fftshift( amp_trg, axes=(-2, -1) )

    _, h, w = a_src.shape
    b = (np.floor(np.amin((h,w))*L)  ).astype(int)
    c_h = np.floor(h/2.0).astype(int)
    c_w = np.floor(w/2.0).astype(int)
    # print (b)
    h1 = c_h-b
    h2 = c_h+b+1
    w1 = c_w-b
    w2 = c_w+b+1

    # ratio = random.randint(1,10)/10
    ratio = random.uniform(0, degree)

    a_src[:,h1:h2,w1:w2] = a_src[:,h1:h2,w1:w2] * (1-ratio) + a_trg[:,h1:h2,w1:w2] * ratio
    a_src = np.fft.ifftshift( a_src, axes=(-2, -1) )
    return a_src

def low_freq_mutate_np_gauss(amp_src, amp_trg, L, sigma_gaussian):
    a_src = np.fft.fftshift(amp_src, axes=(-2, -1) )
    a_trg = np.fft.fftshift(amp_trg, axes=(-2, -1) )

    _, h, w = a_src.shape
    b = (np.floor(np.amin((h,w))*L)  ).astype(int)
    c_h = np.floor(h/2.0).astype(int)
    c_w = np.floor(w/2.0).astype(int)

    h1 = c_h-b
    h2 = c_h+b+1
    w1 = c_w-b
    w2 = c_w+b+1

    kernel_gauss = genGaussianKernel(h, w, sigma_gaussian)
    
    a_src[:,:,:] = a_trg[:,:,:] * kernel_gauss + a_src[:,:,:] - a_src[:,:,:] * kernel_gauss
    
    a_src = np.fft.ifftshift( a_src, axes=(-2, -1) )
    return a_src

def SAFA(src_img, trg_img, L=0.1, sigma_gaussian = 0.1, num_scales=3):
    # exchange magnitude
    # input: src_img, trg_img
    src_img = src_img
    trg_img = trg_img

    mask_src = src_img != 0
    mask_trg = trg_img != 0

    src_img = src_img * mask_src
    trg_img = trg_img * mask_trg

    src_img_np = src_img #.cpu().numpy()
    trg_img_np = trg_img #.cpu().numpy()

    # get fft of both source and target
    fft_src_np = np.fft.fft2(src_img_np, axes=(-2, -1) )
    fft_trg_np = np.fft.fft2(trg_img_np, axes=(-2, -1) )
    

    # extract amplitude and phase of both ffts
    amp_src, pha_src = np.abs(fft_src_np), np.angle(fft_src_np)
    amp_trg, pha_trg = np.abs(fft_trg_np), np.angle(fft_trg_np)

    amp_src_ = low_freq_mutate_np_gauss(amp_src, amp_trg, L=L, sigma_gaussian = sigma_gaussian )
    # amp_src_ = low_freq_mutate(amp_src, amp_trg, L=L)

    # mutated fft of source
    fft_src_ = amp_src_ * np.exp(1j * pha_src )

    # get the mutated image
    src_in_trg = np.fft.ifft2(fft_src_, axes=(-2, -1) )
    src_in_trg = np.real(src_in_trg)
    src_in_trg = src_in_trg * mask_src
    src_in_trg = np.clip(src_in_trg, 0, 255)
    
    kernel = multi_sine_mask(512, 512, num_scales=num_scales)
    # save_binary_kernel_as_image(kernel, f"kernel_binary_{num_scales}.png")
    # save_binary_kernel_as_image(1-kernel, "nokernel_binary.png")
 
    kernel = kernel[None, :, :]                # (1,H,W)
    src_in_trg = kernel * src_img + (1 - kernel) * src_in_trg
    
    return src_in_trg


