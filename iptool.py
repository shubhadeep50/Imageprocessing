# iptool.py
from PIL import Image
import numpy as np

# ========== Basic Conversions ==========

def to_grayscale_simple(image_np):
    """Convert image to simple grayscale using mean of channels."""
    return np.mean(image_np, axis=2).astype(np.uint8)

def to_grayscale_weighted(image_np, weights=(0.299, 0.587, 0.114)):
    """Weighted grayscale conversion."""
    w = np.array(weights).reshape(1, 1, 3)
    gray = np.sum(image_np * w, axis=2)
    return np.clip(gray, 0, 255).astype(np.uint8)

# ========== Gaussian Blur (Enhanced) ==========

def gaussian_kernel_1d(size=9, sigma=2.0):
    """Generate 1D Gaussian kernel with normalization."""
    ax = np.linspace(-(size // 2), size // 2, size)
    kernel = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return kernel / np.sum(kernel)

def convolve_1d_along_axis(arr, kernel, axis):
    """Apply 1D convolution along given axis."""
    k = kernel.size
    pad = k // 2
    out = np.zeros_like(arr, dtype=np.float32)
    if arr.ndim == 2:
        if axis == 1:
            for i in range(arr.shape[0]):
                out[i, :] = np.convolve(np.pad(arr[i, :], pad, mode='edge'), kernel, mode='valid')
        else:
            for j in range(arr.shape[1]):
                out[:, j] = np.convolve(np.pad(arr[:, j], pad, mode='edge'), kernel, mode='valid')
    else:
        for c in range(arr.shape[2]):
            if axis == 1:
                for i in range(arr.shape[0]):
                    out[i, :, c] = np.convolve(np.pad(arr[i, :, c], pad, mode='edge'), kernel, mode='valid')
            else:
                for j in range(arr.shape[1]):
                    out[:, j, c] = np.convolve(np.pad(arr[:, j, c], pad, mode='edge'), kernel, mode='valid')
    return out

def gaussian_blur(image_np, size=9, sigma=2.0):
    """Enhanced Gaussian blur (separable convolution)."""
    k = gaussian_kernel_1d(size, sigma)
    temp = convolve_1d_along_axis(image_np, k, axis=1)
    blurred = convolve_1d_along_axis(temp, k, axis=0)
    return np.clip(blurred, 0, 255).astype(np.uint8)

# ========== Sobel Edge Detection ==========

def sobel_edge(image_np):
    gray = to_grayscale_weighted(image_np).astype(np.float32)
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float32)
    pad = 1
    padded = np.pad(gray, pad, mode='edge')
    gx, gy = np.zeros_like(gray), np.zeros_like(gray)
    for i in range(gray.shape[0]):
        for j in range(gray.shape[1]):
            region = padded[i:i+3, j:j+3]
            gx[i, j] = np.sum(region * kx)
            gy[i, j] = np.sum(region * ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    if np.max(mag) > 0:
        mag = (mag / np.max(mag)) * 255.0
    return np.clip(mag, 0, 255).astype(np.uint8)

# ========== Binary Threshold ==========

def binary_from_pivot(image_np, pivot=0.5):
    gray = to_grayscale_weighted(image_np)
    thresh = int(255 * pivot)
    out = (gray > thresh).astype(np.uint8) * 255
    return out

# ========== Color Detection ==========

def color_detection_highlight(image_np, targets, highlight=(255, 0, 0)):
    out = image_np.copy()
    for t in targets:
        t = np.array(t, dtype=np.uint8).reshape(1, 1, 3)
        mask = np.all(image_np == t, axis=2)
        out[mask] = np.array(highlight, dtype=np.uint8)
    return out
