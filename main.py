# USE argparse to take input image path, output image path, and grayscale method (simple or weighted)
# USE PIL to open and save images
# USE numpy to convert image to array and perform grayscale conversion

# ----------------------------------------------------------------------
# DO NOT USE OPENCV or ANY OTHER IMAGE PROCESSING LIBRARY
# AND NO NEED OF OPTIMIZATION, WE WILL DO THAT LATER
# ----------------------------------------------------------------------

# main.py
import os
from PIL import Image
import numpy as np
from iptool import (
    to_grayscale_simple, to_grayscale_weighted, gaussian_blur,
    sobel_edge, binary_from_pivot
)

# === USER INPUT ===
pivot_value = float(input("Enter pivot value for binary conversion (0 - 1): ").strip())
if not (0 <= pivot_value <= 1):
    raise ValueError("Pivot value must be between 0 and 1.")

INPUT_DIR = "data"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

images = ["image00.png", "image01.png"]

def replace_color(img_np, lower_bound, upper_bound, new_color):
    """Replace pixels in a given color range with a new color."""
    mask = np.all((img_np >= lower_bound) & (img_np <= upper_bound), axis=-1)
    result = img_np.copy()
    result[mask] = new_color
    return result


for name in images:
    image_name = name[:-4]  # "image00", "image01"
    in_path = os.path.join(INPUT_DIR, name)
    out_dir = os.path.join(OUTPUT_DIR, image_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f" Processing {name} ...")

    img = Image.open(in_path).convert("RGB")
    img_np = np.array(img, dtype=np.uint8)

    # === Common outputs ===
    Image.fromarray(to_grayscale_simple(img_np)).save(f"{out_dir}/gray_simple.png")
    Image.fromarray(to_grayscale_weighted(img_np)).save(f"{out_dir}/gray_weighted.png")
    Image.fromarray(gaussian_blur(img_np, size=11, sigma=3.0)).save(f"{out_dir}/blur.png")
    Image.fromarray(sobel_edge(img_np)).save(f"{out_dir}/edges.png")

    #  Binary using user pivot
    Image.fromarray(binary_from_pivot(img_np, pivot=pivot_value)).save(f"{out_dir}/binary.png")

    # === Color replacement logic ===
    if name == "image00.png":
        # Replace green → red
        lower = np.array([30, 80, 30], dtype=np.uint8)
        upper = np.array([150, 255, 150], dtype=np.uint8)
        replaced = replace_color(img_np, lower, upper, [255, 0, 0])
    elif name == "image01.png":
        # Replace yellow → red
        lower = np.array([180, 180, 0], dtype=np.uint8)
        upper = np.array([255, 255, 120], dtype=np.uint8)
        replaced = replace_color(img_np, lower, upper, [255, 0, 0])
    else:
        replaced = img_np  # fallback

    Image.fromarray(replaced).save(f"{out_dir}/color_detect.png")

print(" All processing complete! Check 'outputs/' for individual folders.")
