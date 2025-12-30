import tifffile
import os
import numpy as np

input_path = '/root/autodl-tmp/n2v_denoising/data/train_data_stack1.tif'
output_dir = '/root/autodl-tmp/DeepCAD-RT/DeepCAD_RT_pytorch/datasets/train_50frames'
output_filename = 'train_data_stack1_50frames.tif'
output_path = os.path.join(output_dir, output_filename)

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print(f"Reading {input_path}...")
try:
    # Read the image
    img = tifffile.imread(input_path)
    print(f"Original shape: {img.shape}")

    # Extract first 50 frames
    # Assuming shape is (T, Y, X) or (T, C, Y, X) or similar where T is first
    if img.ndim >= 3:
        img_subset = img[:50]
    else:
        print("Image dimensions are less than 3, cannot slice frames in the expected way.")
        exit(1)

    print(f"New shape: {img_subset.shape}")

    # Save the subset
    print(f"Saving to {output_path}...")
    tifffile.imwrite(output_path, img_subset)
    print("Done.")

except Exception as e:
    print(f"An error occurred: {e}")
