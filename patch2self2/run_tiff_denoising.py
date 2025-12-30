import numpy as np
import sys
import os
import tifffile
import time

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.patch2self2 import patch2self

def main():
    input_path = '/root/autodl-tmp/n2v_denoising/data/training_data1s_con.tif'
    output_path = '/root/autodl-tmp/patch2self2/denoised_training_data1s_con.tif'
    
    print(f"Loading {input_path}...")
    data = tifffile.imread(input_path)
    print(f"Data shape: {data.shape}")
    
    # Data is (50, 3648, 5480) -> (T, H, W)
    # We need (H, W, Z, T) for patch2self
    # Let's transpose to (H, W, T) then expand dims
    
    # Transpose to (H, W, T)
    data_transposed = data.transpose(1, 2, 0)
    
    # Expand to (H, W, 1, T)
    data_4d = data_transposed[:, :, np.newaxis, :]
    print(f"Reshaped to 4D: {data_4d.shape}")
    
    # Create dummy bvals
    # All volumes are "DWI" (to be denoised)
    n_vols = data_4d.shape[3]
    bvals = np.ones(n_vols) * 1000
    
    print("Starting Patch2Self2 denoising...")
    start_time = time.time()
    
    # Using default parameters
    # patch_radius=[0, 0, 0] means 1x1x1 patches (pixel-wise in space)
    # This relies on temporal correlations across the 50 frames.
    
    denoised = patch2self(
        data_4d, 
        bvals, 
        patch_radius=[0, 0, 0], 
        model='ridge', 
        verbose=True,
        sketch_size=10000,
        sketching_method='uniform' # Use uniform for speed on large data
    )
    
    end_time = time.time()
    print(f"Denoising complete in {end_time - start_time:.2f} seconds.")
    
    # Reshape back to (T, H, W)
    # denoised is (H, W, 1, T)
    # squeeze(2) -> (H, W, T)
    # transpose(2, 0, 1) -> (T, H, W)
    denoised_out = denoised.squeeze(2).transpose(2, 0, 1)
    print(f"Output shape: {denoised_out.shape}")
    
    print(f"Saving to {output_path}...")
    tifffile.imwrite(output_path, denoised_out)
    print("Done.")

if __name__ == '__main__':
    main()
