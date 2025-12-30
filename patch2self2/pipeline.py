import numpy as np
import time
import os
import sys
from dipy.io.image import save_nifti, load_nifti
from dipy.core.gradients import gradient_table

# Add the current directory to path to import patch2self2
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from models.patch2self2 import patch2self
except ImportError:
    print("Error: Could not import patch2self2 from models. Make sure you are in the root of the patch2self2 repo.")
    sys.exit(1)

def generate_dummy_data(shape=(20, 20, 20, 15)):
    """
    Generates dummy 4D DWI data and bvals for testing.
    """
    print(f"Generating dummy data with shape {shape}...")
    data = np.random.rand(*shape) * 100
    # Create dummy bvals: first 2 are b0 (0), rest are b1000
    bvals = np.zeros(shape[3])
    bvals[2:] = 1000
    
    affine = np.eye(4)
    return data, affine, bvals

def run_pipeline(input_file=None, bval_file=None, output_file="denoised_output.nii.gz"):
    """
    Runs the Patch2Self2 denoising pipeline.
    """
    if input_file and os.path.exists(input_file):
        print(f"Loading data from {input_file}...")
        data, affine = load_nifti(input_file)
        
        if bval_file and os.path.exists(bval_file):
            bvals = np.loadtxt(bval_file)
        else:
            print("Warning: No bval file provided or found. Assuming dummy bvals (not recommended for real data).")
            # Heuristic: assume first volume is b0 if not provided, but patch2self needs bvals
            # We'll create a dummy bvals array assuming all are DWI except first
            bvals = np.ones(data.shape[3]) * 1000
            bvals[0] = 0
    else:
        print("No input file provided. Using generated dummy data.")
        data, affine, bvals = generate_dummy_data()
        output_file = "dummy_denoised.nii.gz"

    print("Data shape:", data.shape)
    print("Bvals shape:", bvals.shape)

    # Run Patch2Self2
    print("Starting Patch2Self2 denoising...")
    start_time = time.time()
    
    # Parameters based on typical usage
    denoised_data = patch2self(
        data, 
        bvals, 
        patch_radius=[0, 0, 0], # 1x1x1 patch
        model='ridge', 
        verbose=True,
        sketching_method='leverage_scores',
        sketch_size=1000 # Reduced sketch size for faster dummy run
    )
    
    end_time = time.time()
    print(f"Denoising complete in {end_time - start_time:.2f} seconds.")

    # Save output
    print(f"Saving denoised data to {output_file}...")
    save_nifti(output_file, denoised_data, affine)
    print("Done.")

if __name__ == "__main__":
    # Example usage:
    # python pipeline.py [input_nifti] [bval_file]
    
    in_file = sys.argv[1] if len(sys.argv) > 1 else None
    b_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    run_pipeline(in_file, b_file)
