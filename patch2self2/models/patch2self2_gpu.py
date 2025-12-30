import numpy as np
import torch
import time
from warnings import warn

def patch2self_gpu(data, bvals, patch_radius=[0, 0, 0], model='ridge',
                   b0_threshold=100, out_dtype=None, alpha=1.0,
                   verbose=False, batch_size=None):
    """
    GPU implementation of Patch2Self using PyTorch.
    Currently optimized for patch_radius=[0, 0, 0].
    """
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Cannot run Patch2Self on GPU.")
    
    device = torch.device("cuda")
    
    if np.any(np.asarray(patch_radius) > 0):
        # TODO: Implement 3D patch extraction on GPU if needed.
        # For now, we can support it by extracting patches on CPU and moving to GPU,
        # or implementing a custom kernel.
        # Given the user's use case is likely radius=0 for this data type (N2V style often uses 0 for temporal),
        # we will warn.
        warn("GPU implementation currently optimized for patch_radius=[0,0,0]. "
             "For larger radii, this might be memory intensive or require implementation of 3D unfolding.")
        # Fallback or error? Let's try to support it via simple shifting if radius is small?
        # No, let's stick to radius=0 for now as per user usage.
        raise NotImplementedError("patch_radius > 0 not yet supported in GPU version.")

    if out_dtype is None:
        out_dtype = data.dtype

    # Convert to float32 for GPU processing (float64 is slower and uses more memory)
    # Unless input is float64 and we really need precision.
    calc_dtype = torch.float32
    if data.dtype == np.float64:
        calc_dtype = torch.float64

    # Move data to GPU
    # Data shape: (X, Y, Z, T)
    # We want to treat (X, Y, Z) as samples and T as features/targets.
    
    if verbose:
        print("Moving data to GPU...")
    
    # Flatten spatial dimensions: (N, T)
    n_vols = data.shape[3]
    spatial_shape = data.shape[:3]
    n_pixels = np.prod(spatial_shape)
    
    # We can reshape directly.
    # Note: PyTorch doesn't support negative strides well, so we ensure contiguous.
    data_tensor = torch.from_numpy(data).to(device=device, dtype=calc_dtype)
    data_flat = data_tensor.reshape(-1, n_vols) # (N, T)
    
    denoised_flat = torch.zeros_like(data_flat)
    
    # Identify b0s and DWIs
    bvals = np.asarray(bvals)
    b0_idx = np.where(bvals <= b0_threshold)[0]
    dwi_idx = np.where(bvals > b0_threshold)[0]
    
    # We only denoise DWI volumes using other DWI volumes (usually).
    # But Patch2Self logic is: predict J from all others.
    # The original code separates b0 and dwi.
    # "Separate denoising for DWI volumes"
    # It trains on DWI and predicts DWI.
    # It seems it doesn't use b0s to predict DWIs in the original code snippet I read?
    # "train_dwi = _extract_3d_patches(data_dwi...)"
    # Yes, it only uses dwi_idx.
    
    # Extract DWI data
    if len(dwi_idx) == 0:
        warn("No DWI volumes found. Returning original data.")
        return data
        
    data_dwi = data_flat[:, dwi_idx] # (N, n_dwi)
    n_dwi = len(dwi_idx)
    
    if verbose:
        print(f"Denoising {n_dwi} volumes on GPU...")
        start_time = time.time()
    
    # Precompute X^T X for all data is not possible because X changes for each volume (it excludes the target).
    # However, X_{-i} is just X with column i removed.
    # We can compute G = X^T X (where X is all DWIs).
    # Then for each i, the Gram matrix for X_{-i} is G with row i and col i removed.
    # X_{-i}^T y is (X^T y) with element i removed? No.
    # y is X[:, i].
    # X_{-i}^T y is the correlation between all other cols and col i.
    # This is just the i-th column of G (excluding the diagonal element).
    
    # So:
    # 1. Compute G = D^T D where D is the (N, n_dwi) matrix.
    # 2. For each volume i:
    #    Target y = D[:, i]
    #    Features X_{-i} = D[:, \neq i]
    #    Weights w = (X_{-i}^T X_{-i} + alpha * I)^(-1) X_{-i}^T y
    #
    #    Notice: X_{-i}^T X_{-i} is just G with row i and col i removed.
    #    X_{-i}^T y is just G[i, :] with element i removed.
    #
    #    So we can solve the system without ever forming X_{-i} explicitly!
    #    We just need to invert a (n_dwi-1) x (n_dwi-1) matrix.
    #    n_dwi is small (50). Inversion is instant.
    
    # 1. Compute Gram matrix G
    # G: (n_dwi, n_dwi)
    G = torch.matmul(data_dwi.T, data_dwi)
    
    # 2. Iterate over volumes
    for i in range(n_dwi):
        # Indices of other volumes
        others = list(range(n_dwi))
        others.remove(i)
        
        # Construct linear system Aw = b
        # A = G[others, :][:, others] + alpha * I
        # b = G[i, others]
        
        A = G[others, :][:, others].clone()
        # Add regularization
        A.diagonal().add_(alpha)
        
        b = G[i, others]
        
        # Solve Aw = b
        # w: (n_dwi - 1, )
        try:
            w = torch.linalg.solve(A, b)
        except RuntimeError:
            # Fallback to lstsq if singular
            w = torch.linalg.lstsq(A, b).solution
            
        # Predict
        # pred = X_{-i} w
        #      = sum_{j \in others} D[:, j] * w[j]
        
        # We can do this via matrix mul
        # D[:, others] is (N, n_dwi-1)
        # w is (n_dwi-1)
        pred = torch.matmul(data_dwi[:, others], w)
        
        # Store prediction
        # We need to map back to the original full array
        # But here we are just filling a denoised_dwi array first
        # Actually we can write directly to a tensor
        # But wait, we need to put it back into the full (N, T) array at the correct indices.
        # Let's create a denoised_dwi tensor
        # Actually we can just overwrite or create a new list
        
        # We can't overwrite data_dwi because it's used for other predictions?
        # Patch2Self is self-supervised, usually we use the *noisy* data to predict.
        # Yes, "J-invariance". We use noisy X to predict noisy y.
        # So we don't update D.
        
        # We need a place to store results.
        # Let's store in a separate tensor.
        # But we want to return the full structure including b0s.
        
        # Let's write to denoised_flat at the correct column index.
        # The column index in data_flat is dwi_idx[i].
        denoised_flat[:, dwi_idx[i]] = pred
        
        if verbose:
            print(f"Denoised volume {i}/{n_dwi}")

    if verbose:
        torch.cuda.synchronize()
        end_time = time.time()
        print(f"Total GPU time: {end_time - start_time:.4f} seconds")
        
    # Handle b0s
    # Original code: "denoised_b0s = data_b0s" (or similar, usually b0s are not denoised or denoised separately)
    # In the original code:
    # "denoised_b0s = np.empty..."
    # "denoised_arr[:, :, :, b0_idx[0][0]] = denoised_b0s"
    # It seems b0s are left empty? Or maybe processed?
    # Looking at original code:
    # "denoised_b0s = np.empty..."
    # It never fills denoised_b0s!
    # Wait, let me check the original code again.
    # "denoised_b0s = np.empty((data_b0s.shape), dtype=calc_dtype)"
    # Then it loops over dwi_idx.
    # Then it assigns denoised_b0s to denoised_arr.
    # If it never fills denoised_b0s, they are random/empty?
    # Ah, usually b0s are just copied or denoised separately.
    # Given the user's data is 50 frames of "training_data", likely all are treated as DWI (signal).
    # The user's script sets bvals[0]=0 and others=1000.
    # So index 0 is b0.
    # If the original code doesn't denoise b0, then index 0 will be garbage.
    # I should probably copy the original b0s to the output.
    
    if len(b0_idx) > 0:
        denoised_flat[:, b0_idx] = data_flat[:, b0_idx]

    # Clip negative values
    denoised_flat.clamp_(min=0)
    
    # Reshape back
    denoised_data = denoised_flat.reshape(data.shape)
    
    # Move to CPU and numpy
    return denoised_data.cpu().numpy().astype(out_dtype)
