# Patch2Self2 Pipeline Usage

This directory contains a standalone implementation of the Patch2Self2 denoising pipeline.

## Files

- `pipeline.py`: A script to run the denoising pipeline on NIfTI data.
- `models/patch2self2.py`: The core model code (from the repository).

## Usage

### Prerequisites

You need to have `numpy`, `dipy`, and `scikit-learn` installed.

```bash
pip install numpy dipy scikit-learn
```

### Running the Pipeline

You can run the pipeline with your own data:

```bash
python pipeline.py path/to/data.nii.gz path/to/data.bval
```

If no arguments are provided, the script will generate dummy data and run a test:

```bash
python pipeline.py
```

### Output

The script will save the denoised data to `denoised_output.nii.gz` (or `dummy_denoised.nii.gz` for dummy data).
