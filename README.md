# Bio-Image Processing & Denoising Toolkit

本项目集合了多种先进的生物医学图像处理和去噪算法的实现与应用，主要包括 DeepCAD-RT、Noise2Void (N2V)、Patch2Self2 以及 Cellpose 相关的工作流。

## 📂 项目结构

本项目包含以下主要子项目：

### 1. [DeepCAD-RT](./DeepCAD-RT)
**DeepCAD-RT: Real-time denoising of fluorescence time-lapse imaging**
- **简介**: 基于深度自监督学习的荧光延时成像实时去噪方法。
- **用途**: 适用于钙成像等荧光显微镜数据的去噪。
- **环境配置**: 使用 `DeepCAD-RT/environment.yml`

### 2. [n2v_denoising](./n2v_denoising)
**Noise2Void (N2V) Denoising**
- **简介**: 基于 CAREamics 库的 Noise2Void 算法实现。
- **用途**: 二维荧光图像的自监督去噪，无需干净的 Ground Truth 图像。
- **文档**: 包含详细的[快速开始指南](./n2v_denoising/docs/QUICKSTART.md)和视频分帧工具说明。
- **环境配置**: 使用 `n2v_denoising/environment.yml`

### 3. [patch2self2](./patch2self2)
**Patch2Self2 (P2S2)**
- **简介**: CVPR 2024 提交代码，自监督去噪算法。
- **用途**: 包含矩阵草图（Matrix Sketching）模块和去噪模型，主要用于高维数据的去噪（如 dMRI）。
- **环境配置**: 使用 `patch2self2/environment.yml`

### 4. [cellpose_work](./cellpose_work)
**Cellpose Workflow**
- **简介**: 基于 Cellpose 的细胞分割工作流。
- **用途**: 图像中的细胞分割与分析。
- **环境配置**: 使用 `cellpose_work/environment.yml`

---

## 🛠️ 环境配置 (Installation)

为了方便复现，每个子项目都提供了独立的 Conda 环境配置文件 (`environment.yml`)。请根据您需要使用的工具，创建相应的虚拟环境。

### 前置要求
- 安装 [Anaconda](https://www.anaconda.com/) 或 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)。

### 创建环境

**1. DeepCAD-RT 环境:**
```bash
cd DeepCAD-RT
conda env create -f environment.yml
conda activate deepcadrt
```

**2. N2V Denoising 环境:**
```bash
cd n2v_denoising
conda env create -f environment.yml
conda activate n2v
```

**3. Patch2Self2 环境:**
```bash
cd patch2self2
conda env create -f environment.yml
conda activate patch2self
```

**4. Cellpose 环境:**
```bash
cd cellpose_work
conda env create -f environment.yml
conda activate cellpose
```

---

## 🚀 使用说明

每个子文件夹中均包含各自的 `README.md` 或文档说明，请进入相应目录查看详细的使用教程。

- **DeepCAD-RT**: 查看 [DeepCAD-RT/README.md](./DeepCAD-RT/README.md)
- **N2V**: 查看 [n2v_denoising/README.md](./n2v_denoising/README.md)
- **Patch2Self2**: 查看 [patch2self2/README.md](./patch2self2/README.md)

## ⚠️ 注意事项

- 本仓库已配置 `.gitignore`，排除了大型数据集、模型权重文件（.pth, .onnx）和视频文件。
- 如果需要运行示例，请确保按照各子项目的说明下载必要的数据或预训练模型。
