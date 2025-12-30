# Noise2Void (N2V) 二维荧光图像去噪项目

基于 CAREamics 库的 Noise2Void 算法实现，用于二维荧光图像的去噪处理。

## 项目结构

```
n2v_denoising/
├── data/              # 数据目录
├── models/            # 模型保存目录
├── results/           # 预测结果目录
├── scripts/           # 脚本目录
├── load_data.py       # 数据加载和预处理脚本
├── train.py           # 训练脚本
├── predict.py          # 预测脚本
├── download_example_data.py  # 下载示例数据脚本
├── example_usage.py   # 完整示例脚本
├── requirements.txt   # 依赖包列表
└── README.md         # 项目说明文档
```

## 安装依赖

```bash
cd /root/autodl-tmp/n2v_denoising
bash install.sh
```

或者手动安装：

```bash
pip install -r requirements.txt
```

## 使用方法

### 0. 下载示例数据（可选）

CAREamics 提供了示例数据集，可以用来测试算法：

```bash
# 下载 Mouse Nuclei 示例数据集（默认噪声水平 N20）
python download_example_data.py --dataset mouse_nuclei

# 下载不同噪声水平的数据
python download_example_data.py --dataset mouse_nuclei --noise_level N0   # 无噪声
python download_example_data.py --dataset mouse_nuclei --noise_level N10  # 中等噪声
python download_example_data.py --dataset mouse_nuclei --noise_level N20  # 高噪声

# 或下载 SEM 数据集
python download_example_data.py --dataset sem

# 或下载所有示例数据集
python download_example_data.py --dataset all
```

**注意**: 如果遇到网络超时，可以：
- 稍后重试
- 配置代理（如果可用）
- 使用您自己的数据

示例数据会下载到 `data/examples/` 目录。

### 1. 数据准备

将您的二维荧光图像数据（TIF 格式）放在 `data/` 目录下，或指定数据路径。

数据格式要求：
- 支持 2D 单张图像或 3D 图像序列（多帧）
- 推荐格式：TIF 文件或 NPZ 文件（CAREamics 示例数据格式）
- 数据会自动归一化到 [0, 1] 范围

### 2. 训练模型

基本训练命令：

```bash
python train.py \
    --data_path /path/to/your/data.tif \
    --patch_size 128 128 \
    --batch_size 16 \
    --num_epochs 50 \
    --learning_rate 0.0004 \
    --experiment_name my_n2v_model
```

参数说明：
- `--data_path`: 输入数据路径
- `--patch_size`: 补丁大小（高度 宽度），默认 128x128
- `--batch_size`: 批次大小，默认 16
- `--num_epochs`: 训练轮数，默认 50
- `--learning_rate`: 学习率，默认 0.0004
- `--val_ratio`: 验证集比例，默认 0.2
- `--output_dir`: 模型输出目录，默认 ./models
- `--experiment_name`: 实验名称

### 3. 使用训练好的模型进行预测

```bash
python predict.py \
    --model_path ./models/n2v_denoising_model \
    --input_path /path/to/your/noisy_images.tif \
    --output_path ./results/denoised_images.tif \
    --visualize
```

参数说明：
- `--model_path`: 训练好的模型路径
- `--input_path`: 待去噪的图像路径
- `--output_path`: 输出路径
- `--use_tiling`: 是否使用分块预测（大图像推荐）
- `--visualize`: 是否生成可视化对比图
- `--normalize`: 是否归一化输入数据

### 4. 使用示例数据运行完整示例

```bash
# 方式一：使用示例脚本（推荐）
python example_usage.py

# 方式二：手动运行
# 1. 下载示例数据
python download_example_data.py --dataset mouse_nuclei

# 2. 训练模型（使用示例数据）
python train.py \
    --data_path ./data/examples/MouseNuclei_n20_train.npz \
    --patch_size 128 128 \
    --batch_size 16 \
    --num_epochs 10 \
    --experiment_name example_n2v

# 3. 预测
python predict.py \
    --model_path ./models/example_n2v_model \
    --input_path ./data/examples/MouseNuclei_n20_train.npz \
    --output_path ./results/example_denoised.npy \
    --visualize
```

### 5. 使用自己的数据

```bash
# 1. 训练模型
python train.py \
    --data_path /root/autodl-tmp/DeepCAD/dataset/DataForPytorch/noisy_6000frames.tif \
    --patch_size 128 128 \
    --batch_size 16 \
    --num_epochs 50 \
    --experiment_name fluorescence_n2v

# 2. 预测
python predict.py \
    --model_path ./models/fluorescence_n2v_model \
    --input_path /path/to/test_images.tif \
    --output_path ./results/denoised_result.tif \
    --visualize
```

## 配置说明

训练配置基于 CAREamics 的 N2V 算法，主要参数：

- **算法**: Noise2Void (N2V)
- **架构**: UNet（深度 2，初始通道数 32）
- **数据增强**: 随机翻转、90度旋转
- **损失函数**: MSE (均方误差)
- **优化器**: Adam（学习率可调）

## 注意事项

1. **内存使用**: 如果数据很大，建议使用较小的 `patch_size` 和 `batch_size`
2. **训练时间**: 训练时间取决于数据大小、补丁大小和训练轮数
3. **GPU**: 如果有 GPU，训练会自动使用 GPU 加速
4. **数据格式**: 确保输入数据格式正确，脚本会自动处理维度
5. **网络问题**: 下载示例数据时如果遇到超时，可以稍后重试或使用代理

## 参考文档

- [CAREamics 官方文档](https://careamics.github.io/)
- [Noise2Void 论文](https://arxiv.org/abs/1811.10980)
- [Mouse Nuclei 示例](https://careamics.github.io/0.1/applications/Noise2Void/Mouse_Nuclei/)

## 许可证

本项目基于 CAREamics 库，遵循相应的开源许可证。
