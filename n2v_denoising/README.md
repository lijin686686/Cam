# Noise2Void (N2V) 二维荧光图像去噪项目

基于 CAREamics 库的 Noise2Void 算法实现，用于二维荧光图像的去噪处理。

## 📚 文档导航

所有详细文档已整理到 `docs/` 文件夹中，请根据需要查阅：

- **[快速开始指南](./docs/QUICKSTART.md)** - 快速上手，5分钟开始使用
- **[视频分帧工具](./docs/视频分帧工具.md)** - 从视频中提取帧用于训练
- **[灰度转彩色工具](./docs/GRAYSCALE_TO_COLOR_README.md)** - 将灰度图像转换为彩色可视化
- **[NPZ格式说明](./docs/npz_format_guide.md)** - NPZ数据格式详细说明
- **[完整文档](./docs/README.md)** - 项目完整使用文档

## 🚀 快速开始

### 1. 安装依赖

```bash
cd /root/autodl-tmp/n2v_denoising
bash install.sh
```

或者手动安装：

```bash
pip install -r requirements.txt
```

### 2. 准备数据

#### 方式一：从视频提取帧（推荐）

```bash
python extract_frames_from_video.py \
    --video_path /path/to/your/video.wmv \
    --output_path ./data/training_data.tif \
    --num_frames 100
```

详细说明请查看：[视频分帧工具文档](./docs/视频分帧工具.md)

#### 方式二：使用已有TIF数据

将您的二维荧光图像数据（TIF格式）放在 `data/` 目录下。

#### 方式三：下载示例数据

```bash
python download_example_data.py --dataset mouse_nuclei
```

### 3. 训练模型

```bash
python train.py \
    --data_path ./data/training_data.tif \
    --patch_size 128 128 \
    --batch_size 16 \
    --num_epochs 50 \
    --experiment_name my_n2v_model
```

### 4. 使用模型预测

```bash
python predict.py \
    --model_path ./models/my_n2v_model \
    --input_path /path/to/noisy_images.tif \
    --output_path ./results/denoised_images.tif \
    --visualize
```

## 📁 项目结构

```
n2v_denoising/
├── docs/                    # 📚 文档目录
│   ├── README.md           # 完整使用文档
│   ├── QUICKSTART.md       # 快速开始指南
│   ├── 视频分帧工具.md      # 视频分帧工具说明
│   ├── GRAYSCALE_TO_COLOR_README.md  # 灰度转彩色工具
│   └── npz_format_guide.md # NPZ格式说明
├── data/                    # 数据目录
├── models/                  # 模型保存目录
├── results/                 # 预测结果目录
├── scripts/                 # 脚本目录
├── extract_frames_from_video.py  # 视频分帧工具
├── grayscale_to_color.py   # 灰度转彩色工具
├── load_data.py            # 数据加载脚本
├── train.py                # 训练脚本
├── predict.py              # 预测脚本
├── download_example_data.py # 下载示例数据
├── example_usage.py        # 完整示例脚本
├── requirements.txt        # 依赖包列表
└── README.md               # 本文件（项目入口）
```

## 🛠️ 主要工具

### 1. 视频分帧工具

从视频文件中均匀提取帧，用于训练数据准备。

```bash
python extract_frames_from_video.py --help
```

📖 [详细文档](./docs/视频分帧工具.md)

### 2. 灰度转彩色工具

将灰度图像转换为彩色图像，用于可视化。

```bash
python grayscale_to_color.py --help
```

📖 [详细文档](./docs/GRAYSCALE_TO_COLOR_README.md)

### 3. 训练工具

训练N2V去噪模型。

```bash
python train.py --help
```

📖 [详细文档](./docs/README.md#2-训练模型)

### 4. 预测工具

使用训练好的模型进行去噪预测。

```bash
python predict.py --help
```

📖 [详细文档](./docs/README.md#3-使用训练好的模型进行预测)

## 📖 完整工作流示例

### 从视频到去噪结果

```bash
# 1. 从视频提取训练帧
python extract_frames_from_video.py \
    --video_path /path/to/video.wmv \
    --output_path ./data/training_data.tif \
    --num_frames 100

# 2. 训练模型
python train.py \
    --data_path ./data/training_data.tif \
    --experiment_name my_model

# 3. 使用模型预测
python predict.py \
    --model_path ./models/my_model \
    --input_path ./data/test_data.tif \
    --output_path ./results/denoised.tif \
    --visualize

# 4. 将结果转换为彩色可视化（可选）
python grayscale_to_color.py \
    --input ./results/denoised.tif \
    --output ./results/denoised_colored.tif \
    --colormap viridis
```

## ⚙️ 配置说明

训练配置基于 CAREamics 的 N2V 算法：

- **算法**: Noise2Void (N2V)
- **架构**: UNet（深度 2，初始通道数 32）
- **数据增强**: 随机翻转、90度旋转
- **损失函数**: MSE (均方误差)
- **优化器**: Adam（学习率可调）

## 📝 注意事项

1. **内存使用**: 如果数据很大，建议使用较小的 `patch_size` 和 `batch_size`
2. **训练时间**: 训练时间取决于数据大小、补丁大小和训练轮数
3. **GPU**: 如果有 GPU，训练会自动使用 GPU 加速
4. **数据格式**: 确保输入数据格式正确，脚本会自动处理维度
5. **网络问题**: 下载示例数据时如果遇到超时，可以稍后重试或使用代理

## 🔗 参考文档

- [CAREamics 官方文档](https://careamics.github.io/)
- [Noise2Void 论文](https://arxiv.org/abs/1811.10980)
- [Mouse Nuclei 示例](https://careamics.github.io/0.1/applications/Noise2Void/Mouse_Nuclei/)

## 📄 许可证

本项目基于 CAREamics 库，遵循相应的开源许可证。

## 💡 获取帮助

- 查看 [快速开始指南](./docs/QUICKSTART.md) 了解基本用法
- 查看 [完整文档](./docs/README.md) 了解详细参数和配置
- 查看各工具的专门文档了解特定功能

---

**提示**: 所有详细文档都在 `docs/` 文件夹中，建议先阅读 [快速开始指南](./docs/QUICKSTART.md) 开始使用。
