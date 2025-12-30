# 快速开始指南

## 1. 安装依赖

```bash
cd /root/autodl-tmp/n2v_denoising
bash install.sh
```

或者手动安装：

```bash
pip install -r requirements.txt
```

## 2. 下载示例数据（推荐用于测试）

CAREamics 提供了示例数据集，可以用来快速测试：

```bash
# 下载 Mouse Nuclei 示例数据集
python download_example_data.py --dataset mouse_nuclei

# 或下载所有示例数据集
python download_example_data.py --dataset all
```

示例数据会下载到 `data/examples/` 目录。

## 3. 准备数据

### 方式一：使用示例数据（推荐新手）

示例数据已自动下载，可以直接使用。

### 方式二：使用自己的数据

将您的二维荧光图像数据（TIF 格式）准备好。支持以下格式：
- 单张 2D 图像
- 多帧 3D 图像序列（frames, height, width）
- NPZ 格式（CAREamics 示例数据格式）

## 4. 训练模型

### 方式一：使用默认参数快速训练

```bash
python train.py \
    --data_path /root/autodl-tmp/DeepCAD/dataset/DataForPytorch/noisy_6000frames.tif \
    --experiment_name my_n2v_model
```

### 方式二：自定义参数训练

```bash
python train.py \
    --data_path /path/to/your/data.tif \
    --patch_size 128 128 \
    --batch_size 16 \
    --num_epochs 50 \
    --learning_rate 0.0004 \
    --val_ratio 0.2 \
    --output_dir ./models \
    --experiment_name fluorescence_n2v
```

### 方式三：使用一键运行脚本

```bash
bash run_example.sh
```

## 5. 使用模型进行预测

训练完成后，使用训练好的模型进行预测：

```bash
python predict.py \
    --model_path ./models/my_n2v_model \
    --input_path /path/to/your/noisy_images.tif \
    --output_path ./results/denoised_result.tif \
    --visualize \
    --normalize
```

## 6. 快速运行完整示例

使用示例数据一键运行：

```bash
python example_usage.py
```

这会自动：
1. 下载示例数据（如果还没有）
2. 加载和预处理数据
3. 训练模型
4. 进行预测
5. 生成可视化结果

## 7. 参数说明

### 训练参数

- `--data_path`: 输入数据路径（必需）
- `--patch_size`: 补丁大小，格式为 "height width"，默认 128 128
- `--batch_size`: 批次大小，默认 16（根据 GPU 内存调整）
- `--num_epochs`: 训练轮数，默认 50（可根据需要调整）
- `--learning_rate`: 学习率，默认 0.0004
- `--val_ratio`: 验证集比例，默认 0.2（20%）
- `--output_dir`: 模型保存目录，默认 ./models
- `--experiment_name`: 实验名称，默认 n2v_denoising

### 预测参数

- `--model_path`: 训练好的模型路径（必需）
- `--input_path`: 待去噪的图像路径（必需）
- `--output_path`: 输出路径（可选，默认不保存）
- `--use_tiling`: 使用分块预测（大图像推荐）
- `--visualize`: 生成可视化对比图
- `--normalize`: 归一化输入数据

## 8. 常见问题

### Q: 内存不足怎么办？
A: 减小 `batch_size` 和 `patch_size`，例如：
```bash
python train.py --batch_size 8 --patch_size 64 64
```

### Q: 训练很慢怎么办？
A: 
1. 确保使用 GPU（如果有）
2. 减小 `num_epochs` 先测试
3. 减小数据量或使用数据采样

### Q: 如何查看训练进度？
A: 训练过程中会显示损失信息，训练完成后可以使用 `careamist.get_losses()` 查看详细损失曲线。

### Q: 预测结果在哪里？
A: 预测结果保存在 `--output_path` 指定的路径，如果使用 `--visualize`，还会生成对比图。

## 9. 示例工作流

### 使用示例数据

```bash
# 1. 安装依赖
cd /root/autodl-tmp/n2v_denoising
bash install.sh

# 2. 下载示例数据
python download_example_data.py --dataset mouse_nuclei

# 3. 运行完整示例
python example_usage.py
```

### 使用自己的数据

```bash
# 1. 安装依赖
cd /root/autodl-tmp/n2v_denoising
bash install.sh

# 2. 训练模型（使用您的数据）
python train.py \
    --data_path /path/to/your/noisy_data.tif \
    --patch_size 128 128 \
    --batch_size 16 \
    --num_epochs 50 \
    --experiment_name my_fluorescence_n2v

# 3. 预测（使用训练好的模型）
python predict.py \
    --model_path ./models/my_fluorescence_n2v_model \
    --input_path /path/to/test_images.tif \
    --output_path ./results/denoised.tif \
    --visualize
```

## 10. 下一步

- 调整超参数以获得更好的去噪效果
- 尝试不同的补丁大小和批次大小
- 增加训练轮数以提升模型性能
- 查看 README.md 了解更多详细信息

