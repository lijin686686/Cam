# 灰度图转彩色图工具

将灰度图像转换为彩色图像的工具，支持多种伪彩色映射方案，特别适用于科学图像（如荧光图像）的可视化。

## 功能特点

- ✅ **多种颜色映射方案**：支持 17 种颜色映射，包括经典的 `jet`、现代的 `viridis`、以及专用的 `green_lut` 等
- ✅ **批量处理**：支持单张图像或多帧 TIF 序列的批量转换
- ✅ **灵活的输出格式**：支持 TIF、JPG、PNG 等多种输出格式
- ✅ **帧数控制**：可选择转换 TIF 文件的前 N 张图像
- ✅ **自动归一化**：自动将图像归一化到 [0, 1] 范围，确保最佳可视化效果
- ✅ **绿色荧光专用**：提供 `green_lut` 查找表，专门用于 GFP 等绿色荧光图像

## 安装要求

确保已安装以下依赖包：

```bash
pip install numpy>=1.21.0
pip install tifffile>=2021.0.0
pip install matplotlib>=3.5.0
pip install Pillow  # 可选，用于保存 JPG/PNG 格式
```

或者使用项目根目录的 `requirements.txt`：

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

```bash
# 使用默认的 jet 颜色映射
python grayscale_to_color.py --input data/image.tif --output results/colored.tif

# 使用短参数形式
python grayscale_to_color.py -i data/image.tif -o results/colored.png
```

### 选择颜色映射方案

```bash
# 使用 viridis 颜色映射（色盲友好）
python grayscale_to_color.py --input data/image.tif --output results/colored.png --colormap viridis

# 使用绿色查找表（适合 GFP 等绿色荧光图像）
python grayscale_to_color.py --input data/image.tif --output results/colored.tif --colormap green_lut

# 使用热图颜色映射
python grayscale_to_color.py --input data/image.tif --output results/colored.jpg --colormap hot
```

### 控制转换帧数

```bash
# 只转换前 10 张图像
python grayscale_to_color.py --input data/image.tif --output results/colored.tif --max-frames 10

# 使用短参数形式
python grayscale_to_color.py -i data/image.tif -o results/colored.tif -n 20
```

### 禁用归一化

```bash
# 不归一化图像（保持原始值范围）
python grayscale_to_color.py --input data/image.tif --output results/colored.tif --no-normalize
```

### 指定输出格式

```bash
# 明确指定输出格式为 PNG
python grayscale_to_color.py --input data/image.tif --output results/colored.png --format png

# 输出为 JPG 格式
python grayscale_to_color.py --input data/image.tif --output results/colored.jpg --format jpg
```

### 查看所有可用的颜色映射

```bash
python grayscale_to_color.py --list-colormaps
```

## 参数说明

| 参数 | 短参数 | 类型 | 必需 | 默认值 | 说明 |
|------|--------|------|------|--------|------|
| `--input` | `-i` | str | ✅ | - | 输入灰度图像路径（支持 TIF 格式） |
| `--output` | `-o` | str | ✅ | - | 输出彩色图像路径 |
| `--colormap` | `-c` | str | ❌ | `jet` | 颜色映射方案（见下方列表） |
| `--max-frames` | `-n` | int | ❌ | `None` | 最多转换的帧数（仅对多帧 TIF 有效） |
| `--format` | `-f` | str | ❌ | `auto` | 输出格式（`auto`, `tif`, `jpg`, `png`） |
| `--no-normalize` | - | flag | ❌ | `False` | 不归一化图像（保持原始值范围） |
| `--list-colormaps` | - | flag | ❌ | `False` | 列出所有可用的颜色映射方案 |

## 颜色映射方案

### 科学图像常用

- **`jet`** - 蓝-青-黄-红（经典，适合荧光图像）
- **`viridis`** - 紫-绿-黄（现代，色盲友好）
- **`turbo`** - 改进的 jet（色盲友好，推荐）
- **`green_lut`** - 绿色查找表（黑到绿，适合 GFP 等绿色荧光图像）

### 热图风格

- **`hot`** - 黑-红-黄-白（热图）
- **`inferno`** - 黑-红-黄（高对比度）
- **`plasma`** - 紫-粉-黄
- **`magma`** - 黑-紫-粉-白

### 其他风格

- **`coolwarm`** - 蓝-白-红（适合有正负值的图像）
- **`rainbow`** - 彩虹色
- **`spring`** - 品红-黄
- **`summer`** - 绿-黄
- **`autumn`** - 红-黄
- **`winter`** - 蓝-青
- **`bone`** - 黑-白（蓝调）
- **`copper`** - 黑-铜色
- **`gray`** - 灰度（用于测试）

## 使用示例

### 示例 1：转换单张荧光图像

```bash
# 使用默认的 jet 颜色映射
python grayscale_to_color.py \
    --input data/fluorescence_image.tif \
    --output results/colored_jet.tif

# 使用绿色查找表（适合 GFP 图像）
python grayscale_to_color.py \
    --input data/gfp_image.tif \
    --output results/colored_green.tif \
    --colormap green_lut
```

### 示例 2：批量转换多帧图像

```bash
# 转换所有帧
python grayscale_to_color.py \
    --input data/image_sequence.tif \
    --output results/colored_sequence.tif \
    --colormap viridis

# 只转换前 50 帧
python grayscale_to_color.py \
    --input data/image_sequence.tif \
    --output results/colored_sequence_50.tif \
    --colormap viridis \
    --max-frames 50
```

### 示例 3：生成不同格式的输出

```bash
# 保存为 PNG 格式（适合单张图像）
python grayscale_to_color.py \
    --input data/image.tif \
    --output results/colored.png \
    --format png \
    --colormap hot

# 保存为 JPG 格式
python grayscale_to_color.py \
    --input data/image.tif \
    --output results/colored.jpg \
    --format jpg \
    --colormap inferno
```

### 示例 4：组合使用多个参数

```bash
# 转换前 100 帧，使用 viridis 颜色映射，输出为 PNG
python grayscale_to_color.py \
    --input data/large_sequence.tif \
    --output results/colored_viridis.png \
    --colormap viridis \
    --max-frames 100 \
    --format png
```

## 输出说明

### 单张图像

- **TIF 格式**：保存为单张 RGB TIF 图像
- **JPG/PNG 格式**：保存为单张图像文件

### 多帧图像

- **TIF 格式**：保存为多帧 RGB TIF 文件
- **JPG/PNG 格式**：每帧保存为单独的文件，文件名格式为 `{output_name}_frame_{帧号}.{格式}`

例如，如果输出路径为 `results/colored.tif`，多帧图像会保存为：
- `results/colored_frame_0000.jpg`
- `results/colored_frame_0001.jpg`
- `results/colored_frame_0002.jpg`
- ...

## 注意事项

1. **输入格式**：目前主要支持 TIF 格式的输入图像
2. **内存使用**：处理大图像或多帧序列时，注意内存使用情况
3. **归一化**：默认会归一化图像到 [0, 1] 范围，这通常能提供最佳的可视化效果。如果不需要归一化，使用 `--no-normalize` 参数
4. **颜色映射选择**：
   - 对于绿色荧光图像（GFP），推荐使用 `green_lut`
   - 对于一般荧光图像，推荐使用 `jet` 或 `viridis`
   - 对于需要色盲友好的场景，推荐使用 `viridis` 或 `turbo`
5. **输出格式**：如果不指定格式，会根据输出文件扩展名自动检测

## 常见问题

### Q: 如何查看所有可用的颜色映射？

A: 运行以下命令：
```bash
python grayscale_to_color.py --list-colormaps
```

### Q: 如何只转换 TIF 文件的前几张图像？

A: 使用 `--max-frames` 参数：
```bash
python grayscale_to_color.py --input data/image.tif --output results/colored.tif --max-frames 10
```

### Q: 输出图像的颜色不对怎么办？

A: 尝试不同的颜色映射方案，或者检查输入图像是否需要归一化。对于绿色荧光图像，建议使用 `green_lut`。

### Q: 支持哪些输入格式？

A: 目前主要支持 TIF 格式，因为脚本使用了 `load_tif_data` 函数。如果需要支持其他格式，可以修改数据加载部分。

## 技术细节

- **颜色映射实现**：使用 matplotlib 的 colormap 和自定义的绿色查找表
- **图像处理**：基于 NumPy 数组操作，支持 2D、3D、4D 图像
- **多帧处理**：自动检测图像维度，支持批量处理
- **归一化方法**：Min-Max 归一化，将图像值映射到 [0, 1] 范围

## 许可证

本项目基于 CAREamics 库，遵循相应的开源许可证。

## 相关链接

- [CAREamics 官方文档](https://careamics.github.io/)
- [Matplotlib Colormap 参考](https://matplotlib.org/stable/tutorials/colors/colormaps.html)

