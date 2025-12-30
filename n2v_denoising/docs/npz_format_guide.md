# .npz 格式说明

## 什么是 .npz 格式？

`.npz` 是 **NumPy 压缩数组格式**（NumPy Compressed Array Format），用于存储多个 NumPy 数组的压缩文件格式。

## 主要特点

1. **多数组存储**: 可以同时存储多个数组，每个数组都有一个键名（类似字典）
2. **压缩格式**: 使用 ZIP 压缩，节省存储空间
3. **高效读取**: 可以按需加载特定的数组，不需要加载整个文件
4. **跨平台**: 可以在不同操作系统和 Python 版本之间共享

## 基本用法

### 保存数据为 .npz 格式

```python
import numpy as np

# 创建一些数据
images = np.random.rand(100, 128, 128)  # 100 张 128x128 的图像
labels = np.array([0, 1, 0, 1, ...])    # 标签
metadata = {'description': '训练数据'}

# 保存为 .npz 格式
np.savez('data.npz', 
         images=images,      # 键名: images
         labels=labels,      # 键名: labels
         metadata=metadata)  # 键名: metadata
```

### 加载 .npz 文件

```python
import numpy as np

# 加载文件
data = np.load('data.npz')

# 查看文件中有哪些键
print("文件中的键:", list(data.keys()))
# 输出: ['images', 'labels', 'metadata']

# 访问特定的数组
images = data['images']
labels = data['labels']
metadata = data['metadata']

# 或者使用解包方式
images, labels = data['images'], data['labels']
```

### 使用 .npz 文件（在项目中）

```python
# 在 load_data.py 中的使用方式
data = np.load('train_data.npz')

# 常见的键名
# - X_train, X: 训练图像
# - y_train, y: 标签（如果有）
# - train: 训练数据
# - test: 测试数据

# 自动查找数据
for key in ['X_train', 'X', 'data', 'images', 'train']:
    if key in data:
        images = data[key]
        break
```

## CAREamics 示例数据格式

CAREamics 的示例数据集（如 Mouse Nuclei）通常使用 `.npz` 格式：

```
train_data.npz
├── X_train: 训练图像数组 (n_samples, height, width)
└── (可能还有其他键，如 y_train, metadata 等)
```

### 实际示例

```python
# 加载 Mouse Nuclei 数据集
data = np.load('train_data.npz')

# 查看结构
print("键:", list(data.keys()))
# 可能输出: ['X_train']

# 获取图像数据
X_train = data['X_train']
print(f"数据形状: {X_train.shape}")
# 输出: (908, 128, 128)  # 908 张 128x128 的图像

# 使用数据
for i in range(10):
    image = X_train[i]
    # 处理图像...
```

## 与其他格式的对比

| 格式 | 特点 | 适用场景 |
|------|------|----------|
| `.npy` | 单个数组，未压缩 | 单个数组存储 |
| `.npz` | 多个数组，压缩 | 多个相关数组（如数据+标签） |
| `.h5` / `.hdf5` | HDF5 格式，支持更多特性 | 大型数据集，需要分层结构 |
| `.tif` / `.tiff` | 图像格式 | 图像文件，兼容性好 |

## 在项目中的使用

### 1. 加载 .npz 数据

```python
# load_data.py 已经支持 .npz 格式
from load_data import load_tif_data

# 自动识别 .npz 格式
data = load_tif_data('train_data.npz')
```

### 2. 训练时使用

```bash
python train.py --data_path ./data/examples/train_data.npz
```

### 3. 转换其他格式为 .npz

```python
import numpy as np
import tifffile

# 从 TIF 转换为 .npz
tif_data = tifffile.imread('images.tif')
np.savez('images.npz', X_train=tif_data)
```

## 优势

1. **节省空间**: ZIP 压缩可以减少文件大小
2. **组织性好**: 多个相关数组可以放在一个文件中
3. **加载灵活**: 可以只加载需要的数组
4. **标准化**: NumPy 标准格式，兼容性好

## 注意事项

1. **键名**: 不同数据集可能使用不同的键名，需要检查
2. **内存**: 大文件加载时注意内存使用
3. **只读**: `.npz` 文件是只读的，修改需要重新保存

## 参考资料

- [NumPy 官方文档 - .npz 格式](https://numpy.org/doc/stable/reference/generated/numpy.savez.html)
- [NumPy 数据格式文档](https://numpy.org/doc/stable/reference/routines.io.html)

