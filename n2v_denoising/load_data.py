"""
数据加载和预处理脚本
用于加载二维荧光图像数据并准备训练
"""
import numpy as np
import tifffile
from pathlib import Path
from typing import Tuple, Optional


def load_tif_data(file_path: str) -> np.ndarray:
    """
    加载 TIF 格式的图像数据或 NPZ 格式的数据
    
    Args:
        file_path: 文件路径（支持 .tif, .tiff, .npz）
        
    Returns:
        图像数据数组
    """
    file_path = Path(file_path)
    
    # 处理 NPZ 格式（CAREamics 示例数据格式）
    if file_path.suffix == '.npz':
        print(f"检测到 NPZ 格式文件")
        data_dict = np.load(file_path)
        print(f"文件中的键: {list(data_dict.keys())}")
        
        # 尝试常见的键名
        for key in ['X_train', 'X', 'data', 'images', 'train']:
            if key in data_dict:
                data = data_dict[key]
                print(f"使用键 '{key}'")
                break
        else:
            # 如果没有找到，使用第一个数组
            first_key = list(data_dict.keys())[0]
            data = data_dict[first_key]
            print(f"使用第一个键 '{first_key}'")
        
        print(f"原始数据形状: {data.shape}, 数据类型: {data.dtype}")
        print(f"数据范围: [{data.min()}, {data.max()}]")
        
        # 确保是 3D 格式 (n_samples, height, width)
        if len(data.shape) == 2:
            data = data[np.newaxis, ...]
        elif len(data.shape) == 4:
            # (n_samples, channels, height, width) -> (n_samples, height, width)
            if data.shape[1] == 1:
                data = data.squeeze(1)
            else:
                raise ValueError(f"不支持的多通道数据形状: {data.shape}")
        
        return data.astype(np.float32)
    
    # 处理 TIF 格式
    # 首先检查TIF文件有多少页
    with tifffile.TiffFile(str(file_path)) as tif:
        num_pages = len(tif.pages)
        print(f"TIF文件页数: {num_pages}")
    
    # 读取所有页
    data = tifffile.imread(str(file_path))
    print(f"原始数据形状: {data.shape}, 数据类型: {data.dtype}")
    print(f"数据范围: [{data.min()}, {data.max()}]")
    
    # 如果是 3D 数据，确保格式为 (frames, height, width)
    if len(data.shape) == 3:
        print(f"检测到 3D 数据，形状: {data.shape}")
        # 判断数据格式：
        # - (frames, height, width): 第一个维度通常较小，后两个维度相近且较大
        # - (height, width, frames): 前两个维度相近且较大，最后一个维度较小
        dim0, dim1, dim2 = data.shape
        
        # 如果最后一个维度明显小于前两个维度，且前两个维度相近，说明是 (height, width, frames)
        if dim2 < dim0 and dim2 < dim1 and abs(dim0 - dim1) < max(dim0, dim1) * 0.1:
            # 转置为 (frames, height, width)
            data = np.transpose(data, (2, 0, 1))
            print(f"检测到 (height, width, frames) 格式，转置后形状: {data.shape}")
        else:
            # 假设已经是 (frames, height, width) 格式，保持不变
            print(f"保持 (frames, height, width) 格式，形状: {data.shape}")
    elif len(data.shape) == 2:
        # 单张图像，添加维度
        data = data[np.newaxis, ...]
        print(f"单张图像，添加维度后形状: {data.shape}")
    
    print(f"最终加载的图像数量: {data.shape[0]}")
    
    return data.astype(np.float32)


def prepare_train_val_split(
    data: np.ndarray, 
    val_ratio: float = 0.2,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    准备训练集和验证集
    
    Args:
        data: 输入数据
        val_ratio: 验证集比例
        random_seed: 随机种子
        
    Returns:
        (训练集, 验证集)
    """
    np.random.seed(random_seed)
    n_samples = data.shape[0]
    indices = np.random.permutation(n_samples)
    
    n_val = int(n_samples * val_ratio)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    train_data = data[train_indices]
    val_data = data[val_indices]
    
    print(f"训练集大小: {train_data.shape}")
    print(f"验证集大小: {val_data.shape}")
    
    return train_data, val_data


def normalize_data(data: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    归一化数据
    
    Args:
        data: 输入数据
        method: 归一化方法 ('minmax' 或 'zscore')
        
    Returns:
        归一化后的数据
    """
    if method == 'minmax':
        data_min = data.min()
        data_max = data.max()
        if data_max > data_min:
            data = (data - data_min) / (data_max - data_min)
        print(f"Min-Max 归一化: [{data.min():.4f}, {data.max():.4f}]")
    elif method == 'zscore':
        mean = data.mean()
        std = data.std()
        if std > 0:
            data = (data - mean) / std
        print(f"Z-score 归一化: mean={data.mean():.4f}, std={data.std():.4f}")
    
    return data


if __name__ == "__main__":
    # 测试数据加载
    data_path = "/root/autodl-tmp/DeepCAD/dataset/DataForPytorch/noisy_6000frames.tif"
    
    if Path(data_path).exists():
        print("正在加载数据...")
        data = load_tif_data(data_path)
        
        # 归一化
        data = normalize_data(data, method='minmax')
        
        # 保存处理后的数据
        output_path = "/root/autodl-tmp/n2v_denoising/data/processed_data.npy"
        np.save(output_path, data)
        print(f"数据已保存到: {output_path}")
    else:
        print(f"数据文件不存在: {data_path}")

