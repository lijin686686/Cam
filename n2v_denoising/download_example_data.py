"""
下载 CAREamics 示例数据集
用于测试和演示 Noise2Void 算法
"""
import os
from pathlib import Path


def download_mouse_nuclei_data(output_dir: str = "./data/examples", noise_level: str = "N20"):
    """
    下载 Mouse Nuclei 示例数据集
    
    Args:
        output_dir: 输出目录
        noise_level: 噪声水平，可选 'N0', 'N10', 'N20'，默认 'N20'
    """
    try:
        from careamics_portfolio import denoiseg_datasets
        
        print("=" * 60)
        print(f"下载 Mouse Nuclei 示例数据集 (噪声水平: {noise_level})")
        print("=" * 60)
        
        # 创建输出目录
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 选择噪声水平
        noise_level_map = {
            'N0': denoiseg_datasets.NoiseLevel.N0,
            'N10': denoiseg_datasets.NoiseLevel.N10,
            'N20': denoiseg_datasets.NoiseLevel.N20
        }
        
        if noise_level not in noise_level_map:
            print(f"警告: 无效的噪声水平 {noise_level}，使用默认值 N20")
            noise_level = 'N20'
        
        print(f"\n正在下载数据集 (噪声水平: {noise_level})...")
        
        # 创建数据集实例并下载
        dataset = denoiseg_datasets.MouseNuclei(noise_level_map[noise_level])
        print(f"数据集名称: {dataset.name}")
        print(f"数据集描述: {dataset.description[:100]}..." if dataset.description else "无描述")
        
        files = dataset.download()
        
        # download() 可能返回单个文件路径或文件列表
        if not isinstance(files, list):
            files = [files]
        
        print(f"\n下载完成！文件列表:")
        for i, file in enumerate(files):
            print(f"  {i+1}. {file}")
        
        # 复制文件到输出目录
        import shutil
        downloaded_files = []
        for file in files:
            file_path = Path(file)
            dest = output_path / file_path.name
            shutil.copy2(file, dest)
            downloaded_files.append(str(dest))
            print(f"已复制到: {dest}")
        
        print(f"\n数据集已保存到: {output_path}")
        print("\n数据集说明:")
        print(f"  - {dataset.name}: 带噪声的鼠核图像数据集")
        print(f"  - 噪声水平: {noise_level}")
        print("  - 可用于训练 Noise2Void 模型")
        print("  - 数据格式: numpy .npz 文件")
        
        return downloaded_files
        
    except ImportError:
        print("错误: 未安装 careamics-portfolio 包")
        print("请运行: pip install careamics-portfolio")
        return None
    except Exception as e:
        print(f"下载失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def download_sem_data(output_dir: str = "./data/examples"):
    """
    下载 SEM 示例数据集
    
    Args:
        output_dir: 输出目录
    """
    try:
        from careamics_portfolio import denoising_datasets
        
        print("=" * 60)
        print("下载 SEM 示例数据集")
        print("=" * 60)
        
        # 创建输出目录
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n正在下载数据集...")
        
        # 创建 SEM 数据集实例并下载
        dataset = denoising_datasets.N2V_SEM()
        print(f"数据集名称: {dataset.name}")
        print(f"数据集描述: {dataset.description[:100]}..." if dataset.description else "无描述")
        
        files = dataset.download()
        
        # download() 可能返回单个文件路径或文件列表
        if not isinstance(files, list):
            files = [files]
        
        print(f"\n下载完成！文件列表:")
        for i, file in enumerate(files):
            print(f"  {i+1}. {file}")
        
        # 复制文件到输出目录
        import shutil
        downloaded_files = []
        for file in files:
            file_path = Path(file)
            dest = output_path / file_path.name
            shutil.copy2(file, dest)
            downloaded_files.append(str(dest))
            print(f"已复制到: {dest}")
        
        print(f"\n数据集已保存到: {output_path}")
        
        return downloaded_files
        
    except ImportError:
        print("错误: 未安装 careamics-portfolio 包")
        print("请运行: pip install careamics-portfolio")
        return None
    except Exception as e:
        print(f"下载失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_example_data(data_path: str):
    """
    加载示例数据
    
    Args:
        data_path: 数据文件路径
        
    Returns:
        数据数组
    """
    import numpy as np
    
    print(f"正在加载数据: {data_path}")
    
    if data_path.endswith('.npz'):
        data = np.load(data_path)
        print(f"文件中的键: {list(data.keys())}")
        
        # 尝试常见的键名
        for key in ['X_train', 'X', 'data', 'images']:
            if key in data:
                images = data[key]
                print(f"使用键 '{key}', 形状: {images.shape}")
                return images
        
        # 如果没有找到，返回第一个数组
        first_key = list(data.keys())[0]
        images = data[first_key]
        print(f"使用第一个键 '{first_key}', 形状: {images.shape}")
        return images
    else:
        import tifffile
        return tifffile.imread(data_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="下载 CAREamics 示例数据集")
    parser.add_argument("--dataset", type=str, choices=['mouse_nuclei', 'sem', 'all'],
                       default='mouse_nuclei',
                       help="要下载的数据集")
    parser.add_argument("--output_dir", type=str, default="./data/examples",
                       help="输出目录")
    parser.add_argument("--noise_level", type=str, choices=['N0', 'N10', 'N20'],
                       default='N20',
                       help="Mouse Nuclei 数据集的噪声水平（仅对 mouse_nuclei 有效）")
    
    args = parser.parse_args()
    
    if args.dataset == 'mouse_nuclei' or args.dataset == 'all':
        print("\n" + "="*60)
        download_mouse_nuclei_data(args.output_dir, noise_level=args.noise_level)
    
    if args.dataset == 'sem' or args.dataset == 'all':
        print("\n" + "="*60)
        download_sem_data(args.output_dir)
    
    print("\n" + "="*60)
    print("下载完成！")
    print("="*60)
    print("\n使用示例:")
    print("1. 加载数据:")
    print("   python -c \"from download_example_data import load_example_data; import numpy as np; data = load_example_data('./data/examples/xxx.npz'); print(f'数据形状: {data.shape}')\"")
    print("\n2. 训练模型:")
    print("   python train.py --data_path ./data/examples/xxx.npz --experiment_name example_n2v")

