"""
使用 Noise2Void (N2V) 训练去噪模型
基于 CAREamics 库
"""
import numpy as np
from pathlib import Path
from careamics import CAREamist
from careamics.config import Configuration
from careamics.config.configuration_factories import create_n2v_configuration
import json

# 优化 Tensor Cores 性能（适用于 RTX 4090 等支持 Tensor Cores 的 GPU）
try:
    import torch
    # 设置矩阵乘法精度以利用 Tensor Cores，提升性能
    # 'medium' 平衡精度和性能，'high' 更偏向性能但精度略低
    torch.set_float32_matmul_precision('medium')
    print("已启用 Tensor Cores 优化（medium 精度模式）")
except ImportError:
    pass  # 如果没有安装 PyTorch，跳过
except Exception as e:
    print(f"设置 Tensor Cores 优化时出错: {e}")


def create_n2v_config(
    data_shape: tuple,
    patch_size: tuple = (128, 128),
    num_epochs: int = 50,
    batch_size: int = 16,
    learning_rate: float = 0.0004,
    experiment_name: str = "n2v_denoising"
):
    """
    创建 N2V 训练配置
    
    Args:
        data_shape: 数据形状 (n_samples, height, width) 或 (n_samples, channels, height, width)
        patch_size: 补丁大小 (height, width)
        num_epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        experiment_name: 实验名称
        
    Returns:
        Configuration 对象
    """
    # 确定数据维度
    if len(data_shape) == 3:
        # (n_samples, height, width)
        n_samples, height, width = data_shape
        n_channels = 1
        axes = 'SYX'
    elif len(data_shape) == 4:
        # (n_samples, channels, height, width)
        n_samples, n_channels, height, width = data_shape
        axes = 'SCYX'
    else:
        raise ValueError(f"不支持的数据形状: {data_shape}")
    
    # 创建数据增强列表
    from careamics.config.transformations import XYFlipModel, XYRandomRotate90Model
    augmentations = [
        XYFlipModel(flip_x=True, flip_y=True, p=0.5),
        XYRandomRotate90Model(p=0.5)
    ]
    
    # 使用配置工厂创建配置
    config = create_n2v_configuration(
        experiment_name=experiment_name,
        data_type='array',  # 使用数组数据
        axes=axes,
        patch_size=list(patch_size),
        batch_size=batch_size,
        num_epochs=num_epochs,
        augmentations=augmentations,
        independent_channels=(n_channels == 1),
        n_channels=n_channels if n_channels > 1 else None,
        optimizer='Adam',
        optimizer_params={'lr': learning_rate},
        train_dataloader_params={
            'num_workers': 8,  # 增加 worker 数量以提升数据加载性能
            'pin_memory': True,
            'shuffle': True
        },
        val_dataloader_params={
            'num_workers': 8,  # 增加 worker 数量以提升数据加载性能
            'pin_memory': True
        },
        checkpoint_params={
            'monitor': 'val_loss',
            'mode': 'min',
            'save_top_k': 3,
            'save_last': True,
            'save_weights_only': False,
        }
    )
    
    return config


def train_n2v(
    train_data: np.ndarray,
    val_data: np.ndarray,
    config,
    output_dir: str = "./models"
):
    """
    训练 N2V 模型
    
    Args:
        train_data: 训练数据
        val_data: 验证数据
        config: 配置对象（Configuration）或配置字典
        output_dir: 模型输出目录
    """
    print("=" * 60)
    print("开始训练 Noise2Void 模型")
    print("=" * 60)
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 如果传入的是字典，尝试转换为配置对象
    if isinstance(config, dict):
        print("警告: 传入的是字典，建议直接使用配置工厂创建配置对象")
        try:
            config_obj = Configuration.model_validate(config)
        except Exception:
            raise ValueError("无法从字典创建配置，请使用 create_n2v_config 函数创建配置对象")
    else:
        config_obj = config
    
    # 创建 CAREamist
    print("\n创建 CAREamist 实例...")
    careamist = CAREamist(source=config_obj)
    
    # 开始训练
    print("\n开始训练...")
    print(f"训练数据形状: {train_data.shape}")
    print(f"验证数据形状: {val_data.shape}")
    
    careamist.train(
        train_source=train_data,
        val_source=val_data
    )
    
    # 模型检查点已自动保存到 checkpoints/ 目录
    # CAREamist 使用 PyTorch Lightning，会自动保存检查点
    experiment_name = config_obj.experiment_name if hasattr(config_obj, 'experiment_name') else 'n2v_model'
    
    # 检查检查点文件
    checkpoints_dir = Path(careamist.work_dir) / "checkpoints"
    if checkpoints_dir.exists():
        checkpoint_files = list(checkpoints_dir.glob(f"{experiment_name}*.ckpt"))
        if checkpoint_files:
            print(f"\n模型检查点已保存:")
            for ckpt in checkpoint_files:
                print(f"  - {ckpt}")
        else:
            # 查找最新的检查点
            all_checkpoints = list(checkpoints_dir.glob("*.ckpt"))
            if all_checkpoints:
                latest = max(all_checkpoints, key=lambda p: p.stat().st_mtime)
                print(f"\n最新检查点: {latest}")
    else:
        print(f"\n检查点目录: {checkpoints_dir}")
    
    print(f"\n工作目录: {careamist.work_dir}")
    print("注意: 模型检查点已自动保存，可以使用检查点文件加载模型")
    
    # 获取训练损失
    try:
        loss_dict = careamist.get_losses()
        print("\n训练完成！")
        if loss_dict:
            print("损失信息:")
            for key, value in loss_dict.items():
                if isinstance(value, list) and len(value) > 0:
                    print(f"  {key}: {len(value)} 个值")
    except Exception as e:
        print(f"获取损失信息时出错: {e}")
    
    return careamist


if __name__ == "__main__":
    import argparse
    from load_data import load_tif_data, prepare_train_val_split, normalize_data
    
    parser = argparse.ArgumentParser(description="训练 N2V 去噪模型")
    parser.add_argument("--data_path", type=str, 
                       default="/root/autodl-tmp/DeepCAD/dataset/DataForPytorch/noisy_6000frames.tif",
                       help="输入数据路径")
    parser.add_argument("--patch_size", type=int, nargs=2, default=[128, 128],
                       help="补丁大小 (height width)")
    parser.add_argument("--batch_size", type=int, default=16,
                       help="批次大小")
    parser.add_argument("--num_epochs", type=int, default=50,
                       help="训练轮数")
    parser.add_argument("--learning_rate", type=float, default=0.0004,
                       help="学习率")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                       help="验证集比例")
    parser.add_argument("--output_dir", type=str, default="./models",
                       help="模型输出目录")
    parser.add_argument("--experiment_name", type=str, default="n2v_denoising",
                       help="实验名称")
    
    args = parser.parse_args()
    
    # 加载数据
    print("正在加载数据...")
    data = load_tif_data(args.data_path)
    
    # 归一化
    print("\n正在归一化数据...")
    data = normalize_data(data, method='minmax')
    
    # 分割训练集和验证集
    print("\n正在分割数据集...")
    train_data, val_data = prepare_train_val_split(data, val_ratio=args.val_ratio)
    
    # 创建配置
    print("\n正在创建配置...")
    config = create_n2v_config(
        data_shape=train_data.shape,
        patch_size=tuple(args.patch_size),
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        experiment_name=args.experiment_name
    )
    
    # 保存配置
    config_path = Path(args.output_dir) / f"{args.experiment_name}_config.json"
    # 将配置对象转换为字典保存
    if hasattr(config, 'model_dump'):
        config_dict = config.model_dump()
    elif hasattr(config, 'dict'):
        config_dict = config.dict()
    else:
        config_dict = {'experiment_name': args.experiment_name}
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    print(f"配置已保存到: {config_path}")
    
    # 训练模型
    careamist = train_n2v(
        train_data=train_data,
        val_data=val_data,
        config=config,
        output_dir=args.output_dir
    )
    
    print("\n训练完成！")

