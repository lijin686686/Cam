"""
使用训练好的 N2V 模型进行预测
"""
import numpy as np
import tifffile
from pathlib import Path
from careamics import CAREamist
import argparse
from load_data import load_tif_data, normalize_data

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


def predict_with_n2v(
    model_path: str,
    input_data: np.ndarray,
    output_path: str = None,
    use_tiling: bool = True
) -> np.ndarray:
    """
    使用 N2V 模型进行预测
    
    Args:
        model_path: 模型路径
        input_data: 输入数据
        output_path: 输出路径（可选）
        use_tiling: 是否使用分块预测（适用于大图像）
        
    Returns:
        预测结果
    """
    print("=" * 60)
    print("开始预测")
    print("=" * 60)
    
    print(f"输入数据形状: {input_data.shape}")
    
    # 加载模型
    print(f"\n正在加载模型: {model_path}")
    careamist = CAREamist(source=model_path)
    
    # 进行预测
    print("\n正在进行预测...")
    n_samples = input_data.shape[0]
    
    # 如果有多张图像，逐帧预测并拼接结果
    if n_samples > 1:
        print(f"检测到 {n_samples} 张图像，将逐帧预测...")
        predictions = []
        
        for i in range(n_samples):
            print(f"  正在预测第 {i+1}/{n_samples} 帧...", end='\r')
            # 提取单帧数据，确保维度正确
            single_frame = input_data[i:i+1]  # 保持 (1, height, width) 形状
            
            # 进行预测
            frame_pred = careamist.predict(source=single_frame)
            
            # 处理预测结果
            if isinstance(frame_pred, list):
                if len(frame_pred) > 0:
                    frame_pred = frame_pred[0]
                else:
                    raise ValueError(f"第 {i+1} 帧预测结果为空")
            
            # 确保是 numpy 数组
            if not isinstance(frame_pred, np.ndarray):
                frame_pred = np.array(frame_pred)
            
            # 处理维度：确保是 (1, height, width) 或 (1, channels, height, width)
            if len(frame_pred.shape) == 2:
                # (height, width) -> (1, height, width)
                frame_pred = frame_pred[np.newaxis, ...]
            elif len(frame_pred.shape) == 3:
                # 检查是否是 (channels, height, width) 或 (height, width, channels)
                if frame_pred.shape[0] == 1 or frame_pred.shape[0] == 3:
                    # (channels, height, width) -> (1, channels, height, width)
                    frame_pred = frame_pred[np.newaxis, ...]
                elif frame_pred.shape[2] == 1 or frame_pred.shape[2] == 3:
                    # (height, width, channels) -> (1, channels, height, width)
                    frame_pred = np.transpose(frame_pred, (2, 0, 1))[np.newaxis, ...]
                else:
                    # 假设是 (height, width)，添加维度
                    frame_pred = frame_pred[np.newaxis, ...]
            elif len(frame_pred.shape) == 4:
                # 已经是 (1, channels, height, width) 或 (1, height, width, channels)
                if frame_pred.shape[3] == 1 or frame_pred.shape[3] == 3:
                    # (1, height, width, channels) -> (1, channels, height, width)
                    frame_pred = np.transpose(frame_pred, (0, 3, 1, 2))
            
            predictions.append(frame_pred)
        
        print(f"\n  所有 {n_samples} 帧预测完成！")
        
        # 拼接所有预测结果
        if len(predictions[0].shape) == 3:
            # (1, height, width) -> 拼接成 (n, height, width)
            prediction = np.concatenate(predictions, axis=0)
        elif len(predictions[0].shape) == 4:
            # (1, channels, height, width) -> 拼接成 (n, channels, height, width)
            prediction = np.concatenate(predictions, axis=0)
        else:
            prediction = np.stack(predictions, axis=0)
        
        print(f"预测结果（拼接后）形状: {prediction.shape}")
    else:
        # 单张图像预测
        print("单张图像预测...")
        prediction = careamist.predict(source=input_data)
        
        # 处理预测结果：predict() 可能返回列表或数组
        if isinstance(prediction, list):
            # 如果是列表，需要正确拼接
            if len(prediction) > 0:
                # 检查第一个元素的形状
                first_elem = prediction[0]
                if isinstance(first_elem, np.ndarray):
                    # 如果列表中的元素是数组，拼接它们
                    if len(first_elem.shape) == 4:
                        # (1, channels, height, width) -> 拼接成 (n, channels, height, width)
                        prediction = np.concatenate(prediction, axis=0)
                    elif len(first_elem.shape) == 3:
                        # (channels, height, width) -> 添加批次维度后拼接
                        prediction = np.stack(prediction, axis=0)
                    else:
                        prediction = np.array(prediction)
                else:
                    prediction = np.array(prediction)
            else:
                raise ValueError("预测结果列表为空")
            print(f"预测结果（从列表转换）形状: {prediction.shape}")
        else:
            print(f"预测结果形状: {prediction.shape}")
        
        # 确保是 numpy 数组
        if not isinstance(prediction, np.ndarray):
            prediction = np.array(prediction)
    
    print(f"预测结果范围: [{prediction.min():.4f}, {prediction.max():.4f}]")
    
    # 保存结果
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix == '.npy':
            np.save(output_path, prediction)
            print(f"\n预测结果已保存到: {output_path} (numpy 格式)")
        elif output_path.suffix in ['.tif', '.tiff']:
            # 保存为 TIF 格式
            # 处理不同的维度情况
            pred_save = prediction.copy()
            if len(pred_save.shape) == 5:
                # (n_samples, 1, 1, height, width) -> (n_samples, height, width)
                pred_save = pred_save.squeeze()
            elif len(pred_save.shape) == 4:
                # (n_samples, channels, height, width) -> (n_samples, height, width)
                if pred_save.shape[1] == 1:
                    pred_save = pred_save.squeeze(1)
            elif len(pred_save.shape) == 3:
                # 已经是 (n_samples, height, width)
                pass
            
            # 转换为 uint16 或 uint8
            pred_min = pred_save.min()
            pred_max = pred_save.max()
            if pred_max <= 1.0:
                # 假设是归一化的数据，转换为 uint16
                prediction_uint16 = (pred_save * 65535).astype(np.uint16)
            else:
                # 确保值在合理范围内
                pred_save = np.clip(pred_save, 0, 65535)
                prediction_uint16 = pred_save.astype(np.uint16)
            
            tifffile.imwrite(output_path, prediction_uint16)
            print(f"\n预测结果已保存到: {output_path} (TIF 格式)")
        else:
            np.save(output_path.with_suffix('.npy'), prediction)
            print(f"\n预测结果已保存到: {output_path.with_suffix('.npy')} (numpy 格式)")
    
    return prediction


def visualize_results(
    noisy: np.ndarray,
    denoised: np.ndarray,
    save_path: str = None,
    indices: list = None,
    max_images: int = 5,
    save_format: str = 'jpg'
):
    """
    可视化去噪结果，同时保存原始图像和去噪后的图像
    
    Args:
        noisy: 原始噪声图像
        denoised: 去噪后的图像
        save_path: 保存路径（可选），如果不指定，会根据输出路径自动生成
        indices: 要显示的图像索引列表
        max_images: 最多显示的图像数量
        save_format: 保存格式 ('jpg', 'jpeg', 'png', 'tif')，默认为 'jpg'
    """
    # 处理维度
    if len(denoised.shape) == 5:
        # (n_samples, 1, 1, height, width) -> (n_samples, height, width)
        denoised = denoised.squeeze()
    elif len(denoised.shape) == 4:
        # (n_samples, channels, height, width) -> (n_samples, height, width)
        if denoised.shape[1] == 1:
            denoised = denoised.squeeze(1)
    elif len(denoised.shape) == 2:
        denoised = denoised[np.newaxis, ...]
    
    if len(noisy.shape) == 4:
        # (n_samples, channels, height, width) -> (n_samples, height, width)
        if noisy.shape[1] == 1:
            noisy = noisy.squeeze(1)
    elif len(noisy.shape) == 2:
        noisy = noisy[np.newaxis, ...]
    
    # 确保 noisy 和 denoised 的样本数一致
    n_samples = min(noisy.shape[0], denoised.shape[0])
    noisy = noisy[:n_samples]
    denoised = denoised[:n_samples]
    
    # 如果保存格式是 JPG，保存原始图像和去噪后的图像
    if save_format.lower() in ['jpg', 'jpeg']:
        try:
            from PIL import Image
            
            # 确定保存路径
            if save_path is None:
                save_path = '/tmp/n2v_results'
            else:
                save_path = Path(save_path)
                # 移除扩展名，因为我们会为每张图像创建单独的文件
                save_path = save_path.parent / save_path.stem
            
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 保存所有图像
            saved_count = 0
            for idx in range(n_samples):
                # 处理原始图像
                noisy_img = noisy[idx].copy()
                if len(noisy_img.shape) > 2:
                    noisy_img = noisy_img.squeeze()
                
                # 归一化到 0-255
                noisy_min = noisy_img.min()
                noisy_max = noisy_img.max()
                if noisy_max > noisy_min:
                    noisy_img = ((noisy_img - noisy_min) / (noisy_max - noisy_min) * 255).astype(np.uint8)
                else:
                    noisy_img = np.zeros_like(noisy_img, dtype=np.uint8)
                
                # 处理去噪图像
                denoised_img = denoised[idx].copy()
                if len(denoised_img.shape) > 2:
                    denoised_img = denoised_img.squeeze()
                
                # 归一化到 0-255
                denoised_min = denoised_img.min()
                denoised_max = denoised_img.max()
                if denoised_max > denoised_min:
                    denoised_img = ((denoised_img - denoised_min) / (denoised_max - denoised_min) * 255).astype(np.uint8)
                else:
                    denoised_img = np.zeros_like(denoised_img, dtype=np.uint8)
                
                # 保存原始图像
                noisy_path = save_path.parent / f"{save_path.name}_original_{idx:04d}.jpg"
                Image.fromarray(noisy_img).save(str(noisy_path), quality=95)
                saved_count += 1
                
                # 保存去噪图像
                denoised_path = save_path.parent / f"{save_path.name}_denoised_{idx:04d}.jpg"
                Image.fromarray(denoised_img).save(str(denoised_path), quality=95)
                saved_count += 1
            
            print(f"已保存 {saved_count} 张图像到 {save_path.parent}/")
            print(f"  - 原始图像: {save_path.name}_original_*.jpg")
            print(f"  - 去噪图像: {save_path.name}_denoised_*.jpg")
            return
            
        except ImportError:
            print("PIL (Pillow) 未安装，无法保存 JPG 格式，尝试使用 matplotlib...")
            # 如果 PIL 不可用，使用 matplotlib
            save_format = 'png'
        except Exception as e:
            print(f"保存 JPG 时出错: {e}，尝试使用 matplotlib...")
            save_format = 'png'
    
    # 如果保存格式是 TIF，直接保存图像数据
    if save_format.lower() in ['tif', 'tiff']:
        if save_path is None:
            save_path = '/tmp/n2v_results'
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存原始图像
        noisy_save = noisy.copy()
        noisy_min = noisy_save.min()
        noisy_max = noisy_save.max()
        if noisy_max <= 1.0:
            noisy_save = (noisy_save * 65535).astype(np.uint16)
        else:
            noisy_save = np.clip(noisy_save, 0, 65535).astype(np.uint16)
        
        noisy_path = save_path.parent / f"{save_path.name}_original.tif"
        tifffile.imwrite(str(noisy_path), noisy_save)
        print(f"原始图像已保存到: {noisy_path} (TIF 格式, {noisy_save.shape})")
        
        # 保存去噪图像
        denoised_save = denoised.copy()
        denoised_min = denoised_save.min()
        denoised_max = denoised_save.max()
        if denoised_max <= 1.0:
            denoised_save = (denoised_save * 65535).astype(np.uint16)
        else:
            denoised_save = np.clip(denoised_save, 0, 65535).astype(np.uint16)
        
        denoised_path = save_path.parent / f"{save_path.name}_denoised.tif"
        tifffile.imwrite(str(denoised_path), denoised_save)
        print(f"去噪图像已保存到: {denoised_path} (TIF 格式, {denoised_save.shape})")
        return
    
    # 如果保存格式是 PNG，使用 matplotlib 创建对比图
    try:
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端
        import matplotlib.pyplot as plt
        
        if indices is None:
            n_display = min(n_samples, max_images)
            if n_display > 0:
                indices = np.linspace(0, n_samples - 1, n_display, dtype=int)
            else:
                indices = [0]
        
        n_images = len(indices)
        if n_images == 0:
            print("没有可显示的图像")
            return
        
        fig, axes = plt.subplots(n_images, 2, figsize=(10, 5 * n_images))
        
        if n_images == 1:
            axes = axes.reshape(1, -1)
        
        for i, idx in enumerate(indices):
            if idx >= n_samples:
                continue
                
            # 原始图像
            noisy_img = noisy[idx]
            if len(noisy_img.shape) > 2:
                noisy_img = noisy_img.squeeze()
            axes[i, 0].imshow(noisy_img, cmap='gray')
            axes[i, 0].set_title(f'原始图像 #{idx}')
            axes[i, 0].axis('off')
            
            # 去噪图像
            denoised_img = denoised[idx]
            if len(denoised_img.shape) > 2:
                denoised_img = denoised_img.squeeze()
            axes[i, 1].imshow(denoised_img, cmap='gray')
            axes[i, 1].set_title(f'去噪图像 #{idx}')
            axes[i, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            if save_path.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.pdf']:
                save_path = save_path.with_suffix('.png')
            plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
            print(f"可视化对比图已保存到: {save_path}")
        else:
            plt.savefig('/tmp/n2v_comparison.png', dpi=150, bbox_inches='tight')
            print("可视化对比图已保存到: /tmp/n2v_comparison.png")
        
        plt.close()
        
    except ImportError:
        print("matplotlib 未安装，跳过可视化")
    except Exception as e:
        print(f"可视化时出错: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用 N2V 模型进行预测")
    parser.add_argument("--model_path", type=str, required=True,
                       help="模型路径")
    parser.add_argument("--input_path", type=str, required=True,
                       help="输入数据路径")
    parser.add_argument("--output_path", type=str, default=None,
                       help="输出路径")
    parser.add_argument("--use_tiling", action="store_true", default=True,
                       help="是否使用分块预测")
    parser.add_argument("--visualize", action="store_true",
                       help="是否可视化结果")
    parser.add_argument("--visualize_format", type=str, default='jpg',
                       choices=['jpg', 'jpeg', 'png', 'tif', 'tiff'],
                       help="可视化保存格式 (默认: jpg)")
    parser.add_argument("--normalize", action="store_true",
                       help="是否归一化输入数据")
    
    args = parser.parse_args()
    
    # 加载输入数据
    print("正在加载输入数据...")
    input_data = load_tif_data(args.input_path)
    
    # 归一化（如果需要）
    if args.normalize:
        print("正在归一化输入数据...")
        input_data = normalize_data(input_data, method='minmax')
    
    # 预测
    prediction = predict_with_n2v(
        model_path=args.model_path,
        input_data=input_data,
        output_path=args.output_path,
        use_tiling=args.use_tiling
    )
    
    # 可视化
    if args.visualize:
        print("\n正在生成可视化结果...")
        if args.output_path:
            # 根据输出路径生成可视化路径
            output_path = Path(args.output_path)
            if args.visualize_format.lower() in ['tif', 'tiff']:
                vis_path = output_path.parent / f"{output_path.stem}_visualization.tif"
            else:
                vis_path = output_path.parent / f"{output_path.stem}_comparison.png"
        else:
            vis_path = None
        
        visualize_results(
            noisy=input_data,
            denoised=prediction,
            save_path=str(vis_path) if vis_path else None,
            save_format=args.visualize_format
        )
    
    print("\n预测完成！")

