"""
将灰度图像转换为彩色图像
支持多种伪彩色映射方案，适用于科学图像（如荧光图像）的可视化
"""
import numpy as np
import tifffile
from pathlib import Path
import argparse
from load_data import load_tif_data
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import warnings
warnings.filterwarnings('ignore')


def create_green_lut(n=256):
    """
    创建绿色查找表（LUT）
    从黑色渐变到绿色，常用于绿色荧光蛋白（GFP）等荧光图像的可视化
    
    Args:
        n: LUT的大小（默认256）
    
    Returns:
        RGB颜色数组 (n, 3)，值范围 [0, 1]
    """
    # 创建从0到1的线性渐变
    values = np.linspace(0, 1, n)
    
    # 绿色LUT: 从黑色(0,0,0)到绿色(0,1,0)
    # 可以添加一些中间色调使过渡更自然
    green_lut = np.zeros((n, 3))
    
    # R通道：保持为0（黑色到绿色，没有红色）
    green_lut[:, 0] = 0.0
    
    # G通道：从0线性增加到1
    green_lut[:, 1] = values
    
    # B通道：可以设置为0，或者添加少量蓝色使过渡更平滑
    # 这里设置为0，保持纯绿色
    green_lut[:, 2] = 0.0
    
    return green_lut


def apply_green_lut(image, normalize=True):
    """
    使用绿色查找表（green_lut）将灰度图像转换为彩色图像
    
    Args:
        image: 灰度图像数组 (可以是 2D 或 3D)
        normalize: 是否归一化图像到 [0, 1] 范围
    
    Returns:
        彩色图像数组 (height, width, 3) 或 (n, height, width, 3)
    """
    # 创建绿色LUT
    green_lut = create_green_lut(256)
    
    # 处理输入维度
    is_2d = len(image.shape) == 2
    
    if is_2d:
        image = image[np.newaxis, ...]  # (1, height, width)
    
    # 处理多帧图像
    n_frames = image.shape[0]
    colored_images = []
    
    for i in range(n_frames):
        img = image[i].copy()
        
        # 归一化到 [0, 1]
        if normalize:
            img_min = img.min()
            img_max = img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            else:
                img = np.zeros_like(img)
        else:
            # 确保值在 [0, 1] 范围内
            img = np.clip(img, 0, 1)
        
        # 将灰度值映射到LUT索引 [0, 255]
        indices = (img * 255).astype(np.uint8)
        
        # 使用LUT进行颜色映射
        # 将2D索引数组转换为1D，然后索引LUT，再reshape回2D
        h, w = img.shape
        indices_flat = indices.flatten()
        colored_flat = green_lut[indices_flat]  # (h*w, 3)
        colored = colored_flat.reshape(h, w, 3)  # (h, w, 3)
        
        # 转换为 0-255 范围的 uint8
        colored_rgb = (colored * 255).astype(np.uint8)
        
        colored_images.append(colored_rgb)
    
    # 拼接结果
    if len(colored_images) == 1:
        result = colored_images[0]
        if is_2d:
            # 如果是单张2D图像，返回 (height, width, 3)
            return result
        else:
            # 返回 (1, height, width, 3)
            return result[np.newaxis, ...]
    else:
        # 返回 (n, height, width, 3)
        return np.stack(colored_images, axis=0)


def apply_colormap(image, colormap='jet', normalize=True):
    """
    将灰度图像应用伪彩色映射
    
    Args:
        image: 灰度图像数组 (可以是 2D 或 3D)
        colormap: 颜色映射方案，可选值：
            - 'jet': 蓝-青-黄-红（经典，适合荧光图像）
            - 'viridis': 紫-绿-黄（现代，色盲友好）
            - 'hot': 黑-红-黄-白（热图）
            - 'inferno': 黑-红-黄（高对比度）
            - 'plasma': 紫-粉-黄
            - 'magma': 黑-紫-粉-白
            - 'coolwarm': 蓝-白-红（适合有正负值的图像）
            - 'rainbow': 彩虹色
            - 'turbo': 改进的jet（色盲友好）
        normalize: 是否归一化图像到 [0, 1] 范围
    
    Returns:
        彩色图像数组 (height, width, 3) 或 (n, height, width, 3)
    """
    # 特殊处理 green_lut
    if colormap == 'green_lut':
        return apply_green_lut(image, normalize=normalize)
    
    # 获取matplotlib的colormap
    try:
        cmap = plt.get_cmap(colormap)
    except ValueError:
        print(f"警告: 颜色映射 '{colormap}' 不存在，使用 'jet' 替代")
        cmap = plt.get_cmap('jet')
    
    # 处理输入维度
    original_shape = image.shape
    is_2d = len(image.shape) == 2
    
    if is_2d:
        image = image[np.newaxis, ...]  # (1, height, width)
    
    # 处理多帧图像
    n_frames = image.shape[0]
    colored_images = []
    
    for i in range(n_frames):
        img = image[i].copy()
        
        # 归一化到 [0, 1]
        if normalize:
            img_min = img.min()
            img_max = img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            else:
                img = np.zeros_like(img)
        else:
            # 确保值在 [0, 1] 范围内
            img = np.clip(img, 0, 1)
        
        # 应用colormap，得到 (height, width, 4) RGBA
        colored = cmap(img)
        
        # 转换为 RGB (去掉 alpha 通道)
        colored_rgb = colored[:, :, :3]
        
        # 转换为 0-255 范围的 uint8
        colored_rgb = (colored_rgb * 255).astype(np.uint8)
        
        colored_images.append(colored_rgb)
    
    # 拼接结果
    if len(colored_images) == 1:
        result = colored_images[0]
        if is_2d:
            # 如果是单张2D图像，返回 (height, width, 3)
            return result
        else:
            # 返回 (1, height, width, 3)
            return result[np.newaxis, ...]
    else:
        # 返回 (n, height, width, 3)
        return np.stack(colored_images, axis=0)


def save_colored_image(image, output_path, format='auto'):
    """
    保存彩色图像
    
    Args:
        image: 彩色图像数组 (height, width, 3) 或 (n, height, width, 3)
        output_path: 输出路径
        format: 保存格式 ('auto', 'tif', 'jpg', 'png')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 自动检测格式
    if format == 'auto':
        if output_path.suffix.lower() in ['.tif', '.tiff']:
            format = 'tif'
        elif output_path.suffix.lower() in ['.jpg', '.jpeg']:
            format = 'jpg'
        elif output_path.suffix.lower() == '.png':
            format = 'png'
        else:
            format = 'png'  # 默认使用PNG
    
    # 处理维度
    if len(image.shape) == 3:
        # (height, width, 3) -> 单张图像
        image = image[np.newaxis, ...]
    
    n_frames = image.shape[0]
    
    if format == 'tif':
        # 保存为TIF格式（支持多帧）
        # TIF格式需要 (n, height, width) 或 (n, height, width, channels)
        if image.shape[-1] == 3:
            # (n, height, width, 3) -> 保存为RGB TIF
            tifffile.imwrite(str(output_path), image, photometric='rgb')
        else:
            tifffile.imwrite(str(output_path), image)
        print(f"已保存 {n_frames} 帧彩色图像到: {output_path} (TIF格式)")
    
    elif format in ['jpg', 'jpeg', 'png']:
        try:
            from PIL import Image
            
            if n_frames == 1:
                # 单张图像
                img = Image.fromarray(image[0])
                img.save(str(output_path), quality=95 if format == 'jpg' else None)
                print(f"已保存彩色图像到: {output_path}")
            else:
                # 多帧图像，保存为单独的文件
                base_path = output_path.parent / output_path.stem
                for i in range(n_frames):
                    frame_path = base_path.parent / f"{base_path.name}_frame_{i:04d}.{format}"
                    img = Image.fromarray(image[i])
                    img.save(str(frame_path), quality=95 if format == 'jpg' else None)
                print(f"已保存 {n_frames} 帧彩色图像到: {base_path.parent}/")
                print(f"  文件名格式: {base_path.name}_frame_*.{format}")
        
        except ImportError:
            print("PIL (Pillow) 未安装，使用matplotlib保存...")
            # 使用matplotlib保存
            if n_frames == 1:
                plt.imsave(str(output_path), image[0])
                print(f"已保存彩色图像到: {output_path}")
            else:
                base_path = output_path.parent / output_path.stem
                for i in range(n_frames):
                    frame_path = base_path.parent / f"{base_path.name}_frame_{i:04d}.{format}"
                    plt.imsave(str(frame_path), image[i])
                print(f"已保存 {n_frames} 帧彩色图像到: {base_path.parent}/")
    
    else:
        raise ValueError(f"不支持的保存格式: {format}")


def convert_grayscale_to_color(
    input_path,
    output_path,
    colormap='jet',
    normalize=True,
    output_format='auto',
    max_frames=None
):
    """
    将灰度图像转换为彩色图像的主函数
    
    Args:
        input_path: 输入灰度图像路径
        output_path: 输出彩色图像路径
        colormap: 颜色映射方案
        normalize: 是否归一化
        output_format: 输出格式 ('auto', 'tif', 'jpg', 'png')
        max_frames: 最多转换的帧数（None表示转换所有帧）
    """
    print("=" * 60)
    print("灰度图转彩色图")
    print("=" * 60)
    
    # 加载输入图像
    print(f"\n正在加载图像: {input_path}")
    image = load_tif_data(input_path)
    
    original_shape = image.shape
    print(f"输入图像原始形状: {original_shape}")
    print(f"输入图像数据类型: {image.dtype}")
    print(f"输入图像值范围: [{image.min():.4f}, {image.max():.4f}]")
    
    # 处理多帧图像：如果指定了max_frames，只取前N张
    if max_frames is not None and max_frames > 0:
        # 处理不同的维度情况
        if len(image.shape) == 2:
            # 单张2D图像，不需要处理
            print(f"单张图像，无需截取")
        elif len(image.shape) == 3:
            # (n_frames, height, width)
            n_frames = image.shape[0]
            if n_frames > max_frames:
                image = image[:max_frames]
                print(f"已截取前 {max_frames} 帧（共 {n_frames} 帧）")
            else:
                print(f"图像共有 {n_frames} 帧，少于指定的 {max_frames} 帧，转换所有帧")
        elif len(image.shape) == 4:
            # (n_frames, channels, height, width) 或 (n_frames, height, width, channels)
            n_frames = image.shape[0]
            if n_frames > max_frames:
                image = image[:max_frames]
                print(f"已截取前 {max_frames} 帧（共 {n_frames} 帧）")
            else:
                print(f"图像共有 {n_frames} 帧，少于指定的 {max_frames} 帧，转换所有帧")
        else:
            print(f"警告: 未知的图像维度 {image.shape}，跳过帧数限制")
    
    print(f"实际转换的图像形状: {image.shape}")
    
    # 应用颜色映射
    print(f"\n正在应用颜色映射: {colormap}")
    colored_image = apply_colormap(image, colormap=colormap, normalize=normalize)
    
    print(f"彩色图像形状: {colored_image.shape}")
    
    # 保存结果
    print(f"\n正在保存彩色图像...")
    save_colored_image(colored_image, output_path, format=output_format)
    
    print("\n转换完成！")


def list_available_colormaps():
    """列出所有可用的颜色映射方案"""
    colormaps = [
        'jet',        # 经典蓝-青-黄-红
        'viridis',    # 紫-绿-黄（色盲友好）
        'hot',        # 黑-红-黄-白（热图）
        'inferno',    # 黑-红-黄（高对比度）
        'plasma',     # 紫-粉-黄
        'magma',      # 黑-紫-粉-白
        'coolwarm',   # 蓝-白-红
        'rainbow',    # 彩虹色
        'turbo',      # 改进的jet（色盲友好）
        'green_lut',  # 绿色查找表（黑到绿，适合GFP等绿色荧光）
        'spring',     # 品红-黄
        'summer',     # 绿-黄
        'autumn',     # 红-黄
        'winter',     # 蓝-青
        'bone',       # 黑-白（蓝调）
        'copper',     # 黑-铜色
        'gray',       # 灰度（虽然不会改变颜色，但可以用于测试）
    ]
    return colormaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="将灰度图像转换为彩色图像（使用伪彩色映射）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
可用的颜色映射方案:
  jet       - 蓝-青-黄-红（经典，适合荧光图像）
  viridis   - 紫-绿-黄（现代，色盲友好）
  hot       - 黑-红-黄-白（热图）
  inferno   - 黑-红-黄（高对比度）
  plasma    - 紫-粉-黄
  magma     - 黑-紫-粉-白
  coolwarm  - 蓝-白-红（适合有正负值的图像）
  rainbow   - 彩虹色
  turbo     - 改进的jet（色盲友好）
  green_lut - 绿色查找表（黑到绿，适合GFP等绿色荧光图像）

示例:
  # 使用默认的jet颜色映射
  python grayscale_to_color.py --input data/image.tif --output results/colored.tif
  
  # 使用viridis颜色映射
  python grayscale_to_color.py --input data/image.tif --output results/colored.png --colormap viridis
  
  # 不归一化（保持原始值范围）
  python grayscale_to_color.py --input data/image.tif --output results/colored.jpg --no-normalize
  
  # 只转换前10张图像
  python grayscale_to_color.py --input data/image.tif --output results/colored.tif --max-frames 10
  
  # 使用绿色查找表（适合GFP等绿色荧光图像）
  python grayscale_to_color.py --input data/image.tif --output results/colored.tif --colormap green_lut
        """
    )
    
    parser.add_argument("--input", "-i", type=str, required=True,
                       help="输入灰度图像路径（支持TIF格式）")
    parser.add_argument("--output", "-o", type=str, required=True,
                       help="输出彩色图像路径")
    parser.add_argument("--colormap", "-c", type=str, default='jet',
                       choices=list_available_colormaps(),
                       help="颜色映射方案（默认: jet）")
    parser.add_argument("--no-normalize", action="store_true",
                       help="不归一化图像（保持原始值范围，但会裁剪到[0,1]）")
    parser.add_argument("--format", "-f", type=str, default='auto',
                       choices=['auto', 'tif', 'jpg', 'png'],
                       help="输出格式（默认: auto，根据文件扩展名自动检测）")
    parser.add_argument("--max-frames", "-n", type=int, default=None,
                       help="最多转换的帧数（仅对多帧TIF有效，默认转换所有帧）")
    parser.add_argument("--list-colormaps", action="store_true",
                       help="列出所有可用的颜色映射方案")
    
    args = parser.parse_args()
    
    # 列出可用的颜色映射
    if args.list_colormaps:
        print("可用的颜色映射方案:")
        for cmap in list_available_colormaps():
            print(f"  - {cmap}")
        exit(0)
    
    # 执行转换
    convert_grayscale_to_color(
        input_path=args.input,
        output_path=args.output,
        colormap=args.colormap,
        normalize=not args.no_normalize,
        output_format=args.format,
        max_frames=args.max_frames
    )

