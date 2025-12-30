#!/usr/bin/env python3
"""
使用 Cellpose 进行细胞分割
支持处理 TIF 和 PNG 格式的图像
"""

import os
import argparse
import numpy as np
from pathlib import Path
from typing import Union, Optional

try:
    from scipy import ndimage
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from skimage import measure, morphology, filters
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

try:
    from cellpose import models, io, plot
    CELLPOSE_AVAILABLE = True
except ImportError:
    CELLPOSE_AVAILABLE = False
    print("警告: cellpose 未安装，请先安装: pip install cellpose")

try:
    import tifffile
    TIF_AVAILABLE = True
except ImportError:
    TIF_AVAILABLE = False
    print("警告: tifffile 未安装，请先安装: pip install tifffile")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("警告: PIL 未安装，请先安装: pip install pillow")


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """
    加载图像文件（支持 TIF 和 PNG）
    
    参数:
        image_path: 图像文件路径
        
    返回:
        numpy 数组，形状为 (height, width) 或 (channels, height, width)
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"图像文件不存在: {image_path}")
    
    ext = image_path.suffix.lower()
    
    if ext in ['.tif', '.tiff']:
        if not TIF_AVAILABLE:
            raise ImportError("需要 tifffile 库来处理 TIF 文件")
        img = tifffile.imread(str(image_path))
        print(f"  加载 TIF 图像: {img.shape}, dtype={img.dtype}")
        
    elif ext in ['.png', '.jpg', '.jpeg']:
        if not PIL_AVAILABLE:
            raise ImportError("需要 PIL 库来处理 PNG/JPG 文件")
        img = np.array(Image.open(str(image_path)))
        print(f"  加载图像: {img.shape}, dtype={img.dtype}")
        
    else:
        raise ValueError(f"不支持的图像格式: {ext}")
    
    # 如果是彩色图像，转换为灰度
    if len(img.shape) == 3:
        if img.shape[0] == 3 or img.shape[0] == 4:  # (channels, H, W)
            # 取第一个通道或转换为灰度
            img = img[0] if img.shape[0] <= 4 else img
        elif img.shape[2] == 3 or img.shape[2] == 4:  # (H, W, channels)
            # RGB/RGBA 转灰度
            if img.shape[2] == 3:
                img = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
            else:
                img = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
    
    # 确保是 2D 数组
    if len(img.shape) != 2:
        raise ValueError(f"图像维度不正确，期望 2D，得到 {img.shape}")
    
    return img.astype(np.float32)


def preprocess_image(image: np.ndarray, 
                    normalize: bool = True,
                    enhance_contrast: bool = False,
                    percentile_clip: tuple = (1, 99)) -> np.ndarray:
    """
    预处理图像以提高分割效果
    
    参数:
        image: 输入图像数组
        normalize: 是否归一化到 0-1 范围
        enhance_contrast: 是否增强对比度（使用百分位数裁剪）
        percentile_clip: 对比度增强的百分位数范围 (low, high)
        
    返回:
        预处理后的图像
    """
    img = image.copy()
    
    # 打印原始图像统计信息
    print(f"  原始图像统计: min={img.min():.2f}, max={img.max():.2f}, "
          f"mean={img.mean():.2f}, std={img.std():.2f}")
    
    # 对比度增强（百分位数裁剪）
    if enhance_contrast:
        p_low, p_high = np.percentile(img, percentile_clip)
        img = np.clip(img, p_low, p_high)
        print(f"  对比度增强: 裁剪到 [{p_low:.2f}, {p_high:.2f}]")
    
    # 归一化到 0-1 范围
    if normalize:
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = img - img_min
        print(f"  归一化到 [0, 1] 范围")
    
    # 打印处理后统计信息
    print(f"  处理后统计: min={img.min():.2f}, max={img.max():.2f}, "
          f"mean={img.mean():.2f}, std={img.std():.2f}")
    
    return img


def estimate_diameter_from_image(image: np.ndarray, worm_mode: bool = False) -> float:
    """
    基于图像内容智能估计目标直径
    
    参数:
        image: 输入图像数组（已归一化到 0-1 范围）
        worm_mode: 是否为线虫模式
        
    返回:
        估计的直径（像素）
    """
    h, w = image.shape
    
    # 方法1: 使用边缘检测和连通域分析
    if SKIMAGE_AVAILABLE:
        try:
            # 转换为 0-255 范围用于边缘检测
            img_uint8 = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
            
            # 使用 Otsu 阈值进行二值化
            threshold = filters.threshold_otsu(img_uint8)
            binary = img_uint8 > threshold
            
            # 形态学操作去除噪声
            binary = morphology.remove_small_objects(binary, min_size=50)
            binary = morphology.binary_closing(binary, morphology.disk(3))
            
            # 查找连通域
            labeled = measure.label(binary)
            regions = measure.regionprops(labeled)
            
            if len(regions) > 0:
                # 计算所有连通域的等效直径
                diameters = []
                for region in regions:
                    if region.area > 10:  # 过滤太小的区域
                        equiv_diameter = region.equivalent_diameter
                        # 对于线虫，使用最小轴长度；对于细胞，使用等效直径
                        if worm_mode:
                            # 线虫：使用最小轴长度（宽度）
                            if hasattr(region, 'minor_axis_length'):
                                diameters.append(region.minor_axis_length)
                            else:
                                diameters.append(equiv_diameter * 0.5)
                        else:
                            diameters.append(equiv_diameter)
                
                if diameters:
                    # 使用中位数作为估计值（更稳健）
                    estimated_diameter = np.median(diameters)
                    print(f"  基于图像内容估计直径: {estimated_diameter:.1f} 像素 (方法: 连通域分析)")
                    return float(estimated_diameter)
        except Exception as e:
            print(f"  连通域分析失败: {e}，使用备用方法")
    
    # 方法2: 使用图像梯度分析（检测边缘强度）
    if SCIPY_AVAILABLE:
        try:
            # 转换为 0-255 范围
            img_uint8 = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
            
            # 计算梯度
            grad_y = ndimage.sobel(img_uint8, axis=0)
            grad_x = ndimage.sobel(img_uint8, axis=1)
            gradient_magnitude = np.hypot(grad_x, grad_y)
            
            # 使用阈值找到强边缘
            edge_threshold = np.percentile(gradient_magnitude, 90)
            edges = gradient_magnitude > edge_threshold
            
            if np.any(edges):
                # 计算边缘之间的距离分布
                edge_coords = np.where(edges)
                if len(edge_coords[0]) > 10:
                    # 采样边缘点计算平均距离
                    sample_size = min(100, len(edge_coords[0]))
                    indices = np.random.choice(len(edge_coords[0]), sample_size, replace=False)
                    sampled_y = edge_coords[0][indices]
                    sampled_x = edge_coords[1][indices]
                    
                    # 计算最近邻距离（简化版本，避免导入 scipy.spatial）
                    distances = []
                    for i in range(0, len(sampled_y), 10):
                        if i + 1 < len(sampled_y):
                            # 计算到其他点的最小距离
                            y_i, x_i = sampled_y[i], sampled_x[i]
                            min_dist = float('inf')
                            for j in range(i+1, min(i+11, len(sampled_y))):
                                y_j, x_j = sampled_y[j], sampled_x[j]
                                dist = np.sqrt((y_i - y_j)**2 + (x_i - x_j)**2)
                                min_dist = min(min_dist, dist)
                            if min_dist < float('inf'):
                                distances.append(min_dist)
                    
                    if distances:
                        estimated_diameter = np.median(distances) * 2  # 直径约为距离的2倍
                        if worm_mode:
                            estimated_diameter *= 0.6  # 线虫通常更细
                        print(f"  基于图像内容估计直径: {estimated_diameter:.1f} 像素 (方法: 梯度分析)")
                        return float(estimated_diameter)
        except Exception as e:
            print(f"  梯度分析失败: {e}，使用备用方法")
    
    # 方法3: 基于图像尺寸的启发式估计（备用方法）
    if worm_mode:
        # 线虫：使用图像最小尺寸的 1/60 到 1/100
        estimated_diameter = min(h, w) / 80
    else:
        # 细胞：使用图像最小尺寸的 1/20 到 1/30
        estimated_diameter = min(h, w) / 25
    
    print(f"  使用图像尺寸估算直径: {estimated_diameter:.1f} 像素 (方法: 启发式)")
    return float(estimated_diameter)


def process_long_worm_morphology(image_path: Union[str, Path],
                                 output_dir: Union[str, Path],
                                 normalize: bool = True,
                                 enhance_contrast: bool = True,
                                 percentile_clip: tuple = (1, 99),
                                 save_png: bool = True,
                                 save_tif: bool = True,
                                 save_overlay: bool = True):
    """
    使用形态学方法处理细长线虫（针对跨越整个图像的细长目标）
    
    参数:
        image_path: 输入图像路径
        output_dir: 输出目录
        normalize: 是否归一化图像
        enhance_contrast: 是否增强对比度
        percentile_clip: 对比度增强的百分位数范围
        save_png: 是否保存 PNG 格式
        save_tif: 是否保存 TIF 格式
        save_overlay: 是否保存叠加图像
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("需要 scipy 库来处理细长线虫，请安装: pip install scipy")
    
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    
    print("1. 加载图像...")
    image = load_image(image_path)
    
    print("2. 预处理图像...")
    image = preprocess_image(image, normalize=normalize,
                            enhance_contrast=enhance_contrast,
                            percentile_clip=percentile_clip)
    
    print("3. 使用形态学方法检测细长线虫...")
    
    # 转换为 0-255 范围
    img_uint8 = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
    h, w = img_uint8.shape
    
    # ⚡ 性能优化：自动下采样大图像以加速阈值选择
    # 如果图像超过2000万像素，下采样到50%进行快速阈值选择
    if h * w > 20_000_000:
        from scipy.ndimage import zoom
        downsample_factor = 0.5
        img_small = zoom(img_uint8, downsample_factor, order=1).astype(np.uint8)
        h_small, w_small = img_small.shape
        print(f"  ⚡ 图像较大 ({h*w/1e6:.1f}M像素)，下采样到{h_small}x{w_small}以加速阈值选择")
        img_for_thresh = img_small
        image_area_thresh = h_small * w_small
    else:
        img_for_thresh = img_uint8
        image_area_thresh = h * w
    
    # 方法1: 使用智能阈值选择，避免背景被误检
    print("  步骤1: 智能阈值分割（避免背景误检）...")
    
    # 尝试多个阈值，选择最合理的（连通域数量少，面积适中）
    thresholds_to_try = [
        np.percentile(img_for_thresh, 55),  # 55百分位数
        np.percentile(img_for_thresh, 60),  # 60百分位数
        np.percentile(img_for_thresh, 65),  # 65百分位数
        np.percentile(img_for_thresh, 50),  # 50百分位数（中位数）
        np.percentile(img_for_thresh, 45),  # 45百分位数
    ]
    
    best_binary = None
    best_score = -1
    best_thresh = None
    
    for thresh in thresholds_to_try:
        test_binary = img_for_thresh > thresh
        # 快速检查连通域
        if SCIPY_AVAILABLE:
            from scipy.ndimage import label
            labeled_test, num_features = label(test_binary)
            if num_features > 0:
                # 计算最大连通域的面积比例
                max_area = 0
                total_foreground = np.sum(test_binary)
                for i in range(1, num_features + 1):
                    area = np.sum(labeled_test == i)
                    max_area = max(max_area, area)
                
                area_ratio = max_area / image_area_thresh
                foreground_ratio = total_foreground / image_area_thresh
                
                # 理想情况：1-5个连通域，最大连通域占图像的5%-40%（线虫不会太大）
                # 前景总面积应该在10%-50%之间
                if (1 <= num_features <= 5 and 
                    0.05 <= area_ratio <= 0.4 and 
                    0.1 <= foreground_ratio <= 0.5):
                    # 分数：连通域数量越少越好，面积比例越接近20%越好
                    num_score = 1.0 / (1 + abs(num_features - 2))
                    area_score = 1.0 - abs(area_ratio - 0.15) / 0.15  # 理想15%
                    total_score = num_score * 0.4 + area_score * 0.6
                    
                    if total_score > best_score:
                        best_score = total_score
                        best_binary = test_binary
                        best_thresh = thresh
                        print(f"    尝试阈值 {thresh:.1f}: {num_features} 个连通域, "
                              f"最大区域 {area_ratio*100:.1f}%, 分数 {total_score:.3f}")
    
    # 将最佳阈值应用到原始尺寸图像
    if best_thresh is not None:
        threshold = best_thresh
        binary = img_uint8 > threshold
        print(f"  选择最佳阈值 {threshold:.1f}，分数: {best_score:.3f}")
    else:
        # 如果都不理想，使用中等阈值
        threshold = np.percentile(img_uint8, 55)
        binary = img_uint8 > threshold
        print(f"  使用默认阈值: {threshold:.1f}")
    
    # 形态学操作：去除小噪声，连接断开的区域
    print("  步骤2: 形态学操作...")
    
    # 先去除小噪声
    if SKIMAGE_AVAILABLE:
        # 计算合理的 min_size：图像面积的 0.1%
        min_size = max(100, int(img_uint8.size * 0.001))
        binary = morphology.remove_small_objects(binary, min_size=min_size)
        # 使用较小的结构元素，避免连接背景
        selem = morphology.disk(2)  # 减小到2
        binary = morphology.binary_closing(binary, selem)
        binary = morphology.binary_opening(binary, selem)
    else:
        # 使用 scipy 的基本形态学操作
        from scipy.ndimage import label
        # 计算合理的 min_size
        min_size = max(100, int(img_uint8.size * 0.001))
        labeled_noise, num_features = label(binary)
        for i in range(1, num_features + 1):
            if np.sum(labeled_noise == i) < min_size:
                binary[labeled_noise == i] = False
        
        # 使用较小的结构元素
        structure = np.ones((5, 5), dtype=bool)  # 减小到5x5
        binary = ndimage.binary_closing(binary, structure=structure)
        binary = ndimage.binary_opening(binary, structure=structure)
    
    # 查找连通域
    print("  步骤3: 查找连通域...")
    if SKIMAGE_AVAILABLE:
        labeled = measure.label(binary)
        regions = measure.regionprops(labeled)
    else:
        # 使用 scipy 的连通域标记
        from scipy.ndimage import label, find_objects
        labeled, num_features = label(binary)
        # 手动计算区域属性
        regions = []
        for i in range(1, num_features + 1):
            mask = (labeled == i)
            if np.sum(mask) > 0:
                coords = np.where(mask)
                y_coords, x_coords = coords[0], coords[1]
                # 计算基本属性
                area = len(y_coords)
                if area > 10:  # 只保留较大的区域
                    y_min, y_max = y_coords.min(), y_coords.max()
                    x_min, x_max = x_coords.min(), x_coords.max()
                    # 计算主轴长度（简化版本）
                    if len(y_coords) > 1:
                        # 使用协方差矩阵的主轴
                        coords_centered = np.column_stack([y_coords - y_coords.mean(), 
                                                          x_coords - x_coords.mean()])
                        cov = np.cov(coords_centered.T)
                        eigenvals = np.linalg.eigvals(cov)
                        major_axis_length = 4 * np.sqrt(eigenvals.max()) if eigenvals.max() > 0 else 0
                        minor_axis_length = 4 * np.sqrt(eigenvals.min()) if eigenvals.min() > 0 else 0
                    else:
                        major_axis_length = minor_axis_length = 0
                    
                    # 创建简单的区域对象
                    class SimpleRegion:
                        def __init__(self, label, area, major_axis, minor_axis):
                            self.label = label
                            self.area = area
                            self.major_axis_length = major_axis
                            self.minor_axis_length = minor_axis
                    
                    regions.append(SimpleRegion(i, area, major_axis_length, minor_axis_length))
    
    if len(regions) == 0:
        print("  ⚠️  未找到任何连通域，尝试更宽松的参数...")
        # 尝试更宽松的阈值
        threshold = np.percentile(img_uint8, 30)  # 使用30百分位数
        binary = img_uint8 > threshold
        
        if SKIMAGE_AVAILABLE:
            binary = morphology.remove_small_objects(binary, min_size=50)
            binary = morphology.binary_closing(binary, morphology.disk(5))
            labeled = measure.label(binary)
            regions = measure.regionprops(labeled)
        else:
            # 使用 scipy 的方法
            from scipy.ndimage import label
            labeled, num_features = label(binary)
            # 去除小区域
            for i in range(1, num_features + 1):
                if np.sum(labeled == i) < 50:
                    binary[labeled == i] = False
            # 重新标记
            labeled, num_features = label(binary)
            # 重新计算区域
            regions = []
            for i in range(1, num_features + 1):
                mask = (labeled == i)
                if np.sum(mask) > 0:
                    coords = np.where(mask)
                    area = len(coords[0])
                    if area > 10:
                        y_coords, x_coords = coords[0], coords[1]
                        coords_centered = np.column_stack([y_coords - y_coords.mean(), 
                                                          x_coords - x_coords.mean()])
                        if len(coords_centered) > 1:
                            cov = np.cov(coords_centered.T)
                            eigenvals = np.linalg.eigvals(cov)
                            major_axis_length = 4 * np.sqrt(eigenvals.max()) if eigenvals.max() > 0 else 0
                            minor_axis_length = 4 * np.sqrt(eigenvals.min()) if eigenvals.min() > 0 else 0
                        else:
                            major_axis_length = minor_axis_length = 0
                        
                        class SimpleRegion:
                            def __init__(self, label, area, major_axis, minor_axis):
                                self.label = label
                                self.area = area
                                self.major_axis_length = major_axis
                                self.minor_axis_length = minor_axis
                        
                        regions.append(SimpleRegion(i, area, major_axis_length, minor_axis_length))
    
    # 选择最可能是线虫的连通域（基于形状特征）
    if len(regions) > 0:
        h, w = img_uint8.shape
        image_area = h * w
        
        # 计算每个区域的特征分数
        region_scores = []
        for region in regions:
            area = region.area
            area_ratio = area / image_area
            
            # 计算长宽比（线虫应该是细长的）
            if hasattr(region, 'major_axis_length') and hasattr(region, 'minor_axis_length'):
                if region.minor_axis_length > 0:
                    aspect_ratio = region.major_axis_length / region.minor_axis_length
                else:
                    aspect_ratio = 1.0
            else:
                # 使用边界框估算
                aspect_ratio = 1.0
            
            # 分数计算：
            # 1. 面积不能太大（不能是背景）也不能太小
            # 2. 长宽比应该较大（线虫是细长的）
            # 3. 面积比例应该在合理范围内（5%-60%）
            if 0.05 <= area_ratio <= 0.6:  # 面积在图像的5%-60%之间
                # 线虫通常长宽比 > 3
                shape_score = min(aspect_ratio / 3.0, 2.0)  # 长宽比越大越好，但不超过2倍
                area_score = 1.0 - abs(area_ratio - 0.2) / 0.2  # 理想面积约20%
                total_score = shape_score * 0.6 + area_score * 0.4
            else:
                total_score = -1  # 面积不合理，排除
            
            region_scores.append((total_score, region, area_ratio, aspect_ratio))
        
        # 按分数排序
        region_scores.sort(key=lambda x: x[0], reverse=True)
        
        # 选择分数最高的区域
        if region_scores and region_scores[0][0] > 0:
            best_region = region_scores[0][1]
            best_area_ratio = region_scores[0][2]
            best_aspect_ratio = region_scores[0][3]
            
            print(f"  找到 {len(regions)} 个连通域")
            print(f"  最佳区域面积: {best_region.area} 像素 ({best_area_ratio*100:.1f}% 图像)")
            if hasattr(best_region, 'major_axis_length'):
                print(f"  线虫长度（主轴）: {best_region.major_axis_length:.1f} 像素")
                print(f"  线虫宽度（次轴）: {best_region.minor_axis_length:.1f} 像素")
                print(f"  长宽比: {best_aspect_ratio:.2f}")
            
            # 创建掩码（只保留最佳区域）
            masks = np.zeros_like(labeled, dtype=np.uint16)
            masks[labeled == best_region.label] = 1
            
            # 如果还有其他合理的区域（分数 > 0.5），也可以包含
            worm_id = 2
            for score, region, area_ratio, aspect_ratio in region_scores[1:]:
                if score > 0.5 and 0.05 <= area_ratio <= 0.6:
                    masks[labeled == region.label] = worm_id
                    print(f"  包含额外线虫，面积: {region.area} 像素 ({area_ratio*100:.1f}% 图像)")
                    worm_id += 1
            
            num_worms = len(np.unique(masks)) - 1
            print(f"  检测到 {num_worms} 个线虫")
        else:
            print(f"  ⚠️  找到 {len(regions)} 个连通域，但都不符合线虫特征")
            print(f"  可能原因：背景被误检，或线虫特征不明显")
            # 如果所有区域都不合理，选择面积适中的（排除最大的，可能是背景）
            regions_sorted = sorted(regions, key=lambda r: r.area, reverse=True)
            if len(regions_sorted) > 1:
                # 选择第二大的（排除最大的背景）
                selected_region = regions_sorted[1]
                masks = np.zeros_like(labeled, dtype=np.uint16)
                masks[labeled == selected_region.label] = 1
                num_worms = 1
                print(f"  使用第二大连通域（排除可能的背景）")
            else:
                masks = np.zeros_like(labeled, dtype=np.uint16)
                num_worms = 0
    else:
        print("  ✗ 未检测到线虫")
        masks = np.zeros_like(img_uint8, dtype=np.uint16)
        num_worms = 0
    
    # 保存结果
    print("4. 保存结果...")
    base_name = image_path.stem
    saved_files = save_results(
        masks, image, output_dir, base_name,
        save_png=save_png, save_tif=save_tif, save_overlay=save_overlay
    )
    
    print(f"\n✓ 处理完成: {image_path.name}")
    return masks, saved_files


def save_results(masks: np.ndarray, 
                 image: np.ndarray,
                 output_dir: Union[str, Path],
                 base_name: str,
                 save_png: bool = True,
                 save_tif: bool = True,
                 save_overlay: bool = True):
    """
    保存分割结果
    
    参数:
        masks: 分割掩码数组
        image: 原始图像
        output_dir: 输出目录
        base_name: 基础文件名（不含扩展名）
        save_png: 是否保存 PNG 格式的掩码
        save_tif: 是否保存 TIF 格式的掩码
        save_overlay: 是否保存叠加可视化图像
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = []
    
    # 保存掩码为 TIF
    if save_tif:
        mask_tif_path = output_dir / f"{base_name}_masks.tif"
        tifffile.imwrite(str(mask_tif_path), masks.astype(np.uint16))
        saved_files.append(mask_tif_path)
        print(f"  ✓ 保存掩码 TIF: {mask_tif_path}")
    
    # 保存掩码为 PNG
    if save_png:
        mask_png_path = output_dir / f"{base_name}_masks.png"
        # 将掩码归一化到 0-255 范围用于 PNG
        mask_normalized = (masks / masks.max() * 255).astype(np.uint8) if masks.max() > 0 else masks.astype(np.uint8)
        Image.fromarray(mask_normalized).save(str(mask_png_path))
        saved_files.append(mask_png_path)
        print(f"  ✓ 保存掩码 PNG: {mask_png_path}")
    
    # 保存叠加可视化图像
    if save_overlay:
        overlay_path = output_dir / f"{base_name}_overlay.png"
        try:
            # 创建叠加图像
            overlay = plot.mask_overlay(image, masks)
            Image.fromarray(overlay).save(str(overlay_path))
            saved_files.append(overlay_path)
            print(f"  ✓ 保存叠加图像: {overlay_path}")
        except Exception as e:
            print(f"  警告: 无法保存叠加图像: {e}")
    
    # 保存统计信息
    stats_path = output_dir / f"{base_name}_stats.txt"
    num_cells = len(np.unique(masks)) - 1  # 减去背景
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write(f"Cellpose 分割结果统计\n")
        f.write(f"{'='*50}\n")
        f.write(f"图像: {base_name}\n")
        f.write(f"检测到的细胞数量: {num_cells}\n")
        f.write(f"掩码形状: {masks.shape}\n")
        f.write(f"掩码数据类型: {masks.dtype}\n")
        f.write(f"掩码值范围: [{masks.min()}, {masks.max()}]\n")
    saved_files.append(stats_path)
    print(f"  ✓ 保存统计信息: {stats_path}")
    
    return saved_files


def process_image(image_path: Union[str, Path],
                  output_dir: Union[str, Path],
                  model_type: str = 'cyto',
                  channels: list = [0, 0],
                  diameter: Optional[float] = None,
                  flow_threshold: float = 0.4,
                  cellprob_threshold: float = 0.0,
                  gpu: bool = True,
                  save_png: bool = True,
                  save_tif: bool = True,
                  save_overlay: bool = True,
                  normalize: bool = True,
                  enhance_contrast: bool = False,
                  percentile_clip: tuple = (1, 99),
                  use_builtin_diameter: bool = True,
                  worm_mode: bool = False,
                  long_worm_mode: bool = False):
    """
    处理单个图像文件
    
    参数:
        image_path: 输入图像路径
        output_dir: 输出目录
        model_type: 模型类型 ('cyto' 或 'nuclei')
        channels: 通道设置 [channel1, channel2]，[0,0] 表示灰度
        diameter: 细胞直径（像素），None 表示自动估计
        flow_threshold: 流阈值
        cellprob_threshold: 细胞概率阈值
        gpu: 是否使用 GPU
        save_png: 是否保存 PNG 格式
        save_tif: 是否保存 TIF 格式
        save_overlay: 是否保存叠加图像
        normalize: 是否归一化图像
        enhance_contrast: 是否增强对比度
        percentile_clip: 对比度增强的百分位数范围
        use_builtin_diameter: 是否使用内置直径估计
        worm_mode: 线虫模式（针对线虫优化参数）
        long_worm_mode: 细长线虫模式（针对跨越整个图像的细长线虫，使用形态学方法）
    """
    if not CELLPOSE_AVAILABLE:
        raise ImportError("cellpose 未安装")
    
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    
    print(f"\n处理图像: {image_path.name}")
    print(f"{'='*60}")
    
    # 细长线虫模式：使用形态学方法（针对跨越整个图像的细长线虫）
    if long_worm_mode:
        print("🐛 细长线虫模式已启用，使用形态学方法检测细长目标")
        return process_long_worm_morphology(
            image_path, output_dir, 
            normalize=normalize, enhance_contrast=enhance_contrast,
            percentile_clip=percentile_clip,
            save_png=save_png, save_tif=save_tif, save_overlay=save_overlay
        )
    
    # 线虫模式：调整默认参数
    if worm_mode:
        print("🐛 线虫模式已启用，优化参数用于线虫检测")
        if diameter is None:
            # 线虫直径通常较小，默认使用较小的值
            diameter = 20.0
        # 线虫模式使用更激进的默认阈值
        original_flow = flow_threshold
        original_cellprob = cellprob_threshold
        if flow_threshold == 0.4:  # 如果使用默认值，则调整为更适合线虫的值
            flow_threshold = 0.1  # 更激进的阈值
        if cellprob_threshold == 0.0:  # 如果使用默认值，则调整为更适合线虫的值
            cellprob_threshold = -2.5  # 更激进的阈值
        if not enhance_contrast:  # 线虫通常需要对比度增强
            enhance_contrast = True
        if original_flow == 0.4 or original_cellprob == 0.0:
            print(f"  线虫模式参数: diameter={diameter}, flow_threshold={flow_threshold} "
                  f"(原{original_flow}), cellprob_threshold={cellprob_threshold} (原{original_cellprob}), "
                  f"enhance_contrast={enhance_contrast}")
        else:
            print(f"  线虫模式参数: diameter={diameter}, flow_threshold={flow_threshold}, "
                  f"cellprob_threshold={cellprob_threshold}, enhance_contrast={enhance_contrast}")
    
    # 加载图像
    print("1. 加载图像...")
    image = load_image(image_path)
    
    # 预处理图像
    print("2. 预处理图像...")
    image = preprocess_image(image, normalize=normalize, 
                            enhance_contrast=enhance_contrast,
                            percentile_clip=percentile_clip)
    
    # 初始化模型
    print(f"3. 初始化 Cellpose 模型 (类型: {model_type})...")
    model = models.CellposeModel(gpu=gpu, model_type=model_type)
    
    # 运行分割
    print("4. 运行分割...")
    if diameter is None:
        print("  自动估计直径（不指定直径，基于图像内容智能检测）...")
        
        # 优先使用基于图像内容的智能估计
        diameter = estimate_diameter_from_image(image, worm_mode=worm_mode)
        
        # 如果使用内置方法，也可以尝试 cellpose 的内置估计（作为参考）
        if use_builtin_diameter:
            try:
                # 将图像转换为 0-255 范围用于估计
                img_for_est = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
                builtin_diameter = model.sz.eval(img_for_est) if hasattr(model, 'sz') else None
                if builtin_diameter is not None and builtin_diameter > 0:
                    # 如果内置方法的结果合理，可以取两者的平均值
                    if worm_mode:
                        # 线虫：如果内置估计太大，使用我们的估计
                        if builtin_diameter > 50:
                            print(f"  Cellpose内置估计: {builtin_diameter:.1f} 像素（过大，使用图像内容估计）")
                        else:
                            # 取两者的平均值
                            diameter = (diameter + builtin_diameter) / 2
                            print(f"  Cellpose内置估计: {builtin_diameter:.1f} 像素，综合估计: {diameter:.1f} 像素")
                    else:
                        # 细胞：取两者的平均值
                        diameter = (diameter + builtin_diameter) / 2
                        print(f"  Cellpose内置估计: {builtin_diameter:.1f} 像素，综合估计: {diameter:.1f} 像素")
            except Exception as e:
                print(f"  Cellpose内置估计不可用: {e}")
        
        # 确保直径在合理范围内
        h, w = image.shape
        min_diameter = 5.0
        max_diameter = min(h, w) / 5  # 最大不超过图像尺寸的1/5
        diameter = max(min_diameter, min(diameter, max_diameter))
        print(f"  最终使用直径: {diameter:.1f} 像素")
    else:
        print(f"  使用指定的直径: {diameter:.1f} 像素")
    
    # cellpose v4.0.1+ 的 eval() 只返回 3 个值
    print(f"  参数: diameter={diameter:.1f}, flow_threshold={flow_threshold}, "
          f"cellprob_threshold={cellprob_threshold}")
    
    # 尝试检测，如果失败则尝试更激进的参数
    eval_result = model.eval(
        image,
        diameter=diameter,
        channels=channels,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold
    )
    
    # 兼容不同版本的返回值
    if len(eval_result) == 4:
        masks, flows, styles, diams = eval_result
    elif len(eval_result) == 3:
        masks, flows, styles = eval_result
        diams = diameter  # 使用指定的直径值
    else:
        masks = eval_result[0]
        flows = eval_result[1] if len(eval_result) > 1 else None
        styles = eval_result[2] if len(eval_result) > 2 else None
        diams = diameter
    
    num_cells = len(np.unique(masks)) - 1  # 减去背景
    print(f"  检测到 {num_cells} 个目标")
    
    # 如果检测到0个目标，尝试更激进的参数组合
    if num_cells == 0:
        print("\n  ⚠️  未检测到目标，尝试更激进的参数组合...")
        
        # 尝试多个参数组合（针对线虫优化）
        if worm_mode:
            aggressive_params = [
                {"flow_threshold": 0.05, "cellprob_threshold": -3.5},
                {"flow_threshold": 0.08, "cellprob_threshold": -3.0},
                {"flow_threshold": 0.1, "cellprob_threshold": -2.5},
                {"flow_threshold": 0.15, "cellprob_threshold": -2.0},
            ]
            # 尝试不同的直径
            for scale in [0.5, 0.7, 1.3, 1.5]:
                new_diameter = diameter * scale
                if 5 <= new_diameter <= 200:  # 确保直径在合理范围内
                    aggressive_params.append({
                        "diameter": new_diameter, 
                        "flow_threshold": 0.1, 
                        "cellprob_threshold": -2.5
                    })
        else:
            aggressive_params = [
                {"flow_threshold": 0.1, "cellprob_threshold": -2.0},
                {"flow_threshold": 0.05, "cellprob_threshold": -3.0},
                {"flow_threshold": 0.2, "cellprob_threshold": -1.5},
            ]
            # 如果直径较大，也尝试更小的直径
            if diameter > 20:
                aggressive_params.append({"diameter": diameter * 0.7, "flow_threshold": 0.1, "cellprob_threshold": -2.0})
            if diameter < 50:
                aggressive_params.append({"diameter": diameter * 1.5, "flow_threshold": 0.1, "cellprob_threshold": -2.0})
        
        best_masks = masks
        best_num = 0
        best_params = None
        
        for i, params in enumerate(aggressive_params):
            test_diameter = params.get("diameter", diameter)
            test_flow = params.get("flow_threshold", flow_threshold)
            test_cellprob = params.get("cellprob_threshold", cellprob_threshold)
            
            print(f"  尝试组合 {i+1}/{len(aggressive_params)}: diameter={test_diameter:.1f}, "
                  f"flow_threshold={test_flow}, cellprob_threshold={test_cellprob}")
            
            try:
                test_result = model.eval(
                    image,
                    diameter=test_diameter,
                    channels=channels,
                    flow_threshold=test_flow,
                    cellprob_threshold=test_cellprob
                )
                
                if len(test_result) >= 1:
                    test_masks = test_result[0]
                    test_num = len(np.unique(test_masks)) - 1
                    print(f"    → 检测到 {test_num} 个目标")
                    
                    if test_num > best_num:
                        best_num = test_num
                        best_masks = test_masks
                        best_params = params
                        # 更新直径用于后续处理
                        if "diameter" in params:
                            diameter = test_diameter
                        flow_threshold = test_flow
                        cellprob_threshold = test_cellprob
            except Exception as e:
                print(f"    → 失败: {e}")
                continue
        
        if best_num > 0:
            print(f"\n  ✓ 找到最佳参数组合，检测到 {best_num} 个目标")
            print(f"  使用参数: diameter={diameter:.1f}, flow_threshold={flow_threshold}, "
                  f"cellprob_threshold={cellprob_threshold}")
            masks = best_masks
            num_cells = best_num
        else:
            print(f"\n  ✗ 所有参数组合都未能检测到目标")
            # 保存 flows 用于调试
            if flows is not None:
                try:
                    debug_dir = Path(output_dir) / "debug"
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    base_name = image_path.stem
                    
                    # 保存 flow 图像
                    if isinstance(flows, (list, tuple)) and len(flows) > 0:
                        flow_img = flows[0] if len(flows[0].shape) == 2 else flows[0][:, :, 0]
                        flow_normalized = ((flow_img - flow_img.min()) / (flow_img.max() - flow_img.min() + 1e-10) * 255).astype(np.uint8)
                        flow_path = debug_dir / f"{base_name}_flow.png"
                        Image.fromarray(flow_normalized).save(str(flow_path))
                        print(f"  💡 已保存 flow 图像用于调试: {flow_path}")
                    
                    # 保存预处理后的图像
                    img_normalized = ((image - image.min()) / (image.max() - image.min() + 1e-10) * 255).astype(np.uint8)
                    preprocessed_path = debug_dir / f"{base_name}_preprocessed.png"
                    Image.fromarray(img_normalized).save(str(preprocessed_path))
                    print(f"  💡 已保存预处理图像用于调试: {preprocessed_path}")
                except Exception as e:
                    print(f"  ⚠️  保存调试图像失败: {e}")
    
    # 如果检测到 0 个目标，提供调试建议
    if num_cells == 0:
        print("\n  ⚠️  警告: 未检测到目标，建议尝试以下方法:")
        if worm_mode:
            print("    线虫模式建议:")
            print("    1. 尝试更小的直径: --diameter 15 或 --diameter 10")
            print("    2. 进一步降低流阈值: --flow_threshold 0.1")
            print("    3. 进一步降低概率阈值: --cellprob_threshold -3.0")
            print("    4. 调整对比度增强范围: --percentile_clip 0.5 99.5")
        else:
            print("    1. 调整直径: --diameter <值> (尝试 10-100 之间的值)")
            print("    2. 降低流阈值: --flow_threshold 0.2 (默认 0.4)")
            print("    3. 降低细胞概率阈值: --cellprob_threshold -2.0 (默认 0.0)")
            print("    4. 启用对比度增强: --enhance_contrast")
            print("    5. 尝试不同的模型类型: --model_type nuclei")
            print("    6. 如果是线虫，使用: --worm_mode")
        print("    7. 检查图像是否需要预处理或调整")
    
    # 保存结果
    print("5. 保存结果...")
    base_name = image_path.stem
    saved_files = save_results(
        masks, image, output_dir, base_name,
        save_png=save_png, save_tif=save_tif, save_overlay=save_overlay
    )
    
    print(f"\n✓ 处理完成: {image_path.name}")
    return masks, saved_files


def process_directory(input_dir: Union[str, Path],
                     output_dir: Union[str, Path],
                     extensions: list = ['.tif', '.tiff', '.png', '.jpg', '.jpeg'],
                     **kwargs):
    """
    批量处理目录中的所有图像
    
    参数:
        input_dir: 输入目录
        output_dir: 输出目录
        extensions: 支持的文件扩展名列表
        **kwargs: 传递给 process_image 的其他参数
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    # 查找所有图像文件
    image_files = []
    for ext in extensions:
        image_files.extend(input_dir.glob(f"*{ext}"))
        image_files.extend(input_dir.glob(f"*{ext.upper()}"))
    
    if len(image_files) == 0:
        print(f"在 {input_dir} 中未找到图像文件")
        return
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    results = []
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}]")
        try:
            masks, saved_files = process_image(image_path, output_dir, **kwargs)
            results.append({
                'input': image_path,
                'masks': masks,
                'output_files': saved_files,
                'status': 'success'
            })
        except Exception as e:
            print(f"✗ 处理失败: {e}")
            results.append({
                'input': image_path,
                'status': 'failed',
                'error': str(e)
            })
            import traceback
            traceback.print_exc()
    
    # 打印总结
    print(f"\n{'='*60}")
    print(f"处理完成!")
    print(f"  成功: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"  失败: {sum(1 for r in results if r['status'] == 'failed')}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='使用 Cellpose 进行细胞分割',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理单个图像
  python process_images.py --input image.tif --output_dir ./output
  
  # 批量处理目录
  python process_images.py --input_dir ./input --output_dir ./output
  
  # 指定细胞直径和模型类型
  python process_images.py --input image.tif --diameter 30 --model_type cyto
  
  # 线虫模式（针对线虫优化参数）
  python process_images.py --input worm_image.jpg --output_dir ./output --worm_mode
  
  # 细长线虫模式（针对跨越整个图像的细长线虫，使用形态学方法）
  python process_images.py --input long_worm_image.jpg --output_dir ./output --long_worm_mode
  
  # 线虫模式 + 自定义直径和阈值
  python process_images.py --input worm_image.jpg --output_dir ./output --worm_mode --diameter 15 --flow_threshold 0.1 --cellprob_threshold -2.0
        """
    )
    
    # 输入选项
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--input', type=str, help='输入图像文件路径')
    input_group.add_argument('--input_dir', type=str, help='输入图像目录路径')
    
    # 输出选项
    parser.add_argument('--output_dir', type=str, 
                       default='/root/autodl-tmp/cellpose_work/output',
                       help='输出目录路径 (默认: ./output)')
    
    # 模型参数
    parser.add_argument('--model_type', type=str, default='cyto',
                       choices=['cyto', 'nuclei'],
                       help='模型类型: cyto (细胞质) 或 nuclei (细胞核) (默认: cyto)')
    parser.add_argument('--diameter', type=float, default=None,
                       help='目标直径（像素），None 表示基于图像内容自动智能估计 (默认: None，推荐)')
    parser.add_argument('--channels', type=int, nargs=2, default=[0, 0],
                       help='通道设置 [channel1, channel2]，[0,0] 表示灰度 (默认: [0, 0])')
    parser.add_argument('--flow_threshold', type=float, default=0.4,
                       help='流阈值 (默认: 0.4)')
    parser.add_argument('--cellprob_threshold', type=float, default=0.0,
                       help='细胞概率阈值 (默认: 0.0，可尝试 -2.0 以检测更多细胞)')
    
    # 图像预处理选项
    parser.add_argument('--normalize', action='store_true', default=True,
                       help='归一化图像到 0-1 范围 (默认: True)')
    parser.add_argument('--no-normalize', dest='normalize', action='store_false',
                       help='不归一化图像')
    parser.add_argument('--enhance_contrast', action='store_true', default=False,
                       help='增强图像对比度（使用百分位数裁剪） (默认: False)')
    parser.add_argument('--percentile_clip', type=float, nargs=2, default=[1, 99],
                       help='对比度增强的百分位数范围 (默认: [1, 99])')
    parser.add_argument('--use_builtin_diameter', action='store_true', default=True,
                       help='使用内置方法估计细胞直径 (默认: True)')
    parser.add_argument('--no-builtin-diameter', dest='use_builtin_diameter', action='store_false',
                       help='不使用内置方法估计直径')
    parser.add_argument('--worm_mode', action='store_true', default=False,
                       help='线虫模式：针对线虫优化参数（更小的直径、更低的阈值、自动对比度增强）')
    parser.add_argument('--long_worm_mode', action='store_true', default=False,
                       help='细长线虫模式：针对跨越整个图像的细长线虫，使用形态学方法（不依赖Cellpose）')
    
    # 其他选项
    parser.add_argument('--gpu', action='store_true', default=True,
                       help='使用 GPU (默认: True)')
    parser.add_argument('--no-gpu', dest='gpu', action='store_false',
                       help='不使用 GPU')
    parser.add_argument('--save_png', action='store_true', default=True,
                       help='保存 PNG 格式的掩码 (默认: True)')
    parser.add_argument('--no-png', dest='save_png', action='store_false',
                       help='不保存 PNG 格式')
    parser.add_argument('--save_tif', action='store_true', default=True,
                       help='保存 TIF 格式的掩码 (默认: True)')
    parser.add_argument('--no-tif', dest='save_tif', action='store_false',
                       help='不保存 TIF 格式')
    parser.add_argument('--save_overlay', action='store_true', default=True,
                       help='保存叠加可视化图像 (默认: True)')
    parser.add_argument('--no-overlay', dest='save_overlay', action='store_false',
                       help='不保存叠加图像')
    
    args = parser.parse_args()
    
    # 检查 cellpose 是否安装
    if not CELLPOSE_AVAILABLE:
        print("错误: cellpose 未安装")
        print("请先安装: pip install cellpose")
        return 1
    
    # 处理图像
    try:
        if args.input:
            # 处理单个文件
            process_image(
                args.input,
                args.output_dir,
                model_type=args.model_type,
                channels=args.channels,
                diameter=args.diameter,
                flow_threshold=args.flow_threshold,
                cellprob_threshold=args.cellprob_threshold,
                gpu=args.gpu,
                save_png=args.save_png,
                save_tif=args.save_tif,
                save_overlay=args.save_overlay,
                normalize=args.normalize,
                enhance_contrast=args.enhance_contrast,
                percentile_clip=tuple(args.percentile_clip),
                use_builtin_diameter=args.use_builtin_diameter,
                worm_mode=args.worm_mode,
                long_worm_mode=args.long_worm_mode
            )
        else:
            # 批量处理目录
            process_directory(
                args.input_dir,
                args.output_dir,
                model_type=args.model_type,
                channels=args.channels,
                diameter=args.diameter,
                flow_threshold=args.flow_threshold,
                cellprob_threshold=args.cellprob_threshold,
                gpu=args.gpu,
                save_png=args.save_png,
                save_tif=args.save_tif,
                save_overlay=args.save_overlay,
                normalize=args.normalize,
                enhance_contrast=args.enhance_contrast,
                percentile_clip=tuple(args.percentile_clip),
                use_builtin_diameter=args.use_builtin_diameter,
                worm_mode=args.worm_mode,
                long_worm_mode=args.long_worm_mode
            )
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())