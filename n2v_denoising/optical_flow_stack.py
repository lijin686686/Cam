#!/usr/bin/env python3
"""
光流堆栈算法
输入视频、图片序列或TIF文件，计算光流对齐后取平均
"""

import cv2
import numpy as np
import argparse
import os
from pathlib import Path
from tqdm import tqdm
import tifffile
from typing import List, Union, Tuple


def load_images_from_video(video_path: str) -> List[np.ndarray]:
    """从视频文件加载所有帧"""
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # 转换为灰度图
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(frame)
    
    cap.release()
    return frames


def load_images_from_directory(directory: str, extensions: List[str] = None) -> List[np.ndarray]:
    """从目录加载图片序列"""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff']
    
    directory = Path(directory)
    image_files = []
    for ext in extensions:
        image_files.extend(directory.glob(f'*{ext}'))
        image_files.extend(directory.glob(f'*{ext.upper()}'))
    
    image_files = sorted(image_files)
    
    if len(image_files) == 0:
        raise ValueError(f"在目录 {directory} 中未找到图片文件")
    
    images = []
    for img_path in image_files:
        if img_path.suffix.lower() in ['.tif', '.tiff']:
            img = tifffile.imread(str(img_path))
        else:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            print(f"警告: 无法读取 {img_path}")
            continue
        
        images.append(img)
    
    return images


def load_tif_stack(tif_path: str) -> List[np.ndarray]:
    """加载TIF堆栈文件（可能是多页TIF）"""
    tif_data = tifffile.imread(tif_path)
    
    if tif_data.ndim == 2:
        # 单张图片
        return [tif_data]
    elif tif_data.ndim == 3:
        # 堆栈 (frames, height, width) 或 (height, width, channels)
        if tif_data.shape[2] <= 4:  # 可能是RGB/RGBA
            return [tif_data]
        else:
            # 堆栈形式
            return [tif_data[i] for i in range(tif_data.shape[0])]
    else:
        raise ValueError(f"不支持的TIF维度: {tif_data.ndim}")


def calculate_optical_flow(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """
    计算两帧之间的光流
    返回: (height, width, 2) 的位移场，[y, x] 方向
    """
    # 使用Farneback光流算法
    flow = cv2.calcOpticalFlowFarneback(
        prev, curr,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )
    return flow


def align_image(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """
    使用光流对齐图像
    flow: (height, width, 2) 位移场
    """
    h, w = img.shape[:2]
    
    # 创建坐标网格
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    
    # 应用位移
    x_new = x + flow[:, :, 0]
    y_new = y + flow[:, :, 1]
    
    # 使用双线性插值重映射
    aligned = cv2.remap(img, x_new, y_new, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    
    return aligned


def accumulate_flow_forward(flows: List[np.ndarray]) -> List[np.ndarray]:
    """
    向前累积光流，计算每帧相对于第一帧的位移
    flows[i] 是从第i帧到第i+1帧的位移
    """
    if len(flows) == 0:
        return []
    
    accumulated_flows = [np.zeros_like(flows[0])]  # 第一帧无位移
    
    for i in range(len(flows)):
        # 累积位移：当前位移 + 前一帧的累积位移（需要重映射）
        prev_flow = accumulated_flows[-1]
        curr_flow = flows[i]
        
        # 计算累积位移
        h, w = prev_flow.shape[:2]
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        
        # 应用前一帧的位移
        x_mapped = x + prev_flow[:, :, 0]
        y_mapped = y + prev_flow[:, :, 1]
        
        # 在当前位移场上采样前一帧的位移
        prev_flow_mapped_x = cv2.remap(prev_flow[:, :, 0], x_mapped, y_mapped, 
                                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        prev_flow_mapped_y = cv2.remap(prev_flow[:, :, 1], x_mapped, y_mapped, 
                                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        
        # 累积位移
        accumulated_flow = np.zeros_like(curr_flow)
        accumulated_flow[:, :, 0] = prev_flow_mapped_x + curr_flow[:, :, 0]
        accumulated_flow[:, :, 1] = prev_flow_mapped_y + curr_flow[:, :, 1]
        
        accumulated_flows.append(accumulated_flow)
    
    return accumulated_flows


def accumulate_flow_backward(flows: List[np.ndarray]) -> List[np.ndarray]:
    """
    向后累积光流，计算每帧相对于最后一帧的位移
    flows[i] 是从第i帧到第i+1帧的位移，需要反向
    """
    if len(flows) == 0:
        return []
    
    # 反转光流方向
    reversed_flows = []
    for flow in reversed(flows):
        reversed_flow = np.zeros_like(flow)
        reversed_flow[:, :, 0] = -flow[:, :, 0]
        reversed_flow[:, :, 1] = -flow[:, :, 1]
        reversed_flows.append(reversed_flow)
    
    # 向前累积（相对于最后一帧）
    backward_accumulated = accumulate_flow_forward(reversed_flows)
    
    # 反转结果顺序
    return list(reversed(backward_accumulated))


def optical_flow_stack(images: List[np.ndarray], reference_idx: int = 0, frames_per_stack: int = None) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
    """
    光流堆栈算法主函数
    
    参数:
        images: 图像列表
        reference_idx: 参考帧索引（默认第一帧）
        frames_per_stack: 每多少帧合并为一个堆栈（None表示全部合并）
    
    返回:
        stacked_images: 对齐后的堆叠图像列表（3D数组，shape为[frames, height, width]）
        aligned_images_groups: 对齐后的图像组列表
    """
    if len(images) == 0:
        raise ValueError("图像列表为空")
    
    if len(images) == 1:
        # 单帧情况，返回2D数组的堆叠形式（保持一致性）
        single_frame = images[0].copy()
        return [np.expand_dims(single_frame, axis=0)], [[single_frame.copy()]]
    
    # 如果没有指定frames_per_stack，处理所有图像
    if frames_per_stack is None or frames_per_stack <= 0:
        frames_per_stack = len(images)
    
    # 将图像分组
    image_groups = []
    for i in range(0, len(images), frames_per_stack):
        group = images[i:i + frames_per_stack]
        image_groups.append(group)
    
    print(f"处理 {len(images)} 帧图像，分为 {len(image_groups)} 组（每组最多 {frames_per_stack} 帧）...")
    
    stacked_images = []
    aligned_images_groups = []
    
    # 对每组图像分别处理
    for group_idx, group_images in enumerate(image_groups):
        print(f"\n处理第 {group_idx + 1}/{len(image_groups)} 组（{len(group_images)} 帧）...")
        
        if len(group_images) == 1:
            # 单帧情况，返回2D数组的堆叠形式
            single_frame = group_images[0].copy()
            stacked_images.append(np.expand_dims(single_frame, axis=0))
            aligned_images_groups.append([single_frame.copy()])
            continue
        
        # 确定该组的参考帧索引（相对于组内）
        # 计算全局参考帧在当前组中的位置
        global_start_idx = group_idx * frames_per_stack
        global_end_idx = min(global_start_idx + frames_per_stack, len(images))
        
        if global_start_idx <= reference_idx < global_end_idx:
            # 参考帧在当前组内
            group_reference_idx = reference_idx - global_start_idx
        else:
            # 参考帧不在当前组内，使用组内第一帧作为参考
            group_reference_idx = 0
        
        # 确保所有图像尺寸一致
        ref_shape = group_images[group_reference_idx].shape
        for i, img in enumerate(group_images):
            if img.shape != ref_shape:
                group_images[i] = cv2.resize(img, (ref_shape[1], ref_shape[0]))
        
        # 计算所有相邻帧之间的光流
        print("  计算光流...")
        flows = []
        for i in range(len(group_images) - 1):
            flow = calculate_optical_flow(group_images[i], group_images[i+1])
            flows.append(flow)
        
        # 计算每帧相对于参考帧的累积位移
        print("  计算累积位移...")
        if group_reference_idx == 0:
            accumulated_flows = accumulate_flow_forward(flows)
        else:
            forward_flows = flows[group_reference_idx:]
            forward_accumulated = accumulate_flow_forward(forward_flows)
            
            backward_flows = flows[:group_reference_idx]
            backward_accumulated = accumulate_flow_backward(backward_flows)
            
            accumulated_flows = backward_accumulated + [np.zeros_like(flows[0])] + forward_accumulated[1:]
        
        # 对齐所有图像
        print("  对齐图像...")
        aligned_images = []
        for i, img in enumerate(group_images):
            if i == group_reference_idx:
                aligned_images.append(img.copy())
            else:
                flow = accumulated_flows[i]
                aligned = align_image(img, flow)
                aligned_images.append(aligned)
        
        # 直接堆叠图像（不取平均）
        print("  堆叠图像...")
        stacked_image = np.stack(aligned_images, axis=0)  # shape: [frames, height, width]
        
        stacked_images.append(stacked_image)
        aligned_images_groups.append(aligned_images)
    
    return stacked_images, aligned_images_groups


def main():
    parser = argparse.ArgumentParser(description='光流堆栈算法 - 对齐图像并取平均')
    parser.add_argument('input', type=str, help='输入：视频文件、图片目录或TIF文件')
    parser.add_argument('-o', '--output', type=str, default='stacked_result.tif', 
                       help='输出文件路径（默认: stacked_result.tif）')
    parser.add_argument('--output-aligned', type=str, default=None,
                       help='输出对齐后的图像目录（可选）')
    parser.add_argument('--reference', type=int, default=0,
                       help='参考帧索引（默认: 0，即第一帧）')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='最多使用前多少张图像（默认: None，即使用所有图像）')
    parser.add_argument('--frames-per-stack', type=int, default=None,
                       help='每多少帧合并为一个堆栈图像（默认: None，即全部合并）')
    parser.add_argument('--output-jpg', type=str, default=None,
                       help='输出JPG可视化文件路径（可选，会自动归一化到0-255）')
    parser.add_argument('--jpg-method', type=str, default='max', choices=['max', 'sum', 'min'],
                       help='JPG合成方式：max=最大值投影, sum=求和, min=最小值投影（默认: max）')
    parser.add_argument('--save-intermediate', action='store_true',
                       help='保存中间结果（光流可视化等）')
    
    args = parser.parse_args()
    
    # 加载图像
    print(f"加载输入: {args.input}")
    input_path = Path(args.input)
    
    if input_path.is_file():
        suffix = input_path.suffix.lower()
        # 尝试作为视频文件读取
        video_formats = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v', '.webm']
        if suffix in video_formats:
            try:
                images = load_images_from_video(str(input_path))
            except Exception as e:
                raise ValueError(f"无法读取视频文件 {input_path}: {e}")
        elif suffix in ['.tif', '.tiff']:
            images = load_tif_stack(str(input_path))
        else:
            # 尝试作为单个图片文件读取
            img = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                # 如果cv2无法读取，尝试用tifffile（可能是其他格式的TIF）
                try:
                    img = tifffile.imread(str(input_path))
                    if img is not None:
                        images = [img] if img.ndim == 2 else [img[i] for i in range(img.shape[0])]
                    else:
                        raise ValueError(f"无法读取文件: {input_path} (尝试了图片和TIF格式)")
                except:
                    raise ValueError(f"无法读取文件: {input_path} (尝试了图片和TIF格式)")
            else:
                images = [img]
    elif input_path.is_dir():
        images = load_images_from_directory(str(input_path))
    else:
        raise ValueError(f"输入路径不存在: {input_path}")
    
    if len(images) == 0:
        raise ValueError("未加载到任何图像")
    
    print(f"成功加载 {len(images)} 帧图像")
    print(f"图像尺寸: {images[0].shape}")
    
    # 限制使用的图像数量
    if args.max_frames is not None and args.max_frames > 0:
        original_count = len(images)
        images = images[:args.max_frames]
        print(f"限制使用前 {len(images)} 帧（共 {original_count} 帧）")
    
    # 执行光流堆栈
    stacked_images, aligned_images_groups = optical_flow_stack(
        images, 
        reference_idx=args.reference,
        frames_per_stack=args.frames_per_stack
    )
    
    # 保存结果
    output_path = Path(args.output)
    
    if len(stacked_images) == 1:
        # 只有一个堆栈结果，直接保存（3D数组）
        print(f"保存结果到: {args.output}")
        stacked_array = stacked_images[0]  # shape: [frames, height, width]
        if output_path.suffix.lower() in ['.tif', '.tiff']:
            tifffile.imwrite(str(output_path), stacked_array)
            print(f"已保存为TIF堆栈，包含 {stacked_array.shape[0]} 帧")
        else:
            # 非TIF格式，保存为多个文件
            output_stem = output_path.stem
            output_suffix = output_path.suffix
            output_parent = output_path.parent
            for i in range(stacked_array.shape[0]):
                output_file = output_parent / f"{output_stem}_frame{i:04d}{output_suffix}"
                cv2.imwrite(str(output_file), stacked_array[i])
            print(f"已保存 {stacked_array.shape[0]} 个文件到 {output_parent}")
    else:
        # 多个堆栈结果，保存为TIF堆栈或分别保存
        print(f"保存 {len(stacked_images)} 个堆栈结果...")
        if output_path.suffix.lower() in ['.tif', '.tiff']:
            # 将所有堆栈合并为一个4D数组 [groups, frames_per_group, height, width]
            # 或者展平为3D数组 [total_frames, height, width]
            all_frames = []
            for stacked_img in stacked_images:
                for frame_idx in range(stacked_img.shape[0]):
                    all_frames.append(stacked_img[frame_idx])
            stack_array = np.stack(all_frames, axis=0)
            tifffile.imwrite(str(output_path), stack_array)
            print(f"已保存为TIF堆栈，包含 {stack_array.shape[0]} 帧")
        else:
            # 分别保存，文件名添加索引
            output_stem = output_path.stem
            output_suffix = output_path.suffix
            output_parent = output_path.parent
            frame_idx = 0
            for group_idx, stacked_img in enumerate(stacked_images):
                for i in range(stacked_img.shape[0]):
                    output_file = output_parent / f"{output_stem}_group{group_idx:02d}_frame{i:04d}{output_suffix}"
                    cv2.imwrite(str(output_file), stacked_img[i])
                    frame_idx += 1
            print(f"已保存 {frame_idx} 个文件到 {output_parent}")
    
    # 保存对齐后的图像（如果指定）
    if args.output_aligned:
        aligned_dir = Path(args.output_aligned)
        aligned_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"保存对齐后的图像到: {aligned_dir}")
        global_idx = 0
        for group_idx, aligned_group in enumerate(aligned_images_groups):
            for local_idx, aligned_img in enumerate(aligned_group):
                aligned_path = aligned_dir / f"aligned_group{group_idx:02d}_frame{local_idx:04d}.tif"
                tifffile.imwrite(str(aligned_path), aligned_img)
                global_idx += 1
    
    # 保存JPG可视化（如果指定）
    if args.output_jpg:
        print(f"保存JPG可视化到: {args.output_jpg}")
        jpg_path = Path(args.output_jpg)
        
        # 根据合成方式选择函数
        if args.jpg_method == 'max':
            merge_func = np.max
            method_name = '最大值投影'
        elif args.jpg_method == 'sum':
            merge_func = np.sum
            method_name = '求和'
        elif args.jpg_method == 'min':
            merge_func = np.min
            method_name = '最小值投影'
        else:
            merge_func = np.max
            method_name = '最大值投影'
        
        if len(stacked_images) == 1:
            # 单个堆栈（3D数组），使用指定方式合成一张图像
            stacked_array = stacked_images[0]  # shape: [frames, height, width]
            img = merge_func(stacked_array, axis=0)
            # 归一化到0-255
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img_normalized = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
            else:
                img_normalized = img.astype(np.uint8)
            
            cv2.imwrite(str(jpg_path), img_normalized)
            print(f"已保存JPG可视化（{stacked_array.shape[0]} 帧的{method_name}）")
        else:
            # 多个堆栈，每个堆栈使用指定方式合成一张图像
            jpg_stem = jpg_path.stem
            jpg_parent = jpg_path.parent
            for group_idx, stacked_img in enumerate(stacked_images):
                # 使用指定方式合成
                img = merge_func(stacked_img, axis=0)
                # 归一化到0-255
                img_min, img_max = img.min(), img.max()
                if img_max > img_min:
                    img_normalized = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                else:
                    img_normalized = img.astype(np.uint8)
                
                jpg_file = jpg_parent / f"{jpg_stem}_group{group_idx:02d}.jpg"
                cv2.imwrite(str(jpg_file), img_normalized)
            print(f"已保存 {len(stacked_images)} 个JPG文件到 {jpg_parent}（每组{method_name}）")
    
    print("完成！")


if __name__ == '__main__':
    main()

