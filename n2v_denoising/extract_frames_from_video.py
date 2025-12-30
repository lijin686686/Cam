#!/usr/bin/env python3
"""
从视频文件中提取固定数量的帧，并合成为TIF文件用于N2V训练
支持两种提取模式：
- uniform: 均匀提取（默认）
- continuous: 连续提取（从指定起始帧开始连续提取）
使用imageio库，对WMV等格式支持更好
"""

import imageio
import numpy as np
import tifffile
import argparse
import os
from pathlib import Path

# 尝试导入FFMPEG插件（如果已安装）
try:
    import imageio_ffmpeg
    FFMPEG_AVAILABLE = True
except ImportError:
    FFMPEG_AVAILABLE = False


def extract_frames_from_video(video_path, output_path, num_frames=100, mode='uniform', start_frame=0):
    """
    从视频中提取指定数量的帧，并保存为TIF文件
    
    参数:
        video_path: 输入视频文件路径
        output_path: 输出TIF文件路径
        num_frames: 要提取的帧数量，默认100帧
        mode: 提取模式，'uniform'为均匀提取，'continuous'为连续提取，默认'uniform'
        start_frame: 连续提取模式的起始帧索引，默认0
    """
    print(f"正在打开视频文件: {video_path}")
    
    reader = None
    try:
        # 尝试使用imageio的FFMPEG后端读取视频
        # 首先尝试使用FFMPEG插件
        try:
            reader = imageio.get_reader(video_path, format='ffmpeg')
        except:
            # 如果指定格式失败，尝试自动检测
            reader = imageio.get_reader(video_path)
        
        # 获取视频信息
        meta = reader.get_meta_data()
        
        # 尝试获取总帧数
        try:
            total_frames = reader.count_frames()
        except:
            # 如果无法直接获取帧数，尝试从元数据或通过读取估算
            if 'fps' in meta and 'duration' in meta:
                total_frames = int(meta['fps'] * meta['duration'])
            else:
                # 如果无法确定，先读取所有帧来计数（效率较低但可行）
                print("  警告: 无法直接获取总帧数，将尝试读取所有帧...")
                total_frames = None
        
        print(f"视频信息:")
        if total_frames:
            print(f"  - 总帧数: {total_frames}")
        print(f"  - 提取模式: {mode}")
        print(f"  - 目标提取帧数: {num_frames}")
        if mode == 'continuous':
            print(f"  - 起始帧索引: {start_frame}")
        if 'fps' in meta:
            print(f"  - FPS: {meta['fps']:.2f}")
        if 'duration' in meta:
            print(f"  - 时长: {meta['duration']:.2f} 秒")
        
        frames = []
        print("\n开始提取帧...")
        
        # 如果无法获取总帧数，使用迭代方式提取
        if total_frames is None:
            # 读取所有帧并均匀采样
            all_frames = []
            frame_count = 0
            try:
                for frame in reader:
                    all_frames.append(frame)
                    frame_count += 1
                    if frame_count % 100 == 0:
                        print(f"  已读取 {frame_count} 帧...")
            except Exception as e:
                print(f"  读取过程中出错: {e}")
            
            total_frames = len(all_frames)
            print(f"  实际总帧数: {total_frames}")
            
            # 根据模式计算帧索引
            if mode == 'continuous':
                # 连续提取模式
                if start_frame < 0:
                    raise ValueError(f"起始帧索引不能为负数: {start_frame}")
                if start_frame >= total_frames:
                    raise ValueError(f"起始帧索引 {start_frame} 超出视频总帧数 {total_frames}")
                end_frame = min(start_frame + num_frames, total_frames)
                frame_indices = list(range(start_frame, end_frame))
                if len(frame_indices) < num_frames:
                    print(f"  警告: 从帧 {start_frame} 开始只能提取 {len(frame_indices)} 帧，少于请求的 {num_frames} 帧")
            else:
                # 均匀提取模式
                if total_frames <= num_frames:
                    frame_interval = 1
                    num_frames = total_frames
                    frame_indices = list(range(total_frames))
                else:
                    frame_interval = total_frames // num_frames
                    frame_indices = [int(i * frame_interval) for i in range(num_frames) if int(i * frame_interval) < total_frames]
            
            # 从已读取的帧中提取
            for i, frame_idx in enumerate(frame_indices):
                if frame_idx < len(all_frames):
                    frame = all_frames[frame_idx]
                    # 转换为灰度图
                    if len(frame.shape) == 3:
                        if frame.shape[2] == 3:  # RGB
                            gray_frame = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                        elif frame.shape[2] == 4:  # RGBA
                            gray_frame = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                        else:
                            gray_frame = frame[:,:,0]
                    else:
                        gray_frame = frame
                    frames.append(gray_frame)
                    
                    if (i + 1) % 10 == 0 or i == 0:
                        print(f"  已提取 {len(frames)}/{len(frame_indices)} 帧 (帧索引: {frame_idx})")
        else:
            # 根据模式计算要提取的帧索引列表
            if mode == 'continuous':
                # 连续提取模式
                if start_frame < 0:
                    raise ValueError(f"起始帧索引不能为负数: {start_frame}")
                if start_frame >= total_frames:
                    raise ValueError(f"起始帧索引 {start_frame} 超出视频总帧数 {total_frames}")
                end_frame = min(start_frame + num_frames, total_frames)
                frame_indices = list(range(start_frame, end_frame))
                if len(frame_indices) < num_frames:
                    print(f"  警告: 从帧 {start_frame} 开始只能提取 {len(frame_indices)} 帧，少于请求的 {num_frames} 帧")
                print(f"  - 将提取从帧 {start_frame} 开始的连续 {len(frame_indices)} 帧 (帧索引: {start_frame} 到 {end_frame-1})")
            else:
                # 均匀提取模式
                if total_frames <= num_frames:
                    frame_interval = 1
                    num_frames = total_frames
                    print(f"  - 视频帧数少于目标数量，将提取所有 {num_frames} 帧")
                else:
                    frame_interval = total_frames // num_frames
                    print(f"  - 帧间隔: {frame_interval} 帧")
                
                frame_indices = []
                for i in range(num_frames):
                    frame_idx = int(i * frame_interval)
                    if frame_idx < total_frames:
                        frame_indices.append(frame_idx)
                
                print(f"  - 将提取 {len(frame_indices)} 帧")
            
            # 提取帧 - 兼容不同版本的imageio API
            # 首先尝试使用随机访问API（更高效）
            use_random_access = True
            try:
                # 测试是否支持随机访问
                test_frame = reader.get_data(0)
                use_random_access = True
            except (AttributeError, TypeError, IndexError):
                # 如果不支持随机访问，使用迭代方式
                use_random_access = False
                print("  注意: 使用迭代方式读取帧（可能较慢）")
                # 重新创建reader用于迭代
                reader.close()
                try:
                    reader = imageio.get_reader(video_path, format='ffmpeg')
                except:
                    reader = imageio.get_reader(video_path)
            
            if use_random_access:
                # 使用随机访问方式提取帧
                for i, frame_idx in enumerate(frame_indices):
                    try:
                        frame = reader.get_data(frame_idx)
                        # 转换为灰度图（如果是彩色）
                        if len(frame.shape) == 3:
                            if frame.shape[2] == 3:  # RGB
                                gray_frame = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                            elif frame.shape[2] == 4:  # RGBA
                                gray_frame = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                            else:
                                gray_frame = frame[:,:,0]
                        else:
                            gray_frame = frame
                        
                        frames.append(gray_frame)
                        
                        if (i + 1) % 10 == 0 or i == 0:
                            print(f"  已提取 {len(frames)}/{len(frame_indices)} 帧 (帧索引: {frame_idx})")
                    except Exception as e:
                        print(f"  警告: 无法提取帧 {frame_idx}: {e}")
                        continue
            else:
                # 使用迭代方式提取帧
                current_idx = 0
                target_idx_idx = 0
                try:
                    for frame in reader:
                        if target_idx_idx < len(frame_indices) and current_idx == frame_indices[target_idx_idx]:
                            # 转换为灰度图（如果是彩色）
                            if len(frame.shape) == 3:
                                if frame.shape[2] == 3:  # RGB
                                    gray_frame = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                                elif frame.shape[2] == 4:  # RGBA
                                    gray_frame = np.dot(frame[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                                else:
                                    gray_frame = frame[:,:,0]
                            else:
                                gray_frame = frame
                            
                            frames.append(gray_frame)
                            target_idx_idx += 1
                            
                            if len(frames) % 10 == 0 or len(frames) == 1:
                                print(f"  已提取 {len(frames)}/{len(frame_indices)} 帧 (帧索引: {current_idx})")
                            
                            if target_idx_idx >= len(frame_indices):
                                break
                        
                        current_idx += 1
                        
                        if current_idx > frame_indices[-1]:
                            break
                except Exception as e:
                    print(f"  警告: 迭代读取帧时出错: {e}")
                    # 如果迭代失败，尝试继续使用已提取的帧
        
    except Exception as e:
        error_msg = str(e)
        print(f"使用imageio读取失败: {error_msg}")
        
        # 检查是否是缺少FFMPEG后端的问题
        if 'backend' in error_msg.lower() or 'ffmpeg' in error_msg.lower():
            print("\n提示: 需要安装FFMPEG后端才能读取WMV等视频格式")
            print("请运行以下命令安装:")
            print("  pip install imageio[ffmpeg]")
            print("或者:")
            print("  pip install imageio-ffmpeg")
            print("\n尝试使用OpenCV作为备选方案...")
        else:
            print("尝试使用OpenCV作为备选方案...")
        
        # 回退到OpenCV方法
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "无法使用imageio读取视频，且OpenCV未安装。\n"
                "请安装以下任一选项:\n"
                "  1. pip install imageio[ffmpeg]  (推荐，用于imageio)\n"
                "  2. pip install opencv-python    (备选方案)"
            )
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"视频总帧数: {total_frames}")
        
        # 根据模式计算帧索引
        if mode == 'continuous':
            # 连续提取模式
            if start_frame < 0:
                raise ValueError(f"起始帧索引不能为负数: {start_frame}")
            if start_frame >= total_frames:
                raise ValueError(f"起始帧索引 {start_frame} 超出视频总帧数 {total_frames}")
            end_frame = min(start_frame + num_frames, total_frames)
            frame_indices = list(range(start_frame, end_frame))
            if len(frame_indices) < num_frames:
                print(f"  警告: 从帧 {start_frame} 开始只能提取 {len(frame_indices)} 帧，少于请求的 {num_frames} 帧")
            print(f"  - 将提取从帧 {start_frame} 开始的连续 {len(frame_indices)} 帧")
        else:
            # 均匀提取模式
            if total_frames <= num_frames:
                frame_interval = 1
                num_frames = total_frames
            else:
                frame_interval = total_frames // num_frames
            frame_indices = [int(i * frame_interval) for i in range(num_frames) if int(i * frame_interval) < total_frames]
        
        frames = []
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                if len(frame.shape) == 3:
                    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray_frame = frame
                frames.append(gray_frame)
                if (i + 1) % 10 == 0:
                    print(f"  已提取 {len(frames)}/{len(frame_indices)} 帧")
        
        cap.release()
    finally:
        # 确保reader被正确关闭
        if reader is not None:
            try:
                reader.close()
            except:
                pass
    
    if len(frames) == 0:
        raise ValueError("未能提取任何帧，请检查视频文件")
    
    print(f"\n共提取 {len(frames)} 帧")
    
    # 将所有帧堆叠成3D数组 (depth, height, width)
    frames_array = np.stack(frames, axis=0)
    
    print(f"合成数组形状: {frames_array.shape} (深度, 高度, 宽度)")
    
    # 确保数据类型为uint16或uint8（根据数据范围）
    max_val = frames_array.max()
    if max_val <= 255:
        frames_array = frames_array.astype(np.uint8)
        print("数据类型: uint8")
    elif max_val <= 65535:
        frames_array = frames_array.astype(np.uint16)
        print("数据类型: uint16")
    else:
        # 如果值太大，归一化到uint16范围
        frames_array = (frames_array / frames_array.max() * 65535).astype(np.uint16)
        print("数据类型: uint16 (已归一化)")
    
    # 保存为TIF文件
    print(f"\n正在保存TIF文件到: {output_path}")
    # 尝试使用LZW压缩，如果失败则使用无压缩
    try:
        tifffile.imwrite(output_path, frames_array, compression='lzw')
    except (KeyError, AttributeError) as e:
        if 'imagecodecs' in str(e) or 'lzw' in str(e).lower():
            print("  注意: LZW压缩需要imagecodecs包，使用无压缩保存")
            tifffile.imwrite(output_path, frames_array, compression=None)
        else:
            raise
    
    print(f"✓ 成功保存 {len(frames)} 帧到 {output_path}")
    print(f"  文件大小: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
    
    return frames_array


def main():
    parser = argparse.ArgumentParser(
        description='从视频中提取固定数量的帧并合成为TIF文件'
    )
    parser.add_argument(
        '--video_path',
        type=str,
        default='/root/autodl-tmp/videos/2025-12-02_20-17-26_592.wmv',
        help='输入视频文件路径'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='/root/autodl-tmp/n2v_denoising/data/training_data.tif',
        help='输出TIF文件路径'
    )
    parser.add_argument(
        '--num_frames',
        type=int,
        default=100,
        help='要提取的帧数量，默认100帧'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['uniform', 'continuous'],
        default='uniform',
        help='提取模式：uniform（均匀提取）或continuous（连续提取），默认uniform'
    )
    parser.add_argument(
        '--start_frame',
        type=int,
        default=0,
        help='连续提取模式的起始帧索引，默认0（仅在continuous模式下有效）'
    )
    
    args = parser.parse_args()
    
    # 确保输出目录存在
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    try:
        extract_frames_from_video(
            args.video_path,
            args.output_path,
            args.num_frames,
            args.mode,
            args.start_frame
        )
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
