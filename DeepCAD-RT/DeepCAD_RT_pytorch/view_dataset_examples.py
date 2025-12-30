"""
查看 DeepCAD-RT 数据集示例的脚本
展示如何下载和查看数据集示例
"""
import os
from deepcad.utils import download_demo, get_first_filename
from deepcad.movie_display import display, display_img
import matplotlib.pyplot as plt
import numpy as np

print("=" * 70)
print("DeepCAD-RT 数据集示例查看工具")
print("=" * 70)

# 可用的预训练模型和示例数据集
available_datasets = {
    'simulate_-2.51dBSNR_1000frames': '模拟数据 -2.51dB SNR 1000帧',
    'ATP_2D': 'ATP 2D 数据',
    'ATP_3D': 'ATP 3D 数据',
    'NP_2D': '中性粒细胞 2D 数据',
    'NP_3D': '中性粒细胞 3D 数据',
    'mouse_spine': '小鼠脊柱数据',
    'fish_localbrain': '鱼类局部大脑数据',
    'fish_wholebrain': '鱼类全脑数据',
    'drosophila': '果蝇数据'
}

print("\n可用的示例数据集：")
for i, (dataset_name, description) in enumerate(available_datasets.items(), 1):
    print(f"  {i}. {dataset_name:35s} - {description}")

print("\n" + "=" * 70)
print("数据集保存位置：datasets/数据集名_demo/")
print("=" * 70)

# 选择要下载和查看的数据集（可以修改这里）
selected_dataset = 'fish_localbrain'  # 修改为你想要查看的数据集名称

print(f"\n正在处理数据集: {selected_dataset}")
print(f"描述: {available_datasets.get(selected_dataset, '未知')}")

# 检查数据集是否已存在
datasets_path = f'datasets/{selected_dataset}_demo'
if os.path.exists(datasets_path):
    # 列出目录中的所有文件
    files = os.listdir(datasets_path)
    tif_files = [f for f in files if f.endswith('.tif')]
    
    if tif_files:
        print(f"\n✓ 数据集已存在: {datasets_path}")
        print(f"  找到 {len(tif_files)} 个 .tif 文件:")
        for tif_file in tif_files[:5]:  # 只显示前5个
            file_path = os.path.join(datasets_path, tif_file)
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"    - {tif_file} ({file_size:.2f} MB)")
        if len(tif_files) > 5:
            print(f"    ... 还有 {len(tif_files) - 5} 个文件")
        
        # 获取第一个文件的信息
        first_file = get_first_filename(datasets_path)
        if first_file:
            print(f"\n第一个文件: {first_file}")
            try:
                import tifffile as tiff
                img = tiff.imread(first_file)
                print(f"  图像形状: {img.shape}")
                print(f"  数据类型: {img.dtype}")
                print(f"  数值范围: [{img.min()}, {img.max()}]")
                
                # 如果是3D图像 (t, x, y)
                if len(img.shape) == 3:
                    print(f"  时间帧数: {img.shape[0]}")
                    print(f"  图像尺寸: {img.shape[1]} x {img.shape[2]}")
            except Exception as e:
                print(f"  读取文件信息时出错: {e}")
    else:
        print(f"\n✗ 目录存在但未找到 .tif 文件")
        print(f"  将尝试下载数据集...")
        try:
            datasets_path, denoise_model = download_demo(download_filename=selected_dataset)
            print(f"  下载完成！数据集路径: {datasets_path}")
        except Exception as e:
            print(f"  下载失败: {e}")
else:
    print(f"\n数据集不存在，开始下载...")
    try:
        datasets_path, denoise_model = download_demo(download_filename=selected_dataset)
        print(f"✓ 下载完成！")
        print(f"  数据集路径: {datasets_path}")
        print(f"  模型名称: {denoise_model}")
        
        # 获取第一个文件
        first_file = get_first_filename(datasets_path)
        if first_file:
            print(f"\n第一个文件: {first_file}")
            try:
                import tifffile as tiff
                img = tiff.imread(first_file)
                print(f"  图像形状: {img.shape}")
                print(f"  数据类型: {img.dtype}")
            except Exception as e:
                print(f"  读取文件信息时出错: {e}")
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        print(f"  请检查网络连接或稍后重试")

print("\n" + "=" * 70)
print("查看数据集的方法：")
print("=" * 70)
print("\n方法 1: 使用 display() 函数显示视频（需要图形界面）")
print("  在 demo_test_pipeline.py 或 demo_train_pipeline.py 中设置：")
print("  display_images = True")
print("  然后运行脚本，会自动播放视频")

print("\n方法 2: 直接使用代码查看")
print("  from deepcad.movie_display import display")
print("  from deepcad.utils import get_first_filename")
print("  display_filename = get_first_filename(datasets_path)")
print("  display(display_filename, display_length=100, norm_min_percent=1, norm_max_percent=98)")

print("\n方法 3: 使用 matplotlib 显示单帧图像")
print("  from deepcad.movie_display import display_img")
print("  import matplotlib.pyplot as plt")
print("  img = display_img(first_file, norm_min_percent=1, norm_max_percent=98)")
print("  plt.imshow(img, cmap='gray')")
print("  plt.show()")

print("\n" + "=" * 70)
print("当前可用的数据集目录：")
print("=" * 70)
datasets_base = 'datasets'
if os.path.exists(datasets_base):
    dirs = [d for d in os.listdir(datasets_base) if os.path.isdir(os.path.join(datasets_base, d))]
    if dirs:
        for d in dirs:
            dir_path = os.path.join(datasets_base, d)
            files = [f for f in os.listdir(dir_path) if f.endswith('.tif')]
            if files:
                print(f"  {d}: {len(files)} 个 .tif 文件")
    else:
        print("  暂无数据集目录")
else:
    print(f"  {datasets_base} 目录不存在")

