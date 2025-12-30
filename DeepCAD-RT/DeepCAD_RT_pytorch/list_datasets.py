"""
列出和查看 DeepCAD-RT 数据集示例的简单脚本
"""
import os

print("=" * 70)
print("DeepCAD-RT 数据集示例位置")
print("=" * 70)

datasets_dir = 'datasets'
if os.path.exists(datasets_dir):
    print(f"\n数据集目录: {os.path.abspath(datasets_dir)}")
    print("\n当前可用的数据集：")
    print("-" * 70)
    
    subdirs = [d for d in os.listdir(datasets_dir) 
               if os.path.isdir(os.path.join(datasets_dir, d)) and not d.startswith('.')]
    
    if subdirs:
        for subdir in sorted(subdirs):
            subdir_path = os.path.join(datasets_dir, subdir)
            files = [f for f in os.listdir(subdir_path) if f.endswith('.tif')]
            
            if files:
                print(f"\n✓ {subdir}/")
                print(f"  文件数量: {len(files)}")
                for tif_file in files[:3]:  # 显示前3个文件
                    file_path = os.path.join(subdir_path, tif_file)
                    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    print(f"    - {tif_file} ({file_size_mb:.2f} MB)")
                if len(files) > 3:
                    print(f"    ... 还有 {len(files) - 3} 个文件")
            else:
                print(f"\n○ {subdir}/ (目录存在，但无 .tif 文件)")
    else:
        print("\n暂无数据集目录")
else:
    print(f"\n数据集目录不存在: {datasets_dir}")

print("\n" + "=" * 70)
print("如何下载示例数据集：")
print("=" * 70)
print("""
在 demo_test_pipeline.py 或 demo_train_pipeline.py 中：

1. 设置 download_demo_file = True
2. 选择数据集名称（例如 'fish_localbrain'）
3. 运行脚本，会自动下载到 datasets/ 目录

可用的数据集：
  - 'fish_localbrain'      - 鱼类局部大脑
  - 'fish_wholebrain'      - 鱼类全脑
  - 'ATP_2D'              - ATP 2D
  - 'ATP_3D'              - ATP 3D
  - 'NP_2D'               - 中性粒细胞 2D
  - 'NP_3D'               - 中性粒细胞 3D
  - 'mouse_spine'         - 小鼠脊柱
  - 'drosophila'          - 果蝇
  - 'simulate_-2.51dBSNR_1000frames' - 模拟数据
""")

print("=" * 70)
print("如何查看数据集（显示视频）：")
print("=" * 70)
print("""
在 demo_test_pipeline.py 中设置：

  display_images = True  # 改为 True
  
然后运行脚本，会自动播放数据集的视频
""")

print("=" * 70)

