"""
下载 DeepCAD-RT 预训练模型的脚本
"""
from deepcad.utils import download_demo
import os

# 可用的预训练模型列表
available_models = {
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

print("=" * 60)
print("DeepCAD-RT 预训练模型下载工具")
print("=" * 60)
print("\n可用的预训练模型：")
for i, (model_name, description) in enumerate(available_models.items(), 1):
    print(f"{i}. {model_name} - {description}")

print("\n" + "=" * 60)

# 选择要下载的模型（可以修改这里）
# 例如：'fish_localbrain', 'ATP_3D', 'NP_3D' 等
model_to_download = 'fish_localbrain'  # 修改为你想要的模型名称

if model_to_download in available_models:
    print(f"\n正在下载模型: {model_to_download}")
    print(f"描述: {available_models[model_to_download]}")
    print("\n模型和示例数据将下载到：")
    print(f"  - 数据: datasets/{model_to_download}_demo/")
    print(f"  - 模型: pth/{model_to_download}_best_model_demo/")
    print("\n开始下载...")
    
    try:
        datasets_path, denoise_model = download_demo(download_filename=model_to_download)
        print("\n" + "=" * 60)
        print("下载完成！")
        print("=" * 60)
        print(f"\n数据路径: {datasets_path}")
        print(f"模型名称: {denoise_model}")
        print(f"\n模型文件位置: pth/{denoise_model}/best_model.pth")
        print("\n现在你可以在测试脚本中使用这个模型了！")
        print("\n使用示例：")
        print(f"  在 demo_test_pipeline.py 中设置：")
        print(f"  denoise_model = '{denoise_model}'")
        print(f"  datasets_path = '{datasets_path}'")
    except Exception as e:
        print(f"\n下载出错: {e}")
        print("请检查网络连接或稍后重试")
else:
    print(f"\n错误: '{model_to_download}' 不在可用模型列表中")
    print(f"请从以下选项中选择: {', '.join(available_models.keys())}")

