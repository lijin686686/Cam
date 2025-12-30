"""
使用示例数据的完整工作流示例
演示如何使用 CAREamics 示例数据训练和测试 N2V 模型
"""
import numpy as np
from pathlib import Path
from load_data import load_tif_data, prepare_train_val_split, normalize_data
from train import train_n2v, create_n2v_config
from predict import predict_with_n2v, visualize_results


def run_example_with_mouse_nuclei():
    """
    使用 Mouse Nuclei 示例数据运行完整示例
    """
    print("=" * 60)
    print("使用 Mouse Nuclei 示例数据")
    print("=" * 60)
    
    # 1. 下载示例数据
    print("\n步骤 1: 下载示例数据")
    print("-" * 60)
    try:
        from download_example_data import download_mouse_nuclei_data
        files = download_mouse_nuclei_data("./data/examples", noise_level="N20")
        
        if files is None or len(files) == 0:
            print("下载失败，请检查网络连接或手动下载数据")
            print("提示: 如果网络较慢，可以稍后重试或使用代理")
            return
        
        # 使用第一个文件作为训练数据
        data_path = files[0]
        print(f"\n使用数据文件: {data_path}")
        
    except Exception as e:
        print(f"下载数据时出错: {e}")
        print("请手动运行: python download_example_data.py --dataset mouse_nuclei")
        print("提示: 如果遇到网络超时，可以稍后重试或配置代理")
        return
    
    # 2. 加载数据
    print("\n步骤 2: 加载数据")
    print("-" * 60)
    data = load_tif_data(data_path)
    
    # 归一化
    print("\n步骤 3: 归一化数据")
    print("-" * 60)
    data = normalize_data(data, method='minmax')
    
    # 分割数据集
    print("\n步骤 4: 分割数据集")
    print("-" * 60)
    train_data, val_data = prepare_train_val_split(data, val_ratio=0.2)
    
    # 创建配置
    print("\n步骤 5: 创建训练配置")
    print("-" * 60)
    config = create_n2v_config(
        data_shape=train_data.shape,
        patch_size=(128, 128),
        num_epochs=10,  # 示例使用较少的轮数
        batch_size=16,
        learning_rate=0.0004,
        experiment_name="example_mouse_nuclei_n2v"
    )
    
    # 训练模型
    print("\n步骤 6: 训练模型")
    print("-" * 60)
    careamist = train_n2v(
        train_data=train_data,
        val_data=val_data,
        config=config,
        output_dir="./models"
    )
    
    # 预测
    print("\n步骤 7: 使用模型进行预测")
    print("-" * 60)
    model_path = "./models/example_mouse_nuclei_n2v_model"
    
    # 使用验证集进行预测
    prediction = predict_with_n2v(
        model_path=model_path,
        input_data=val_data[:10],  # 只预测前10张图像
        output_path="./results/example_prediction.npy",
        use_tiling=True
    )
    
    # 可视化
    print("\n步骤 8: 可视化结果")
    print("-" * 60)
    visualize_results(
        noisy=val_data[:10],
        denoised=prediction,
        save_path="./results/example_comparison.png",
        max_images=5
    )
    
    print("\n" + "=" * 60)
    print("示例运行完成！")
    print("=" * 60)
    print("\n结果文件:")
    print("  - 模型: ./models/example_mouse_nuclei_n2v_model")
    print("  - 预测结果: ./results/example_prediction.npy")
    print("  - 可视化对比: ./results/example_comparison.png")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="运行完整示例")
    parser.add_argument("--skip_download", action="store_true",
                       help="跳过下载步骤（使用已有数据）")
    parser.add_argument("--data_path", type=str, default=None,
                       help="直接指定数据路径（跳过下载）")
    
    args = parser.parse_args()
    
    if args.data_path:
        # 使用指定的数据路径
        print(f"使用指定的数据路径: {args.data_path}")
        data = load_tif_data(args.data_path)
        data = normalize_data(data, method='minmax')
        train_data, val_data = prepare_train_val_split(data, val_ratio=0.2)
        
        config = create_n2v_config(
            data_shape=train_data.shape,
            patch_size=(128, 128),
            num_epochs=10,
            batch_size=16,
            learning_rate=0.0004,
            experiment_name="custom_data_n2v"
        )
        
        careamist = train_n2v(
            train_data=train_data,
            val_data=val_data,
            config=config,
            output_dir="./models"
        )
    else:
        # 运行完整示例
        run_example_with_mouse_nuclei()

