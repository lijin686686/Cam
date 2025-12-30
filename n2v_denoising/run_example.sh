#!/bin/bash
# 快速运行示例脚本

# 设置数据路径
DATA_PATH="/root/autodl-tmp/DeepCAD/dataset/DataForPytorch/noisy_6000frames.tif"
MODEL_DIR="./models"
RESULTS_DIR="./results"

# 创建必要的目录
mkdir -p ${MODEL_DIR}
mkdir -p ${RESULTS_DIR}

echo "=========================================="
echo "Noise2Void 去噪项目 - 快速运行示例"
echo "=========================================="

# 检查数据文件是否存在
if [ ! -f "${DATA_PATH}" ]; then
    echo "错误: 数据文件不存在: ${DATA_PATH}"
    echo "请修改脚本中的 DATA_PATH 变量指向您的数据文件"
    exit 1
fi

echo ""
echo "步骤 1: 训练模型"
echo "----------------------------------------"
python train.py \
    --data_path ${DATA_PATH} \
    --patch_size 128 128 \
    --batch_size 16 \
    --num_epochs 50 \
    --learning_rate 0.0004 \
    --val_ratio 0.2 \
    --output_dir ${MODEL_DIR} \
    --experiment_name fluorescence_n2v

if [ $? -ne 0 ]; then
    echo "训练失败，请检查错误信息"
    exit 1
fi

echo ""
echo "步骤 2: 使用模型进行预测"
echo "----------------------------------------"
MODEL_PATH="${MODEL_DIR}/fluorescence_n2v_model"
OUTPUT_PATH="${RESULTS_DIR}/denoised_result.tif"

if [ -d "${MODEL_PATH}" ] || [ -f "${MODEL_PATH}" ]; then
    python predict.py \
        --model_path ${MODEL_PATH} \
        --input_path ${DATA_PATH} \
        --output_path ${OUTPUT_PATH} \
        --use_tiling \
        --visualize \
        --normalize
else
    echo "错误: 模型文件不存在: ${MODEL_PATH}"
    echo "请检查训练是否成功完成"
    exit 1
fi

echo ""
echo "=========================================="
echo "完成！"
echo "模型保存在: ${MODEL_DIR}"
echo "预测结果保存在: ${RESULTS_DIR}"
echo "=========================================="

