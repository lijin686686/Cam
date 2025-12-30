#!/bin/bash
# 安装脚本

echo "=========================================="
echo "安装 Noise2Void 去噪项目依赖"
echo "=========================================="

# 检查 Python 版本
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python 版本: ${python_version}"

# 升级 pip
echo ""
echo "升级 pip..."
python3 -m pip install --upgrade pip

# 安装依赖
echo ""
echo "安装依赖包..."
pip install -r requirements.txt

echo ""
echo "=========================================="
echo "安装完成！"
echo "=========================================="
echo ""
echo "下一步："
echo "1. 准备您的数据文件（TIF 格式）"
echo "2. 运行训练: python train.py --data_path /path/to/your/data.tif"
echo "3. 或运行完整示例: bash run_example.sh"
echo ""

