#!/bin/bash
# 清理 macOS 资源分叉文件（._ 开头的文件）

echo "=" * 60
echo "清理 macOS 资源分叉文件"
echo "=" * 60

# 查找并删除所有 ._ 开头的文件
find /root/autodl-tmp/n2v_denoising -name "._*" -type f -print

echo ""
read -p "是否删除这些文件? (y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    find /root/autodl-tmp/n2v_denoising -name "._*" -type f -delete
    echo "已删除所有 ._ 开头的文件"
else
    echo "取消删除"
fi

