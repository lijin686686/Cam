import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def segment_worm_simple(image_path, output_dir=None, save_mask=True, save_comparison=True):
    """
    分割图像中的虫体
    
    参数:
        image_path: 输入图像路径
        output_dir: 输出目录，如果为None则使用输入图像的目录
        save_mask: 是否保存分割mask
        save_comparison: 是否保存对比图
    """
    # 1. 读取图像
    img = cv2.imread(image_path, 0) # 0表示灰度读取
    if img is None:
        raise ValueError(f"无法读取图像文件: {image_path}")
    
    # 2. 高斯模糊（去噪，让轮廓更圆润）
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    # 3. Otsu 自动阈值分割（核心步骤）
    # 它会自动计算黑白分界线，把虫子扣出来
    ret, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. 形态学操作（闭运算）
    # 把虫子体内可能有的黑洞填上，把边缘毛刺去掉
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # 5. (可选) 筛选最大连通域
    # 如果背景有噪点，只保留最大的那个白色块（肯定是虫子）
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        # stats[1:, 4] 是除了背景外所有区域的面积
        max_label = 1 + np.argmax(stats[1:, 4]) 
        mask = np.zeros_like(img)
        mask[labels == max_label] = 255

    # 准备保存路径
    if output_dir is None:
        output_dir = os.path.dirname(image_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 生成输出文件名（基于输入文件名）
    input_name = Path(image_path).stem  # 获取不带扩展名的文件名
    
    # 保存mask
    if save_mask:
        mask_path = os.path.join(output_dir, f"{input_name}_mask.jpg")
        cv2.imwrite(mask_path, mask)
        print(f"✓ Mask已保存到: {mask_path}")
    
    # 显示和保存对比图
    fig = plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1), plt.imshow(img, cmap='gray'), plt.title('Original')
    plt.subplot(1, 2, 2), plt.imshow(mask, cmap='gray'), plt.title('Segmentation')
    plt.tight_layout()
    
    if save_comparison:
        comparison_path = os.path.join(output_dir, f"{input_name}_comparison.jpg")
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        print(f"✓ 对比图已保存到: {comparison_path}")
    
    plt.show()
    
    return mask

# 处理指定的去噪图像
segment_worm_simple("/root/autodl-tmp/n2v_denoising/results2s/denoised_images_comparison_denoised_0000.jpg")