import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def segment_worm_advanced(image_path, output_dir=None, save_mask=True, save_comparison=True, kernel_size=80):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"找不到文件: {image_path}")
        
    img = cv2.imread(image_path, 0)
    if img is None:
        raise ValueError(f"无法读取图像文件: {image_path}")
    
    # 1. 顶帽变换 (去背景) - 保持不变，这步效果很好
    structuring_element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, structuring_element)
    
    # ================= 关键修改 Start =================
    
    # 2. 增强对比度 (Normalization) - 新增步骤！
    # 把暗淡的信号拉伸到 0-255，让虫体身体显现出来
    tophat = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX)
    
    # 3. 高斯模糊 (稍微加大力度平滑噪点)
    blurred = cv2.GaussianBlur(tophat, (9, 9), 0)
    
    # 4. 阈值分割 (改为 Triangle 算法)
    # 对于这种背景极黑、物体微弱的图，TRIANGLE 往往比 OTSU 更能抓住暗弱的尾巴
    ret, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    
    # 5. 强力闭运算 (填补身体断裂) - 核心修改！
    # 之前的 (5,5) 太小了，粘不住。改成 (25,25) 甚至更大。
    # 椭圆核比矩形核更适合线虫的自然弯曲
    kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_fill)
    
    # ================= 关键修改 End =================

    # 6. 筛选最大连通域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        max_label = 1 + np.argmax(stats[1:, 4]) 
        final_mask = np.zeros_like(img)
        final_mask[labels == max_label] = 255
    else:
        final_mask = mask

    # --- 以下保存和绘图代码不变 ---
    if output_dir is None:
        output_dir = os.path.dirname(image_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    input_name = Path(image_path).stem
    
    if save_mask:
        mask_path = os.path.join(output_dir, f"{input_name}_mask.png")
        cv2.imwrite(mask_path, final_mask)
        print(f"✓ Mask已保存到: {mask_path}")
    
    if save_comparison:
        fig = plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1), plt.imshow(img, cmap='gray'), plt.title('Original'), plt.axis('off')
        plt.subplot(1, 3, 2), plt.imshow(tophat, cmap='gray'), plt.title('Step 1: Top-Hat + Norm'), plt.axis('off')
        plt.subplot(1, 3, 3), plt.imshow(final_mask, cmap='gray'), plt.title('Final Segmentation'), plt.axis('off')
        plt.tight_layout()
        comparison_path = os.path.join(output_dir, f"{input_name}_comparison_v3.jpg")
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        print(f"✓ 对比图已保存到: {comparison_path}")
        try: plt.show()
        except: pass
    
    return final_mask

# --- 执行部分 ---
if __name__ == "__main__":
    # 使用你指定的图片路径
    img_path = "/root/autodl-tmp/n2v_denoising/results2s/denoised_images_comparison_denoised_0000.jpg"
    
    try:
        # 如果你的虫子特别粗，可以把 kernel_size 改大，比如 100
        # 如果虫子很细，可以改小到 40
        segment_worm_advanced(img_path, kernel_size=80)
    except Exception as e:
        print(f"发生错误: {e}")