import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def segment_worm_final(image_path, output_dir=None, save_mask=True, save_comparison=True, kernel_size=80):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"找不到文件: {image_path}")
        
    img = cv2.imread(image_path, 0)
    
    # 1. 顶帽变换 (去背景)
    structuring_element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, structuring_element)
    
    # 2. 增强对比度 (拉伸到 0-255)
    # 这一步之后，背景是0，虫子身体大概是 30-100，亮点是 255
    normalized = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX)
    
    # 3. 高斯模糊 (去噪)
    blurred = cv2.GaussianBlur(normalized, (5, 5), 0)
    
    # ================= 核心修改：固定阈值 + 轮廓填充 =================
    
    # 4. 固定阈值分割 (Fixed Threshold)
    # 不要让算法猜了，直接指定：只要亮度 > 15 就算物体。
    # 如果你发现噪音太多，把 15 改成 20 或 25；如果虫子尾巴断了，改成 10。
    ret, binary = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    
    # 5. 查找轮廓 (Find Contours)
    # 这步能帮我们找到虫子的边缘
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 创建一个纯黑画布
    final_mask = np.zeros_like(img)
    
    if contours:
        # 6. 找到最大的轮廓 (也就是虫子)
        # key=cv2.contourArea 帮我们按面积排序，取最大的那个
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 7. 绘制实心轮廓 (Draw Filled Contour)
        # thickness=cv2.FILLED (-1) 意思是把轮廓内部全部涂白！
        # 这就是填补“瑞士奶酪”空洞的终极绝招。
        cv2.drawContours(final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
        
    # ================= 修改结束 =================

    # --- 保存和绘图逻辑 ---
    if output_dir is None:
        output_dir = os.path.dirname(image_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    input_name = Path(image_path).stem
    
    if save_mask:
        cv2.imwrite(os.path.join(output_dir, f"{input_name}_mask_final.png"), final_mask)
    
    if save_comparison:
        fig = plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1), plt.imshow(img, cmap='gray'), plt.title('Original'), plt.axis('off')
        plt.subplot(1, 3, 2), plt.imshow(normalized, cmap='gray'), plt.title('Normalized Top-Hat'), plt.axis('off')
        plt.subplot(1, 3, 3), plt.imshow(final_mask, cmap='gray'), plt.title('Final Solid Mask'), plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{input_name}_comparison_v4.jpg"), dpi=150, bbox_inches='tight')
        try: plt.show()
        except: pass
    
    return final_mask

# --- 执行部分 (修正版) ---
if __name__ == "__main__":
    # 使用你指定的图片路径
    img_path = "/root/autodl-tmp/n2v_denoising/results2s/denoised_images_comparison_denoised_0000.jpg"
    
    try:
        # 注意：这里要调用 segment_worm_final，而不是 advanced
        segment_worm_final(img_path, kernel_size=80)
        print("运行成功！请查看同目录下的 output 图片。")
    except Exception as e:
        print(f"发生错误: {e}")