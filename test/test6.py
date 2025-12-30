import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def segment_worm_v6_resize(image_path, output_dir=None, save_mask=True, save_comparison=True):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"找不到文件: {image_path}")
        
    # 1. 读取原始大图
    original_img = cv2.imread(image_path, 0)
    h_orig, w_orig = original_img.shape
    
    # 2. 【核心步骤】降采样 (Resize)
    # 将宽度固定缩小到 1024，这样所有的参数（核大小、阈值）都变得稳定可控
    target_width = 1024
    scale_ratio = target_width / w_orig
    target_height = int(h_orig * scale_ratio)
    img_small = cv2.resize(original_img, (target_width, target_height), interpolation=cv2.INTER_AREA)
    
    # --- 在小图上进行处理 ---
    
    # 3. 顶帽变换 (去背景)
    # 在 1024 宽度的图上，kernel_size=30 足够覆盖线虫宽度
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
    tophat = cv2.morphologyEx(img_small, cv2.MORPH_TOPHAT, kernel_tophat)
    
    # 4. 归一化 (拉伸对比度) - 回到 v4 的逻辑，不剪切，只拉伸
    normalized = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX)
    
    # 5. 高斯模糊 (强力去噪)
    blurred = cv2.GaussianBlur(normalized, (7, 7), 0)
    
    # 6. 阈值分割 (Triangle)
    # Triangle 算法非常擅长处理这种“单峰+长尾”的直方图（大背景+小虫子）
    ret, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    
    # 7. 【关键】形态学闭运算 (连接断裂)
    # 在小图上，kernel=15 就能起到在大图上 kernel=100 的效果！
    # 这步能把断开的肠道亮点粘成一条完整的虫子
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed_binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
    
    # 8. 找最大轮廓并填充
    contours, _ = cv2.findContours(closed_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_small = np.zeros_like(img_small)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask_small, [largest_contour], -1, 255, thickness=cv2.FILLED)
    
    # --- 处理结束，还原尺寸 ---
    
    # 9. 上采样还原 (Restore)
    # 把生成的小 Mask 放在回原图尺寸
    final_mask = cv2.resize(mask_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

    # --- 保存和显示 ---
    if output_dir is None: output_dir = os.path.dirname(image_path)
    if output_dir: os.makedirs(output_dir, exist_ok=True)
    input_name = Path(image_path).stem
    
    if save_mask:
        cv2.imwrite(os.path.join(output_dir, f"{input_name}_mask_v6.png"), final_mask)
    
    if save_comparison:
        fig = plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1), plt.imshow(img_small, cmap='gray'), plt.title('Resized Input (1024px)'), plt.axis('off')
        plt.subplot(1, 3, 2), plt.imshow(normalized, cmap='gray'), plt.title('Top-Hat + Triangle'), plt.axis('off')
        plt.subplot(1, 3, 3), plt.imshow(mask_small, cmap='gray'), plt.title('Generated Mask'), plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{input_name}_comparison_v6.jpg"), dpi=150, bbox_inches='tight')
        print(f"✓ 成功！Mask 已保存，分辨率已自动还原为 {w_orig}x{h_orig}")
        try: plt.show()
        except: pass
        
    return final_mask

# --- 执行 ---
if __name__ == "__main__":
    img_path = "/root/autodl-tmp/n2v_denoising/results2s/denoised_images_comparison_denoised_0000.jpg"
    try:
        segment_worm_v6_resize(img_path)
    except Exception as e:
        print(f"错误: {e}")