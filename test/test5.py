import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def segment_worm_v5(image_path, output_dir=None, save_mask=True, save_comparison=True, kernel_size=80):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"找不到文件: {image_path}")
        
    img = cv2.imread(image_path, 0)
    
    # 1. 顶帽变换 (去背景) - 这步没问题
    structuring_element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, structuring_element)
    
    # ================= v5 核心升级 Start =================
    
    # 2. 暴力抗过曝处理 (Robust Scaling)
    # 我们不看最亮的那个点(max)，我们看第 99% 亮的地方。
    # 把前 1% 特别亮的光斑直接“烧”掉（Clip），让剩下的暗部能分到更多亮度。
    v_max = np.percentile(tophat, 99.5)
    tophat_clipped = np.clip(tophat, 0, v_max)
    normalized = cv2.normalize(tophat_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # 3. Gamma 校正 (提亮暗部神器)
    # Gamma < 1.0 会让暗的地方变亮，亮的地方保持。
    # 就像给照片开了“暗部提亮”滤镜。
    gamma = 0.5
    look_up_table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    gamma_corrected = cv2.LUT(normalized, look_up_table)
    
    # 4. 再次高斯模糊
    blurred = cv2.GaussianBlur(gamma_corrected, (7, 7), 0)
    
    # 5. 极低阈值分割
    # 因为经过了 Gamma 提亮，身体的亮度应该已经上来了，我们设个宽松的阈值
    ret, binary = cv2.threshold(blurred, 10, 255, cv2.THRESH_BINARY)
    
    # 6. 形态学闭运算 (连接断裂)
    # 在找轮廓前，先用形态学把断开的头尾稍微粘一下
    kernel_connect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary_connected = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_connect)
    
    # ================= v5 核心升级 End =================

    # 7. 轮廓填充 (和 v4 一样，把内部填满)
    contours, hierarchy = cv2.findContours(binary_connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(img)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
        
    # --- 保存部分 ---
    if output_dir is None: output_dir = os.path.dirname(image_path)
    if output_dir: os.makedirs(output_dir, exist_ok=True)
    input_name = Path(image_path).stem
    
    if save_mask:
        cv2.imwrite(os.path.join(output_dir, f"{input_name}_mask_v5.png"), final_mask)
    
    if save_comparison:
        fig = plt.figure(figsize=(16, 5))
        plt.subplot(1, 4, 1), plt.imshow(img, cmap='gray'), plt.title('Original'), plt.axis('off')
        plt.subplot(1, 4, 2), plt.imshow(normalized, cmap='gray'), plt.title('1. Scaled Top-Hat'), plt.axis('off')
        plt.subplot(1, 4, 3), plt.imshow(gamma_corrected, cmap='gray'), plt.title('2. Gamma Boosted'), plt.axis('off')
        plt.subplot(1, 4, 4), plt.imshow(final_mask, cmap='gray'), plt.title('Final v5 Mask'), plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{input_name}_comparison_v5.jpg"), dpi=150, bbox_inches='tight')
        try: plt.show()
        except: pass

    return final_mask

# --- 执行部分 ---
if __name__ == "__main__":
    img_path = "/root/autodl-tmp/n2v_denoising/results2s/denoised_images_comparison_denoised_0000.jpg"
    try:
        segment_worm_v5(img_path, kernel_size=80)
        print("v5 运行完毕，请查看 comparison_v5.jpg，注意观察中间那张 Gamma Boosted 图是否变亮了。")
    except Exception as e:
        print(f"发生错误: {e}")