import cv2
import numpy as np
import matplotlib.pyplot as plt

def enhance_microscopy_image(image_path):
    # 1. 读取图像 (转为灰度)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # 2. CLAHE (关键步骤)
    # clipLimit控制对比度增强幅度，tileGridSize控制局部窗口大小
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img)
    
    # 3. Gamma 校正 (调整中间调)
    gamma = 1.2
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    img_gamma = cv2.LUT(img_clahe, table)
    
    # 4. 锐化 (Unsharp Masking)
    gaussian = cv2.GaussianBlur(img_gamma, (0, 0), 2.0)
    img_sharp = cv2.addWeighted(img_gamma, 1.5, gaussian, -0.5, 0)
    
    return img_sharp

# 使用示例
input_path = "/root/autodl-tmp/n2v_denoising/results2s/denoised_images_comparison_denoised_0000.jpg"
output_path = "/root/autodl-tmp/test/enhanced_denoised_images_comparison_denoised_0000.jpg"

print(f"正在处理图像: {input_path}")
result = enhance_microscopy_image(input_path)
print(f"图像处理完成，保存到: {output_path}")
cv2.imwrite(output_path, result)
print("✓ 保存成功！")