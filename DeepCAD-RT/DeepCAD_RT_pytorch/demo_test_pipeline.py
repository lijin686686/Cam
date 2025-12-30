"""
This file will help to demonstrate pipeline for testing microscopy data using the DeepCAD-RT algorithm.
The demo shows how to construct the params and call the relevant functions for testing DeepCAD-RT network.
The demo will automatically download tif file and corresponding model file for demo testing.
See inside for details.

* This demo is also available as a jupyter notebook (see demo_test_pipeline.ipynb) and Colab notebook (see
DeepCAD_RT_demo_colab.ipynb)

More information can be found in the companion paper.
"""
from deepcad.test_collection import testing_class
from deepcad.movie_display import display
from deepcad.utils import get_first_filename,download_demo

# %% Select file(s) to be processed (download if not present)
download_demo_file = False  # 设置为 False，使用手动下载的模型
if download_demo_file:
    # 可用的预训练模型选项：
    # 'fish_localbrain', 'fish_wholebrain', 'ATP_2D', 'ATP_3D', 
    # 'NP_2D', 'NP_3D', 'mouse_spine', 'drosophila', 'simulate_-2.51dBSNR_1000frames'
    file_name = 'fish_localbrain'  # 选择要下载的预训练模型
    datasets_path, denoise_model = download_demo(download_filename=file_name)
    print(f'\n已下载预训练模型: {denoise_model}')
    print(f'模型保存在: pth/{denoise_model}/best_model.pth')
else:
    # 使用手动下载的 ATP_2D 模型
    # 模型位置: pth/ATP_2D_model/ATP_2D_E_20_Iter_6075.pth
    denoise_model = 'train_50frames_202512301711'  # 模型文件夹名称（相对于 pth_dir）
    # 数据集路径 - 可以下载 ATP_2D 数据集或使用自己的数据
    # 如果需要下载 ATP_2D 数据集，可以设置 download_demo_file = True，file_name = 'ATP_2D'
    datasets_path = '/root/autodl-tmp/n2v_denoising/data/cmh'  # folder containing tif files for testing
    print(f'\n使用手动下载的模型: {denoise_model}')
    print(f'模型路径: pth/{denoise_model}/')

# %% First setup some parameters for testing
test_datasize = 100000                # the number of frames to be tested (test all frames if the number exceeds the total number of frames in a .tif file)
GPU = '0'                             # the index of GPU you will use for computation (e.g. '0', '0,1', '0,1,2')
# ATP_2D 模型的训练参数: patch_x=150, patch_y=150, patch_t=150
# 注意：测试时可以使用不同的 patch 大小，但建议与训练时接近以获得最佳效果
patch_xy = 128                        # the width and height of 3D patches (ATP_2D 模型训练时使用 150)
patch_t = 20                         # the time dimension of 3D patches (ATP_2D 模型训练时使用 150)
overlap_factor = 0.6                  # the overlap factor between two adjacent patches. 
                                      # Since the receptive field of 3D-Unet is ~90, seamless stitching requires an overlap (patch_xyt*overlap_factor）of at least 90 pixels.
num_workers = 4                       # if you use Windows system, set this to 0.

# %% Setup some parameters for result visualization during testing period (optional)
visualize_images_per_epoch = False  # choose whether to display inference performance after each epoch

# %% Play the demo noise movie (optional)
# playing the first noise movie using opencv.
display_images = False

if display_images:
    display_filename = get_first_filename(datasets_path)
    print('\033[1;31mDisplaying the first raw file -----> \033[0m')
    print(display_filename)
    display_length = 500  # the frames number of the noise movie
    # normalize the image and display
    display(display_filename, display_length=display_length, norm_min_percent=0.5, norm_max_percent=99.8)

test_dict = {
    # dataset dependent parameters
    'patch_x': patch_xy,
    'patch_y': patch_xy,
    'patch_t': patch_t,
    'overlap_factor':overlap_factor,
    'scale_factor': 1,                   # the factor for image intensity scaling
    'test_datasize': test_datasize,
    'datasets_path': datasets_path,
    'pth_dir': './pth',                 # pth file root path
    'denoise_model' : denoise_model,
    'output_dir' : './results',         # result file root path
    # network related parameters
    'fmap': 24,                          # the number of feature maps (ATP_2D 模型使用 16，必须与训练时一致)
    'GPU': GPU,
    'num_workers': num_workers,
    'visualize_images_per_epoch': visualize_images_per_epoch
}
# %%% Testing preparation
# first we create a testing class object with the specified parameters
tc = testing_class(test_dict)
# start the testing process
tc.run()
