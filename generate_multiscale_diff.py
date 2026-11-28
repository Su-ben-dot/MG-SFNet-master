import os
import json
import cv2
from skimage.metrics import structural_similarity as compare_ssim
from multiprocessing import Pool  # 使用多进程而非多线程，大幅提升 CPU 计算效率
import time

# ====== 基础配置 ======
ANN_FILE = '/mnt/data/UCF101/ucf101_val_split_1_rawframes.txt'
FRAME_ROOT = '/mnt/data/UCF101/rawframes'
OUTPUT_JSON = 'img_diff_ucf101_val_multiscale.json' # 建议改个名字区分旧版
NUM_WORKERS = 32  # 进程数，建议设置为 CPU 核心数
K_LIST = [1, 2, 4, 8]  # 需要提取的多尺度步长
# ======================

def read_lines(file):
    with open(file, 'r') as f:
        return f.readlines()

def compute_motion(line):
    """
    单个视频的处理逻辑，返回 (video_name, result_dict)
    """
    line = line.strip().split()
    if len(line) < 2:
        return None, None
        
    frame_dir = line[0]   # e.g. ApplyEyeMakeup/v_xxx
    total_frames = int(line[1])
    video_path = os.path.join(FRAME_ROOT, frame_dir)
    video_name = video_path  # 与 Dataset 中的 video_name 保持一致
    
    # 初始化当前视频的结果字典
    result_dict = {f"step_{k}": [] for k in K_LIST}
    
    try:
        # 优化1：一次性读取该视频的所有灰度帧到内存，极大减少磁盘 I/O 耗时
        # MMAction2 的 rawframes 通常是从 img_00001.jpg 开始 (1-indexed)
        gray_imgs = []
        for i in range(1, total_frames + 1):
            img_path = os.path.join(video_path, f'img_{i:05d}.jpg')
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            gray_imgs.append(img) # 如果图片损坏读不到，会存入 None，保持索引对齐
        
        # 优化2：遍历不同的 k 值，直接复用内存中的图片列表
        for k in K_LIST:
            step_scores = []
            
            # 对于步长 k，只能计算到 total_frames - k
            for i in range(total_frames - k):
                img1 = gray_imgs[i]
                img2 = gray_imgs[i + k]
                
                # 安全检查：如果图片丢失，填充 0.0，防止数组长度缩水导致时序错位
                if img1 is None or img2 is None:
                    step_scores.append(0.0)
                    continue
                    
                # 计算 SSIM 结构相似度
                score, _ = compare_ssim(img1, img2, full=True)
                step_scores.append(1 - score)
            
            # 保存该 k 值对应的分数列表
            result_dict[f"step_{k}"] = step_scores
            
        return video_name, result_dict

    except Exception as e:
        print(f'Error processing: {video_name}, {e}')
        return video_name, None

if __name__ == '__main__':
    video_list = read_lines(ANN_FILE)
    total_videos = len(video_list)
    print(f"Total videos to process: {total_videos}")
    
    start_time = time.time()
    
    # 使用多进程池并行处理
    img_diff = {}
    processed_count = 0
    
    with Pool(NUM_WORKERS) as pool:
        # pool.imap_unordered 可以边处理边返回结果，方便打印真实进度
        for video_name, result_dict in pool.imap_unordered(compute_motion, video_list):
            if video_name is not None and result_dict is not None:
                img_diff[video_name] = result_dict
                
            processed_count += 1
            if processed_count % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Processed {processed_count}/{total_videos} videos. "
                      f"Elapsed time: {elapsed:.2f}s")
                      
    # 保存为统一的 JSON 文件
    print(f"Saving multiscale motion json to: {OUTPUT_JSON} ...")
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(img_diff, f)

    print(f"Done! Total time: {(time.time() - start_time)/60:.2f} minutes.")