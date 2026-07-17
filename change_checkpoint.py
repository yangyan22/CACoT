# python change_checkpoint.py --ckpt_dir /path/to/checkpoint/directory

import torch
import os
import glob
import argparse

# 解析命令行参数
parser = argparse.ArgumentParser(description='Process checkpoint files')
parser.add_argument('--ckpt_dir', help='Path to checkpoint directory')
args = parser.parse_args()

# 从命令行参数获取 checkpoints 文件夹路径
ckpt_dir = args.ckpt_dir

# 获取所有 .pth 文件
pth_files = glob.glob(os.path.join(ckpt_dir, "*.pth"))

# 遍历处理每个文件
for file_path in pth_files:
    state_dict = torch.load(file_path, map_location="cpu")
    state_dict["pytorch-lightning_version"] = "2.2.1"
    state_dict["state_dict"] = state_dict["model"]
    del state_dict["model"]
    torch.save(state_dict, file_path)
    print(f"Processed: {file_path}")