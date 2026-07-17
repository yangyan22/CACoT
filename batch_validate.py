#!/usr/bin/env python
"""
批量验证脚本 - 自动找到文件夹内所有 .pth 文件并运行验证

使用方法:
python batch_validate.py /path/to/checkpoint/folder

示例:
python batch_validate.py ./save/mimic_cxr/<version>/checkpoints/
"""

import os
import sys
import glob
import subprocess
from pathlib import Path
from typing import List


def find_pth_files(folder_path: str) -> List[str]:
    """
    在指定文件夹中查找所有 .pth 文件
    
    Args:
        folder_path: 文件夹路径
        
    Returns:
        所有 .pth 文件的完整路径列表
    """
    if not os.path.isdir(folder_path):
        print(f"错误: 文件夹 {folder_path} 不存在")
        return []
    
    # 使用 glob 递归查找所有 .pth 文件
    pattern = os.path.join(folder_path, "**", "*.pth")
    pth_files = glob.glob(pattern, recursive=True)
    
    if not pth_files:
        print(f"在文件夹 {folder_path} 中未找到 .pth 文件")
        return []
    
    # 按文件名排序
    pth_files.sort()
    return pth_files


def create_result_dir(checkpoint_path: str) -> str:
    """
    为每个 checkpoint 创建对应的结果目录
    
    Args:
        checkpoint_path: checkpoint 文件路径
        
    Returns:
        结果目录路径
    """
    checkpoint_dir = os.path.dirname(checkpoint_path)
    result_dir = os.path.join(os.path.dirname(checkpoint_dir), "val_result")
    os.makedirs(result_dir, exist_ok=True)
    print(f"结果目录创建成功: {result_dir}")
    return result_dir


def run_validation(checkpoint_file: str, result_dir: str) -> bool:
    """
    运行单个 checkpoint 的验证
    
    Args:
        checkpoint_file: checkpoint 文件路径
        result_dir: 结果保存目录
        
    Returns:
        是否成功运行
    """
    try:
        # 构建命令
        cmd = [
            "python", "val_mimic.py",
            "--checkpoint_file", checkpoint_file,
            "--result_dir", result_dir
        ]
        
        print(f"正在验证: {os.path.basename(checkpoint_file)}")
        print(f"命令: {' '.join(cmd)}")
        print("-" * 60)
        
        # 运行命令，实时显示输出
        result = subprocess.run(cmd, check=True)
        
        print("-" * 60)
        print(f"✓ 验证完成: {os.path.basename(checkpoint_file)}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print("-" * 60)
        print(f"✗ 验证失败: {os.path.basename(checkpoint_file)} (退出码: {e.returncode})")
        return False
    except Exception as e:
        print("-" * 60)
        print(f"✗ 运行错误: {os.path.basename(checkpoint_file)}")
        print(f"错误: {str(e)}")
        return False


def main():
    """主函数"""
    if len(sys.argv) != 2:
        print("使用方法: python batch_validate.py <checkpoint_folder>")
        print("示例: python batch_validate.py /path/to/checkpoints/")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    
    # 查找所有 .pth 文件
    pth_files = find_pth_files(folder_path)
    
    if not pth_files:
        sys.exit(1)
    
    print(f"找到 {len(pth_files)} 个 .pth 文件:")
    for i, file_path in enumerate(pth_files, 1):
        print(f"  {i}. {file_path}")
    
    print("\n开始批量验证...")
    
    # 统计信息
    success_count = 0
    failed_count = 0
    
    # 逐个运行验证
    for i, checkpoint_file in enumerate(pth_files, 1):
        print(f"\n[{i}/{len(pth_files)}] 处理文件: {os.path.basename(checkpoint_file)}")
        
        # 创建结果目录
        result_dir = create_result_dir(checkpoint_file)
        
        # 运行验证
        if run_validation(checkpoint_file, result_dir):
            success_count += 1
        else:
            failed_count += 1
    
    # 输出总结
    print(f"\n{'='*50}")
    print(f"批量验证完成!")
    print(f"成功: {success_count} 个")
    print(f"失败: {failed_count} 个")
    print(f"总计: {len(pth_files)} 个")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
