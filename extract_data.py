#!/usr/bin/env python3
"""
数据提取程序
从JSON文件中提取指定百分比的数据并保存为新文件
只对 train 集进行按比例提取，val 和 test 集全部保留

使用方法:
    python3 extract_data.py <输入文件> <百分比>
    
示例:
    # 提取10%的train数据，val和test全部保留
    python3 extract_data.py dataset.json 10
    
    # 提取5%的train数据并指定输出文件
    python3 extract_data.py dataset.json 5 --output sample.json
    
    # 使用自定义随机种子
    python3 extract_data.py dataset.json 20 --seed 123

参数说明:
    input_file: 输入的JSON文件路径
    percentage: 对train集提取的百分比 (0-100)，val和test集全部保留
    --output, -o: 输出文件路径 (可选)
    --seed: 随机种子，用于可重现的采样 (默认: 42)

输出:
    默认输出文件名格式: 原文件名_{百分比}.json
    例如: dataset.json -> dataset_10.0.json
"""

import json
import argparse
import os
import random
from pathlib import Path


def extract_data_percentage(input_file, percentage, seed=42):
    """
    从输入文件中提取指定百分比的数据
    
    Args:
        input_file (str): 输入文件路径
        percentage (float): 提取的百分比 (0-100)
        seed (int): 随机种子
    
    Returns:
        dict: 提取的数据（包含metadata）
    """
    print(f"正在读取文件: {input_file}")
    
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"原始数据结构: {list(data.keys())}")
    
    # 创建新的数据结构
    extracted_data = {}
    
    # 创建metadata信息
    metadata = {
        "extraction_info": {
            "source_file": input_file,
            "extraction_percentage": percentage,
            "random_seed": seed,
            "extraction_timestamp": __import__('datetime').datetime.now().isoformat()
        },
        "original_counts": {},
        "extracted_counts": {},
        "data_splits": list(data.keys())
    }
    
    # 对每个数据集进行采样
    for split_name, split_data in data.items():
        if isinstance(split_data, list):
            total_count = len(split_data)
            
            # 只对 train 集进行按比例提取，val 和 test 集全部保留
            if split_name.lower() == 'train':
                extract_count = int(total_count * percentage / 100)
                print(f"{split_name}: 原始数量 {total_count}, 提取数量 {extract_count}")
                
                # 记录原始和提取的数量
                metadata["original_counts"][split_name] = total_count
                metadata["extracted_counts"][split_name] = extract_count
                
                # 随机采样
                if extract_count > 0:
                    extracted_data[split_name] = random.sample(split_data, extract_count)
                else:
                    extracted_data[split_name] = []
            else:
                # val 和 test 集全部保留
                print(f"{split_name}: 原始数量 {total_count}, 全部保留")
                extracted_data[split_name] = split_data
                
                # 记录原始和提取的数量
                metadata["original_counts"][split_name] = total_count
                metadata["extracted_counts"][split_name] = total_count
        else:
            # 如果不是列表，直接复制
            extracted_data[split_name] = split_data
            metadata["original_counts"][split_name] = "N/A"
            metadata["extracted_counts"][split_name] = "N/A"
    
    # 添加metadata到结果中
    extracted_data["metadata"] = metadata
    
    return extracted_data


def main():
    parser = argparse.ArgumentParser(description='从JSON文件中提取指定百分比的数据')
    parser.add_argument('input_file', help='输入文件路径')
    parser.add_argument('percentage', type=float, help='提取的百分比 (0-100)')
    parser.add_argument('--output', '-o', help='输出文件路径 (可选，默认自动生成)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子 (默认: 42)')
    
    args = parser.parse_args()
    
    # 设置随机种子以确保结果可重现
    random.seed(args.seed)
    
    # 验证百分比
    if not 0 <= args.percentage <= 100:
        print("错误: 百分比必须在0-100之间")
        return 1
    
    # 验证输入文件是否存在
    if not os.path.exists(args.input_file):
        print(f"错误: 输入文件不存在: {args.input_file}")
        return 1
    
    # 生成输出文件路径
    if args.output:
        output_file = args.output
    else:
        input_path = Path(args.input_file)
        # 如果百分比是整数，不显示小数点；否则显示一位小数
        if args.percentage == int(args.percentage):
            percent_str = str(int(args.percentage))
        else:
            percent_str = f"{args.percentage:.1f}"
        output_file = input_path.parent / f"{input_path.stem}_{percent_str}{input_path.suffix}"
    
    print(f"输入文件: {args.input_file}")
    print(f"输出文件: {output_file}")
    print(f"提取百分比: {args.percentage}%")
    print(f"随机种子: {args.seed}")
    print("-" * 50)
    
    try:
        # 提取数据
        extracted_data = extract_data_percentage(args.input_file, args.percentage, args.seed)
        
        # 保存提取的数据
        print(f"正在保存到: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(extracted_data, f, ensure_ascii=False, indent=2)
        
        print("数据提取完成!")
        
        # 显示统计信息
        print("\n统计信息:")
        for split_name, split_data in extracted_data.items():
            if isinstance(split_data, list):
                print(f"  {split_name}: {len(split_data)} 条记录")
        
        return 0
        
    except Exception as e:
        print(f"错误: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
