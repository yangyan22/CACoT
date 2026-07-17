"""不一致性（inconsistency）分布分析与可视化工具。"""

import argparse
import json
import os
from collections import Counter
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np


def load_large_json(file_path: str):
    with open(file_path, "r") as f:
        return json.load(f)


def analyze_data(values):
    arr = np.array(values, dtype=np.float64)

    print(f"数据总量: {len(arr):,}")
    print(f"唯一值数量: {len(np.unique(arr))}")
    print(f"平均值: {np.mean(arr):.10f}")
    print(f"中位数: {np.median(arr):.10f}")
    print(f"标准差: {np.std(arr):.10f}")
    print(f"最小值: {np.min(arr):.10f}")
    print(f"最大值: {np.max(arr):.10f}")

    unique, counts = np.unique(arr, return_counts=True)
    top_values = sorted(zip(counts, unique), reverse=True)[:5]
    print("\n出现频率最高的 5 个值:")
    for count, value in top_values:
        print(f"  值 {value:.10f}: 出现 {count:,} 次 ({count/len(arr)*100:.4f}%)")


def plot_and_save(values, output_dir: str, prefix: str):
    arr = np.array(values, dtype=np.float64)

    plt.figure(figsize=(12, 6))
    plt.hist(arr, bins=100, edgecolor="black", alpha=0.7)
    plt.xlabel("Inconsistency")
    plt.ylabel("Frequency")
    plt.title("Inconsistency Distribution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"{prefix}_{timestamp}.png")
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    print(f"已保存图像: {filename}")
    plt.close()


def plot_value_details(values, output_dir: str):
    counter = Counter(values)
    top_items = counter.most_common(50)

    if top_items:
        vals, counts = zip(*top_items)
        plt.figure(figsize=(14, 6))
        plt.bar(
            range(len(vals)),
            counts,
            tick_label=[f"{v:.6f}" for v in vals],
            width=0.8,
        )
        plt.xticks(rotation=90, fontsize=8)
        plt.title("Inconsistency Value Frequency (Top 50)")
        plt.ylabel("Frequency")
        plt.yscale("log")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"value_details_{timestamp}.png")
        plt.savefig(filename, bbox_inches="tight", dpi=300)
        print(f"已保存图像: {filename}")
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析并可视化 inconsistency 分布")
    parser.add_argument(
        "--input",
        required=True,
        help="inconsistency JSON 文件路径（字典格式，key 为样本 id）",
    )
    parser.add_argument(
        "--output_dir",
        default="./output/inconsistency_analysis",
        help="图表输出目录（默认: ./output/inconsistency_analysis）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("正在加载数据集...")
    data = load_large_json(args.input)
    # RadGraph F1 转为 inconsistency 分数
    data = {key: 1 - value for key, value in data.items()}
    values = list(data.values())

    print("\n执行完整数据分析:")
    analyze_data(values)

    print("\n生成全数据可视化...")
    plot_and_save(values, args.output_dir, "inconsis_full_distribution")

    print("\n生成值分布细节...")
    plot_value_details(values, args.output_dir)

    print("\n所有分析已完成！")


if __name__ == "__main__":
    main()
