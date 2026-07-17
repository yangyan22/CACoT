"""熵值分布分析与可视化工具。"""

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


def analyze_data(data):
    entropy_values = [item["entropy"] for item in data]
    arr = np.array(entropy_values, dtype=np.float64)

    print(f"数据总量: {len(arr):,}")
    print(f"唯一熵值数量: {len(np.unique(arr))}")
    print(f"平均熵值: {np.mean(arr):.10f}")
    print(f"熵值中位数: {np.median(arr):.10f}")
    print(f"熵值标准差: {np.std(arr):.10f}")
    print(f"最小熵值: {np.min(arr):.10f}")
    print(f"最大熵值: {np.max(arr):.10f}")

    unique, counts = np.unique(arr, return_counts=True)
    top_values = sorted(zip(counts, unique), reverse=True)[:5]
    print("\n出现频率最高的 5 个熵值:")
    for count, value in top_values:
        print(f"  值 {value:.10f}: 出现 {count:,} 次 ({count/len(arr)*100:.4f}%)")


def plot_and_save(data, output_dir: str, prefix: str):
    entropy_values = [item["entropy"] for item in data]
    arr = np.array(entropy_values, dtype=np.float64)

    plt.figure(figsize=(12, 6))
    plt.hist(arr, bins=100, edgecolor="black", alpha=0.7)
    plt.xlabel("Entropy")
    plt.ylabel("Frequency")
    plt.title("Entropy Distribution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"{prefix}_{timestamp}.png")
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    print(f"已保存图像: {filename}")
    plt.close()


def plot_entropy_details(data, output_dir: str):
    entropy_values = [item["entropy"] for item in data]
    counter = Counter(entropy_values)
    top_items = counter.most_common(50)

    if top_items:
        values, counts = zip(*top_items)
        plt.figure(figsize=(14, 6))
        plt.bar(
            range(len(values)),
            counts,
            tick_label=[f"{v:.6f}" for v in values],
            width=0.8,
        )
        plt.xticks(rotation=90, fontsize=8)
        plt.title("Entropy Value Frequency (Top 50)")
        plt.ylabel("Frequency")
        plt.yscale("log")
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"entropy_details_{timestamp}.png")
        plt.savefig(filename, bbox_inches="tight", dpi=300)
        print(f"已保存图像: {filename}")
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析并可视化 entropy 分布")
    parser.add_argument(
        "--input",
        required=True,
        help="entropy JSON 文件路径（列表格式，含 id 和 entropy 字段）",
    )
    parser.add_argument(
        "--output_dir",
        default="./output/entropy_analysis",
        help="图表输出目录（默认: ./output/entropy_analysis）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("正在加载数据集...")
    data = load_large_json(args.input)

    print("\n执行熵值分析:")
    analyze_data(data)

    print("\n生成熵值分布可视化...")
    plot_and_save(data, args.output_dir, "entropy_distribution")

    print("\n生成熵值细节分布...")
    plot_entropy_details(data, args.output_dir)

    print("\n所有分析已完成！")


if __name__ == "__main__":
    main()
