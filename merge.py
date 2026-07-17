"""
合并分段主动学习（Active Learning）推理结果。

支持合并 inconsistency（字典格式）和 entropy（列表格式）两类 JSON 文件。
"""

import argparse
import json
import os
from typing import List


def merge_inconsistency(file_paths: List[str], output_path: str) -> None:
    """合并多个 inconsistency JSON 文件并按分数升序排序。"""
    merged_dict = {}
    for path in file_paths:
        with open(path, "r") as f:
            data = json.load(f)
            merged_dict.update(data)

    sorted_data = dict(sorted(merged_dict.items(), key=lambda item: item[1]))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(sorted_data, f, indent=2)
    print(f"已保存 inconsistency 合并文件到：{output_path}")


def merge_entropy(file_paths: List[str], output_path: str) -> None:
    """合并多个 entropy JSON 文件并按 entropy 降序排序。"""
    merged_list = []
    for path in file_paths:
        with open(path, "r") as f:
            data = json.load(f)
            merged_list.extend(data)

    sorted_list = sorted(merged_list, key=lambda x: x["entropy"], reverse=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(sorted_list, f, indent=2)
    print(f"已保存 entropy 合并文件到：{output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并分段 AL 推理结果")
    parser.add_argument(
        "--type",
        choices=["inconsistency", "entropy"],
        required=True,
        help="合并类型：inconsistency 或 entropy",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="待合并的 JSON 文件路径（可指定多个）",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="合并后的输出文件路径",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.type == "inconsistency":
        merge_inconsistency(args.input, args.output)
    else:
        merge_entropy(args.input, args.output)


if __name__ == "__main__":
    main()
