import json
import os
import argparse

# 解析命令行参数
parser = argparse.ArgumentParser(description='Calculate combined score from entropy and consistency data')
parser.add_argument('--result_dir', type=str, required=True, help='Path to the result directory')
args = parser.parse_args()

# 从命令行参数获取结果目录路径
result_dir = args.result_dir

# 读取 inconsistency 数据
consistency_file = os.path.join(result_dir, 'consistency_0_0.json')
with open(consistency_file, 'r') as f:
    consistency_dict = json.load(f)

# 读取 entropy 数据
entropy_file = os.path.join(result_dir, 'entropy_0_0.json')
with open(entropy_file, 'r') as f:
    entropy_list = json.load(f)  # [{"id": ..., "entropy": ...}, ...]

# 合并计算
combined_list = []
for item in entropy_list:
    _id = item["id"]
    entropy = item["entropy"]
    # inconsistency = consistency_dict.get(_id, 0)  # 如果没找到就用0
    inconsistency = 1.0 - consistency_dict.get(_id)
    score = entropy + 0.1 * inconsistency
    combined_list.append({
        "id": _id,
        "score": score
    })

combined_list.sort(key=lambda x: x["score"], reverse=True)

# 保存新文件
output_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '../data/third_step/combined_score.json'
)
os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, 'w') as f:
    json.dump(combined_list, f, indent=2)