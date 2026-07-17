
import json
import numpy as np
import json
import math
import os

# 配置参数
TOKEN_LENGTH_THRESHOLD = 30

# 读取 JSON 数据
json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), './assets/dataset_26w/cot_train_temporal_removed_test_original.json')
with open(json_path, "r") as f:
    data = json.load(f)

# 筛选 token 长度大于阈值的样本
truncated_texts = []
filtered_data = [
    item for item in data["train"] 
    if len(item["token"].split()) > TOKEN_LENGTH_THRESHOLD and "rotation" not in item["token"].lower()
]
print(len(filtered_data))  # 233885
print(len(data["train"]))  # 267426

# 提取 id
sampled_ids = [item["id"] for item in filtered_data]

# 保存 id 到 JSON 文件
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'./MIMIC_AL/data/filtered/all_train_ids_cut_short{TOKEN_LENGTH_THRESHOLD}_rotation.json')
with open(output_path, "w") as f:
    json.dump(sampled_ids, f, indent=4)

