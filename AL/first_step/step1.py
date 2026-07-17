
import json
import numpy as np
import json
import math
import os
'''
随机选20%
'''
import json
import random

# 读取 JSON 数据
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../assets/dataset_26w/cot_train_temporal_removed_test_original.json'), "r") as f:
    data_ori = json.load(f)
    
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/filtered/all_train_ids_cut_short30_rotation.json'), "r") as f:
    filtered_data = json.load(f)


# # 计算 10% 的样本数量
num_samples = int(0.1 * len(filtered_data))
print(len(data_ori["train"]))  # 267426
print(num_samples) #53485

# 随机抽取 10% 的样本
sampled_items = random.sample(filtered_data, num_samples)


print(len(sampled_items)) #53485

# 保存 id 到 JSON 文件
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/first_step/v1_first_step_data.json'), "w") as f:
    json.dump(sampled_items, f, indent=4)


'''
step1_未选择data
'''

# 加载已保存的 sampled_items
sampled_items_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/first_step/v1_first_step_data.json')
with open(sampled_items_path, "r") as f:
    sampled_items = json.load(f)

# 加载 filtered_data
filtered_data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/filtered/all_train_ids_cut_short30_rotation.json')
with open(filtered_data_path, "r") as f:
    filtered_data = json.load(f)

# 获取 filtered_data 中不包含 sampled_items 的 ID
remaining_items = list(set(filtered_data) - set(sampled_items))

# 保存 remaining_items 到 JSON 文件
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/first_step/v1_first_step_unselected_data.json')
with open(output_path, "w") as f:
    json.dump(remaining_items, f, indent=4)