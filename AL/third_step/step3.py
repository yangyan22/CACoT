import json
import os
import sys
import argparse
# 添加项目根目录到 Python 路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from config import get_absolute_result_dir, update_args_from_yaml

def parse_args():
    """Parse command line arguments for step3."""
    parser = argparse.ArgumentParser(description="Step 3: Process combined score data")
    parser.add_argument('--project', type=str, default='mimic_cxr', help="Project name")
    parser.add_argument('--version', type=str, default='1001-step_4', help="Version name")
    parser.add_argument('--config', type=str, default=None, help="Path to YAML configuration file")
    return parser.parse_args()

def main():
    """Main function for step3."""
    args = parse_args()
    
    # Load configuration from YAML if specified
    if args.config:
        print(f"Loading configuration from {args.config}")
        args = update_args_from_yaml(args, args.config)
    
    # # 读取 entropy.json
    # # 使用配置系统的示例：
    # result_dir = get_absolute_result_dir(args.project, args.version)
    # with open(os.path.join(result_dir, "entropy_merged.json"), "r") as f:
    #     entropy_data = json.load(f)

    # # 读取 ids.json
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/second_step/v1_second_step_data_entropy.json'), "r") as f:
    #     ids_data = json.load(f)

    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../assets/dataset_26w/cot_train_temporal_removed_test_original.json'), "r") as f:
    #     data_ori = json.load(f)
    # num_samples = int(0.1 * len(data_ori["train"]))

    # # 取 entropy.json 的前 26742 个 ID
    # entropy_ids = [item["id"] for item in entropy_data][:27658]
    # print(len(entropy_ids)) # 26742 27658

    # # 合并 ID 列表
    # merged_ids = entropy_ids + ids_data #106969 #107885
    # print(len(merged_ids))

    # # 去重（如果需要）
    # merged_ids = list(set(merged_ids))
    # print(len(merged_ids)) #106969

    # # 保存结果（可选）
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/third_step/v1_third_step_data_entropy.json'), "w") as f:
    #     json.dump(merged_ids, f, indent=2)


    # import json

    # # 读取 inconsistency.json
    # # 使用配置系统的示例：
    # result_dir = get_absolute_result_dir(args.project, args.version)
    # with open(os.path.join(result_dir, "inconsistency_merged.json"), "r") as f:
    #     inconsistency_data = json.load(f)

    # # 读取 ids.json
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/second_step/v1_second_step_data_inconsistency.json'), "r") as f:
    #     ids_data = json.load(f)

    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../assets/dataset_26w/cot_train_temporal_removed_test_original.json'), "r") as f:
    #     data_ori = json.load(f)
    # num_samples = int(0.1 * len(data_ori["train"]))

    # # 取 inconsistency.json 的前 4049 个 ID
    # inconsistency_ids = list(inconsistency_data.keys())[:num_samples]
    # print(len(inconsistency_ids)) # 26742

    # # 合并 ID 列表
    # merged_ids = inconsistency_ids + ids_data #106969
    # print(len(merged_ids))

    # # 去重（如果需要）
    # merged_ids = list(set(merged_ids))
    # print(len(merged_ids)) #106969

    # # 保存结果（可选）
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/third_step/v1_third_step_data_inconsistency.json'), "w") as f:
    #     json.dump(merged_ids, f, indent=2)
        
        
    # '''
    # step2_entropy未选择data
    # '''
    # # 加载已保存的 sampled_items
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/second_step/v1_second_step_data_entropy.json'), "r") as f:
    #     sampled_items = json.load(f)

    # # 加载 filtered_data
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/filtered_data/all_train_ids_cut_short25_rotation.json'), "r") as f:
    #     filtered_data = json.load(f)

    # # 获取 filtered_data 中不包含 sampled_items 的 ID
    # remaining_items = list(set(filtered_data) - set(sampled_items))
    # print(len(remaining_items)) # 25328

    # # 保存 remaining_items 到 JSON 文件
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/second_step/v1_sencond_step_unselected_data.json'), "w") as f:
    #     json.dump(remaining_items, f, indent=4)


    # '''
    # step2_inconsistency未选择data
    # '''
    # # 加载已保存的 sampled_items
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/third_step/v1_third_step_data_inconsistency.json'), "r") as f:
    #     sampled_items = json.load(f)

    # # 加载 filtered_data
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/filtered_data/all_train_ids_cut_short25_rotation.json'), "r") as f:
    #     filtered_data = json.load(f)

    # # 获取 filtered_data 中不包含 sampled_items 的 ID
    # remaining_items = list(set(filtered_data) - set(sampled_items))
    # print(len(remaining_items)) # 126916

    # # 保存 remaining_items 到 JSON 文件
    # with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/third_step/v1_third_step_inconsistency_unselected_data.json'), "w") as f:
    #     json.dump(remaining_items, f, indent=4)




    import json
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/third_step/v1_third_step_unselected_data.json'),'r') as f:
        data =json.load(f)

    print(len(data))
    merged_ids = list(set(data)) 
    print(len(merged_ids))




    'step3选择data'
    # 读取 entropy.json
    # 使用配置系统的示例：
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/third_step/combined_score.json'),'r') as f:
        entropy_data = json.load(f)

    # 读取 ids.json
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/third_step/v1_third_step_data.json'), "r") as f:
        ids_data = json.load(f)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../assets/dataset_26w/cot_train_temporal_removed_test_original.json'), "r") as f:
        data_ori = json.load(f)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/filtered/all_train_ids_cut_short30_rotation.json'), "r") as f:
        filtered_data_all = json.load(f)

    num_samples = int(0.1 * len(filtered_data_all))

    # 取 entropy.json 的前 26742 个 ID
    entropy_ids = [item["id"] for item in entropy_data][:num_samples]
    print(len(entropy_ids)) # 26742 

    # 合并 ID 列表
    merged_ids = entropy_ids + ids_data #106969 #107885
    print(len(merged_ids))

    # 去重（如果需要）
    merged_ids = list(set(merged_ids))
    print(len(merged_ids)) #106969

    # 保存结果（可选）
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/fourth_step/v1_fourth_step_data.json'), "w") as f:
        json.dump(merged_ids, f, indent=2)
        
        
    'step3未选择data'
    # 加载已保存的 sampled_items
    sampled_items_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/fourth_step/v1_fourth_step_data.json')
    with open(sampled_items_path, "r") as f:
        sampled_items = json.load(f)

    # 加载 filtered_data
    filtered_data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/filtered/all_train_ids_cut_short30_rotation.json')
    with open(filtered_data_path, "r") as f:
        filtered_data = json.load(f)

    # 获取 filtered_data 中不包含 sampled_items 的 ID
    remaining_items = list(set(filtered_data) - set(sampled_items))
    print(len(remaining_items)) # 126916

    # 保存 remaining_items 到 JSON 文件
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/fourth_step/v1_fourth_step_unselected_data.json')
    with open(output_path, "w") as f:
        json.dump(remaining_items, f, indent=4)

if __name__ == '__main__':
    main()