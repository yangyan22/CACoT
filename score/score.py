from bleu.bleu import Bleu
from rouge.rouge import Rouge
from cider.cider import Cider
from meteor.meteor import Meteor
from radGraph.radGraph import Radgraph
from ratescore.ratescore import RateScore
from datetime import datetime
import json
from tqdm import tqdm
from extract import Extract
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"  # Commented out to use all available GPUs

class Score:

    _scorers = None

    @staticmethod 
    def log(message):
        """
        打印带有时间戳的日志信息。
        :param message: 日志信息
        """
        print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}")

    @staticmethod 
    def score(ref,res):
        if Score._scorers is None:
            Score._scorers = [
                (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
                (Rouge(), "ROUGE_L"),
                (None, "METEOR"), 
                (Cider(), "CIDEr"),
                (Radgraph("2"), "RadGraph"),
                (RateScore(), "RateScore")
            ]

        scorers = []
        for scorer, method in Score._scorers:
            if method == "METEOR":
                scorers.append((Meteor(), method))  
            else:
                scorers.append((scorer, method))
        final_scores = {}
        for scorer, method in scorers:
            score, scores = scorer.compute_score(ref, res)
            if type(score) == list:
                for m, s in zip(method, score):
                    final_scores[m] = s
            else:
                final_scores[method] = score
        return final_scores
    
    @staticmethod 
    def check_id_order(ref_json, result_json):
        # 提取 `id` 列表
        ref_ids = ref_json.get("id", [])
        result_ids = result_json.get("id", [])
        # 检查顺序是否一致
        if ref_ids == result_ids:
            return True
        else:
            return False
        
    @staticmethod 
    def load_json(file_path):
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            Score.log(f"Error loading JSON file {file_path}: {e}")
            return {}
        
    @staticmethod 
    def calc_ratescore_json(ref_file, result_file):
        """
        计算 ratescore 并将结果保存到 CSV 文件中。
        :param ref_file: refs 文件路径
        :param result_file: result 文件路径
        :param out_file: 输出 CSV 文件路径
        """
        ref_data = Score.load_json(ref_file)
        result_data = Score.load_json(result_file)
        assert Score.check_id_order(ref_data, result_data), "The id order is not consistent."
        ref_data = {key: Extract.refs(value) for key, value in ref_data.items()}
        result_data = {key: Extract.results(value) for key, value in result_data.items()}
        
        score_result = Score.score(ref_data,result_data)
        return score_result
    
    @staticmethod 
    def scoreByFolder(folder_path):
        """
        遍历文件夹，将 refs 和 result 开头且后缀相同的文件一一对应，并运行处理程序。
        :param folder_path: 文件夹路径
        """
        folder_path = os.path.join(folder_path, "result")
        files = os.listdir(folder_path)
        refs_files = {f.split('_', 1)[1]: os.path.join(folder_path, f) 
                      for f in files if f.startswith('refs_')}
        result_files = {f.split('_', 1)[1]: os.path.join(folder_path, f) 
                        for f in files if f.startswith('result_')}
        total_files = len(refs_files) 
        processed_files = 0  
        score_path = folder_path+'/score/'
        result = {}
        if not os.path.exists(score_path):
           os.makedirs(score_path)
        score_path = score_path+'score.json'
        try:
            for suffix, ref_path in tqdm(refs_files.items(), desc="处理文件", total=total_files):
            
                result_path = result_files.get(suffix)
                if result_path:
                    processed_files += 1
                    score = Score.calc_ratescore_json(ref_path, result_path)
                    result[suffix] = score
                else:
                    Score.log(f"Warning: No matching result file for {ref_path}")
                Score.log(f"Processing completed: {processed_files}/{total_files} files successfully processed.")
            with open(score_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"发生异常: {e}")
            with open(score_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=4)
