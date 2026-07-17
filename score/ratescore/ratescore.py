
import numpy as np
from RaTEScore import RaTEScore
from tqdm import tqdm

class RateScore():

    def __init__(self):
        self.ratescore = RaTEScore()

    @staticmethod
    def _normalize_report(report):
        if isinstance(report, list):
            return [x if isinstance(x, str) else str(x) for x in report]
        if isinstance(report, str):
            return [report]
        return [str(report)]

    @staticmethod
    def _is_empty_report(report):
        if report is None:
            return True
        if isinstance(report, str):
            return not report.strip()
        if isinstance(report, list):
            if not report:
                return True
            return all(not (isinstance(x, str) and x.strip()) for x in report)
        return False

    def compute_score(self, gts, res):
        ratescores = []
        ref_keys = list(res.keys())
        try:
            for i, key in tqdm(enumerate(ref_keys), total=len(ref_keys), desc="计算ratescore"):
                ref_report = self._normalize_report(gts[key])
                res_report = self._normalize_report(res[key])
                if self._is_empty_report(ref_report) or self._is_empty_report(res_report):
                    scores = [0]
                else: 
                    scores = self.ratescore.compute_score(res_report, ref_report)  # 计算 ratescore
                ratescores.append({
                    "ratescore": scores[0]
                })
            # 计算 ratescore 的平均值
            avg_ratescore = sum(item['ratescore'] for item in ratescores) / len(ratescores) if ratescores else 0
            return avg_ratescore,ratescores
        except Exception as e:
            print(f"计算ratescore发生异常，分数设为-1: {e}")
            return -1,0

