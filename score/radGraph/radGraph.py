
import numpy as np
from radgraph import RadGraph,F1RadGraph

class Radgraph():
    def __init__(self,cuda):
        self.f1radgraph = F1RadGraph(reward_level="all", model_type="radgraph-xl",cuda=cuda)

    def compute_score(self, gts, res):
        gts = [item[0] for item in gts.values()]
        res = [item[0] for item in res.values()]
        mean_reward, reward_list, hypothesis_annotation_lists, reference_annotation_lists = self.f1radgraph(hyps=res, refs=gts)
        return mean_reward,reward_list

    
