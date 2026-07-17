import os
import json
import re
import numpy as np
from PIL import Image
import torch.utils.data as data
from transformers import BertTokenizer, AutoImageProcessor
import torch
from itertools import chain

class FieldParser:
    def __init__(
            self,
            args
    ):
        super().__init__()
        self.args = args
        self.dataset = args.dataset
        self.vit_feature_extractor = AutoImageProcessor.from_pretrained(args.vision_model)


    def _parse_image(self, img):
        pixel_values = self.vit_feature_extractor(img, return_tensors="pt").pixel_values
        return pixel_values[0] 

    # from https://github.com/cuhksz-nlp/R2Gen/blob/main/modules/tokenizers.py
    def clean_report(self, report):
        # clean MIMIC-CXR reports
        if self.dataset == "mimic_cxr":
            report_cleaner = lambda t: t.replace('\n', ' ').replace('__', '_').replace('__', '_').replace('__', '_') \
                .replace('__', '_').replace('__', '_').replace('__', '_').replace('__', '_').replace('  ', ' ') \
                .replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ') \
                .replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.') \
                .replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '').replace('. 2. ', '. ') \
                .replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ').replace(' 2. ', '. ') \
                .replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ').replace(':', ' :') \
                .strip().lower().split('. ')
            # sent_cleaner = lambda t: re.sub('[.,?;*!%^&_+()\[\]{}]', '', t.replace('"', '').replace('/', '')
            #                     .replace('\\', '').replace("'", '').strip().lower())
            sent_cleaner = lambda t: re.sub('[.,?;*!%^&_+(){}]', '', t.replace('"', '').replace('/', '')
                                .replace('\\', '').replace("'", '').strip().lower())
            
            tokens = [sent_cleaner(sent) for sent in report_cleaner(report) if sent_cleaner(sent) != []]
            if tokens[-1].endswith(' '):
                tokens[-1] = tokens[-1].rstrip()
            report = '. '.join(tokens) + '.' 
                # clean Iu-xray reports
        elif self.dataset == "iu_xray":
            report_cleaner = lambda t: t.replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '') \
            .replace('. 2. ', '. ').replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ') \
            .replace(' 2. ', '. ').replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ') \
            .strip().lower().split('. ')
            sent_cleaner = lambda t: re.sub(r'[.,?;*!%^&_+():-\[\]{}]', '', t.replace('"', '').replace('/', '').
                                            replace('\\', '').replace("'", '').strip().lower())
            tokens = [sent_cleaner(sent) for sent in report_cleaner(report) if sent_cleaner(sent) != []]
            report = ' . '.join(tokens) + ' .'
        else:
            # as mimic_cxr
            report_cleaner = lambda t: t.replace('\n', ' ').replace('__', '_').replace('__', '_').replace('__', '_') \
                .replace('__', '_').replace('__', '_').replace('__', '_').replace('__', '_').replace('  ', ' ') \
                .replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ').replace('  ', ' ') \
                .replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.').replace('..', '.') \
                .replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '').replace('. 2. ', '. ') \
                .replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ').replace(' 2. ', '. ') \
                .replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ').replace(':', ' :') \
                .strip().lower().split('. ')
            sent_cleaner = lambda t: re.sub('[.,?;*!%^&_+(){}]', '', t.replace('"', '').replace('/', '')
                                .replace('\\', '').replace("'", '').strip().lower())
            tokens = [sent_cleaner(sent) for sent in report_cleaner(report) if sent_cleaner(sent) != []]
            if tokens and tokens[-1].endswith(' '):
                tokens[-1] = tokens[-1].rstrip()
            report = '. '.join(tokens) + '.'
        return report
    
    
    def add_view_sentence(self,image_views):
        image_views = tuple(sorted(image_views))
        return view_prompts.get(image_views, "Unknown view. ")
    
    
    
    def add_cot(self,token,disease_,regions,severity,possibility):
        sentences = [s.strip() + "." for s in re.split(r'\s*\.\s*', self.clean_report(token)) if s.strip()]  # 以句号为单位划分句子
        fields = {
            "disease": disease_,  # 0: not mentioned, 1: mentioned and abnormal, 2: mentioned and normal, 3: mentioned but uncertain，每个句子 30 个病变
            "regions": regions,  # 1: 所在区域，每个句子 34 个区域
            "severity": severity,  # 1: 严重程度，每个句子 23 个严重程度
            "possibility": possibility  # 1: 可能性，每个句子 18 个可能性
        }
        for name, field in fields.items():
            if len(sentences) != len(field):
                raise ValueError(
                    f"Number of sentences ({len(sentences)}) does not match the length of {name} ({len(field)}), please check the data! tokens: {token}, sentences: {sentences}"
                )
        '''
        sentences:  4 ['the clear lungs.', 'there is no pleural effusion or pneumothorax.', 'the cardiomediastinal silhouette is normal.', 'no rib fracture is identified.']
        fields:  {'disease': [['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '2', '0', '0', '0', '2', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '2', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '2', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']], 'regions': [['1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '0', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '1', '0', '0', '0', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']], 'severity': [['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']], 'possibility': [['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '1'], ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0'], ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '1']]}
        name:  disease
        len(field):  4
        name:  regions
        len(field):  4
        name:  severity
        len(field):  4
        name:  possibility
        len(field):  4
        ordered_sentences:  {'lung': [], 'pleura': [], 'cardiomediastinum': [], 'trachea': [], 'hilar': [], 'vessel': [], 'bones': [], 'diaphragm': [], 'abdomen': [], 'device': [], 'other structures': []}
        '''
        results = []
        region_priority = {
            "lung": {0, 1, 2, 3, 4, 5, 6, 7}, 
            "pleura": {11, 12, 13, 27}, 
            "cardiomediastinum": {8, 9, 10, 25}, 
            "trachea": {24},
            "hilar" : {26, 29, 30},
            "vessel": {28, 31, 32}, 
            "bones": {17, 18, 19, 20, 21, 22, 23},
            "diaphragm": {14, 15, 16}, 
            "abdomen": {33}
        }
        ordered_sentences = {key: [] for key in list(region_priority) + ["device", "other structures"]}
        unordered_sentences = []
        normal_sentence = []

        # Iterate over each sentence and its corresponding disease
        for count, (sentence, disease_row, region_row, severity_row, probability_row) in enumerate(zip(sentences, disease_,regions,severity,possibility)):
            # count = count + 1
            # print("count: ", count)
            # print("sentence: ", sentence)
            # print("disease_row: ", disease_row)
            # print("region_row: ", region_row)
            # print("severity_row: ", severity_row)
            # print("probability_row: ", probability_row)
            '''
            count:  1
            sentence:  no gross pneumothorax is identified.
            disease_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '2', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            region_row:  ['1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            severity_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            probability_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '1']
            count:  2
            sentence:  the possibility of a tiny right apical or anterior pneumothorax cannot be entirely excluded.
            disease_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '3', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            region_row:  ['1', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            severity_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            probability_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            count:  3
            sentence:  a pigtail catheter is present overlying the right upper lung.
            disease_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '1', '0']
            region_row:  ['1', '0', '1', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            severity_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            probability_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            count:  4
            sentence:  bibasilar atelectasis is observed.
            disease_row:  ['1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            region_row:  ['1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            severity_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            probability_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            count:  5
            sentence:  the right costophrenic angle is not well visualized and could be slightly blunted due to a small amount of pleural fluid.
            disease_row:  ['0', '0', '0', '0', '0', '0', '1', '0', '0', '0', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            region_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '1', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            severity_row:  ['0', '0', '0', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            probability_row:  ['0', '0', '0', '0', '0', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            count:  6
            sentence:  the posterior right eighth rib fracture is not well visualized.
            disease_row:  ['0', '0', '0', '0', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            region_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '1', '0', '0', '0', '0', '1', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            severity_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            probability_row:  ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
            '''
            disease_indices = [idx for idx, val in enumerate(disease_row) if val in ["1", "3"]] if self.args.add_disease else []
            # 0: not mentioned, 1: mentioned and abnormal, 2: mentioned and normal, 3: mentioned but uncertain
            diseases = [disease_terms[idx] for idx in disease_indices]
            device_tag = None
            if 'Devices' in diseases and 'Sternotomy' not in diseases:
                if any(target in word for word in sentence.split() for target in ['drain', 'tube', 'picc', 'catheter', 'ETT', 'ET']):  
                    device_tag = 'tube'
                if any(target in word for word in sentence.split() for target in ['screw', 'clip', 'staple', 'stent']):  
                    device_tag = 'surgical implants'
                if any(target in word for word in sentence.split() for target in ['wire', 'suture']):  
                    device_tag = 'wires'
                if any(target in word for word in sentence.split() for target in ['monitoring','pacemaker', 'pacer', 'pacing']):
                    device_tag = 'support devices'
                if device_tag is None:
                    # if any(target in word for word in sentence.split() for target in ['device']):
                    #     device_tag = 'support devices'
                    # else:
                    device_tag = 'other devices'
                diseases = [device_tag if disease == 'Devices' else disease for disease in diseases]
            tag_str = f"tag: {', '.join(diseases)}. " if diseases else ""
            
            if self.args.use_region_priority == True:
                region_row_new = self.adjust_region_priorities_sub(region_row)  # 如果更细的定位存在则使用更细的定位信息，否则用更粗略的定位
            elif self.args.use_structure_priority == True:
                region_row_new = self.adjust_region_priorities_overall(region_row)
            else:
                region_row_new = region_row
            regions_indices = [idx for idx, val in enumerate(region_row_new) if val=="1"] if self.args.add_structure else []
            body_regions = [region_terms[idx] for idx in regions_indices]
            region_str = f"region: {', '.join(body_regions)}. " if body_regions else ""
            
            severity_indices = [idx for idx, val in enumerate(severity_row) if val=="1"] if self.args.add_severity else []
            if self.args.severity_merge:  # merge 为 6 种
                serverity_indices = self.adjust_serverity_fine_grained(severity_row) if self.args.add_severity else [] 
                severity = [adjust_severity_term[idx] for idx in serverity_indices]
            else:  # 不 merge 23 种
                severity = [severity_terms[idx] for idx in severity_indices]
            severity_str = f"severity: {', '.join(severity)}. " if severity else ""
            
            probability_indices = [idx for idx, val in enumerate(probability_row) if val=="1"] if self.args.add_probability else []
            if any(target in word for word in sentence.split() for target in ['consistent', 'compatible']):  #relate
                possibility = ['consistent']
            elif any(target in word for word in sentence.split() for target in ['suggest', 'exclude', 'doubt', 'represent', 'reflect', 'indicat']):
                possibility = ['suggestive']
            elif any(target in word for word in sentence.split() for target in ['due', 'secondary', 'attribut']):
                possibility = ['cause']
            else:
                if self.args.prob_merge:
                    probability_indices = self.adjust_possb_fine_grained(probability_row) if self.args.add_probability else []
                    possibility = [adjust_probability_term[idx] for idx in probability_indices]
                else:
                    possibility = [probability_term[idx] for idx in probability_indices]
            probability_str = f"possibility: {', '.join(possibility)}. " if possibility else ""
            
            if self.args.normal_last and self.args.add_disease and not diseases:
                normal_sentence.append(sentence)
                continue
            
            full_sentence = f"{region_str}{tag_str}{severity_str}{probability_str}interpretation: {sentence}".strip()
            # region
            if self.args.add_structure and self.args.structure_ordered:  # 九大区域排序
                if any(i in disease_indices for i in (20, 28)):  # 把 device 放在第一个位置
                    ordered_sentences["device"].append(full_sentence)
                    continue
                if regions_indices:
                    matched_regions = [key for idx in regions_indices for key, v in region_priority.items() if idx in v]                    
                    if len(matched_regions) > 1 and 29 not in disease_indices: # 处理有一个以上区域的情况
                        tag_regions = [
                            overall_structure_terms[tag_to_region_map[i]] 
                            for i in disease_indices
                        ]   # 根据tag定region
                        
                        duplicates_region = list(set(tag_regions) & set(matched_regions))
                        if duplicates_region:
                            for region in duplicates_region:
                                ordered_sentences[region].append(full_sentence)
                        elif tag_regions:  # 添加检查：确保tag_regions不为空
                            ordered_sentences[tag_regions[0]].append(full_sentence)
                        else:  # 如果tag_regions为空，添加到other structures
                            ordered_sentences["other structures"].append(f"other structures:{full_sentence}")
                    else:
                        ordered_sentences[matched_regions[0]].append(full_sentence)
                else:
                    ordered_sentences["other structures"].append(f"other structures:{full_sentence}")
            else:
                unordered_sentences.append(f"{full_sentence}")
                

        if self.args.add_structure and self.args.structure_ordered:
            # 处理定义好的六大类区域，合并区域
            ordered_sentences['cardiomediastinum'].extend(ordered_sentences['trachea']) 
            ordered_sentences['cardiomediastinum'].extend(ordered_sentences['hilar']) 
            ordered_sentences["other structures"].extend(ordered_sentences['abdomen']) 
            if not ordered_sentences["device"]:
                ordered_sentences["device"].append('no findings.')
            ordered_sentences["device"][0] = "[device] " + ordered_sentences["device"][0]
            results.extend(ordered_sentences["device"])  # 处理device
            for key in ['lung','pleura','cardiomediastinum','vessel','bones','diaphragm','other structures']:  # 处理区域
                if not ordered_sentences[key]:
                    ordered_sentences[key].append(f"no findings.")
                ordered_sentences[key][0] = f"[{key}] " + ordered_sentences[key][0]
                results.extend(ordered_sentences[key])
        else:
            results = unordered_sentences
        
        final_output = " .".join(results + (["normal: "  + " ".join(normal_sentence)] if self.args.normal_last and normal_sentence else []))
        return final_output
    
    
    ''' 
    优先取sub-region (eg:一个sentence的region为lung 和 left lung,取left lung)
    '''
    def adjust_region_priorities_sub(self,region_row):  # region 内如果更细的定位存在则使用更细的定位信息，否则用更粗略的定位，不影响方括号内的结构
    # 定义每个区域的优先级结构
        regions = [
            [[0], [1, 2], [3, 4, 5, 6, 7]],    
            [[8], [9, 10]],                       
            [[14], [15, 16]],                 
            [[18], [19, 20]],
            [[17], [18, 19, 20, 21, 22, 23]],    
            [[27], [11, 12, 13]],
            [[28], [29, 30, 31, 32]]                   
        ]
        adjusted_region = region_row[:]

        for region in regions:
            third_level = region[-1] if len(region) > 2 else [] 
            second_level = region[1] if len(region) > 1 else [] 
            first_level = region[0] 

            if any(adjusted_region[idx] == "1" for idx in third_level):
                for idx in second_level + first_level:
                    adjusted_region[idx] = "0"

            if any(adjusted_region[idx] == "1" for idx in second_level):
                for idx in first_level:
                    adjusted_region[idx] = "0"

        return adjusted_region
    
    def adjust_region_priorities_overall(self,region_row):  # region 内优先用更大的区域，不影响方括号内的结构
        regions = [
            [[0], [1, 2], [3, 4, 5, 6, 7]],    
            [[8], [9, 10]],                       
            [[14], [15, 16]],                 
            [[18], [19, 20]],
            [[17], [18, 19, 20, 21, 22, 23]],    
            [[27], [11, 12, 13]],
            [[28], [29, 30, 31, 32]]                   
        ]
        adjusted_region = region_row[:]

        for region in regions:
            third_level = region[-1] if len(region) > 2 else [] 
            second_level = region[1] if len(region) > 1 else [] 
            first_level = region[0] 
            
            if any(adjusted_region[idx] == "1" for idx in first_level + second_level):
                for idx in second_level + third_level:
                    adjusted_region[idx] = "0"

                for idx in first_level:
                    adjusted_region[idx] = "1"

        return adjusted_region

    def adjust_possb_fine_grained(self, row):
        parts = [row[:16], row[17:]]
        return [i for i, part in enumerate(parts) if '1' in part]
    
    def adjust_serverity_fine_grained(self,row):
        parts = [row[:8], row[10:12], row[8:10], row[21:23], row[12:17], row[17:21]] 
        return [i for i, part in enumerate(parts) if '1' in part]
        

    def parse(self, features, meta_dict):
      
        to_return = {'id': features['id']}  # 02aa804e-bde0afdd-112c0b34-7bc16630-4e384014
        report = features.get("token", "")  # There is no focal consolidation, pleural effusion, or pneumothorax . Bilateral nodular opacities likely represent nipple shadows . The cardiomediastinal silhouette is normal . Clips are present, projecting over the left lung potentially within the breast . Chronic deformity of the posterior left sixth and seventh ribs is noted .
      
        images = []
        image_views = set()
        # # 读取现在的图像三张
        for image_path in features['image_paths'][:3]:
            with Image.open(os.path.join(self.args.base_dir, image_path)).convert("RGB") as pil:
                image = self._parse_image(pil)
                images.append(image)
            if self.args.add_views == True:  # gt添加视角信息
                view = meta_dict.get(image_path)  # metadict: 视角查询字典，class ParseDataset(data.Dataset)
                if view:
                    image_views.add(view)
        
        if len(images) < 3:
            while len(images) < 3:
                images.append(images[0])  
                            

        to_return["images"] = torch.stack(images)   
        
        disease = features.get("entity", "")
        region = features.get("region", "")
        severity = features.get("severity", "")
        possibility = features.get("probability", "")
        
        if self.args.add_cot and disease and self.args.test == False:  # 如果要 add_cot，有 entity 且不是 test
            report = self.add_cot(report,disease,region,severity,possibility)  # 添加 cot

        if self.args.add_views == True and self.args.test == False:  # 如果 add_view，且不是 test
            view_sentence = self.add_view_sentence(image_views)  # 添加 view
            report = "[view] " + view_sentence + report  

        report = self.clean_report(report)
        to_return['input_text'] = report
        return to_return

    def transform_with_parse(self, inputs, meta_dict):
        return self.parse(inputs, meta_dict)


class ParseDataset(data.Dataset):
    def __init__(self, args, split='train'):
        self.args = args
        self.meta = json.load(open(args.annotation, 'r'))
        self.meta = self.meta[split]
        self.meta_dict = {item["image_path"][0]: item["view"] for item in self.meta}  # 构造图像视角对应字典

        # if split == "train":
        #     self.meta = self.meta[:10000]
        if split == "train" and args.test == False and args.active_learning == True:
            with open(args.ids_path, 'r') as f:
                ids_samples = json.load(f)
            data_train_dict = {item["id"]: item for item in self.meta}
            self.meta = []
            for id in ids_samples:
                if id in data_train_dict:
                    self.meta.append(data_train_dict[id])
                else:
                    print(id)
        if args.test:
            with open(args.ids_path, 'r') as f:
                filtered_ids = json.load(f)
            data_train_dict = {item["id"]: item for item in self.meta}
            self.meta = []
            for id in filtered_ids:
                if id in data_train_dict:
                    self.meta.append(data_train_dict[id])
            
            # Handle data segmentation if segment_size is specified
            if args.segment_size > 0:
                # Get current segment index from environment variable or default to 0
                segment_idx = int(os.environ.get('SEGMENT_IDX', 0))
                start_idx = segment_idx * args.segment_size
                end_idx = min(start_idx + args.segment_size, len(self.meta))
                
                print(f"Processing segment {segment_idx}: samples {start_idx} to {end_idx} out of {len(self.meta)}")
                self.meta = self.meta[start_idx:end_idx]

        # if args.validate:
        #     self.meta = self.meta[:100]
        self.parser = FieldParser(args)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, index):
        return self.parser.transform_with_parse(self.meta[index],self.meta_dict)



def create_datasets(args):
    train_dataset = ParseDataset(args, 'train')
    dev_dataset = ParseDataset(args, 'val')
    test_dataset = ParseDataset(args, 'test')
    return train_dataset, dev_dataset, test_dataset


disease_terms = [
            "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", 
            "Enlarged Cardiomediastinum", "Fractures", "Pleural Effusion", "Pleural Thickening", 
            "Opacity", "Pneumonia", "Pneumothorax", "Blunting", 
            "Calcification", "Emphysema", "Granuloma", "Hernia", 
            "Scoliosis", "Tortuous Aorta", "Vascular Congestion", "Abdominal Diseases", "Sternotomy", 
            "Low Lung Volume", "Nodules", "Scarring", "Hyperinflation", 
            "Degenerative Changes", "Markings", "Elevated Diaphragm", "Devices", "Other Disease"
        ] # 30

view_prompts = {
            ('PA',): "Single PA view. ",
            ('AP',): "Single AP view. ",
            ('LATERAL',): "Single lateral view. ",
            ('AP', 'LATERAL'): "AP and lateral views. ",
            ('LATERAL', 'PA'): "PA and lateral views. ",
            ('AP', 'PA'): "AP and PA views. ",
            ('AP', 'LATERAL', 'PA'): "AP, PA and lateral views. "
        }


region_terms = [
    "lung", "left lung", "right lung", "left upper lobe", "right upper lobe",
    "left lower lobe", "right lower lobe", "right mid lobe", "mediastinum", 
    "upper mediastinum", "lower mediastinum", "costophrenic angle", 
    "left costophrenic angle", "right costophrenic angle", "hemidiaphragm", 
    "left hemidiaphragm", "right hemidiaphragm", "bone", "clavicle", 
    "left clavicle", "right clavicle", "sternum", "rib", "spine", "trachea", 
    "heart", "hilar", "pleura", "vessel", "pulmonary arteries", 
    "pulmonary vascular", "aorta", "svc", "abdomen"
]  # 34

severity_terms = [
    "mild", "mildly", "minimal", "minimally", "small", "trace", "minor", 
    "subtle", "moderate", "moderately", "small to moderate", 
    "mild-to-moderate", "severe", "severely", "marked", "markedly", 
    "pronounced", "extensive", "massive", "advanced", "substantial",
    "moderate to severe", "moderate to large", 
]  # 23

adjust_severity_term = [
    "mild", "mild-to-moderate", "moderate", "moderate to severe", "severe", "extensive"
]  # 6

probability_term = [
    "positive", "probable", "likely", "suggestive", "consistent", "may", "could", "potential", "might", 
    "possible", "questionable","indeterminate", "not exclude", "unlikely", "doubtful", "equivocal", 
    "nonspecific", "no"
]  # 18

adjust_probability_term = [
    "may", "no"
]


tag_to_region_map = [0, 2, 0, 0, 2, 6, 0, 1, 0, 0, 0, 1, 4, 0, 0, 7, 6, 4, 5, 8, 6, 0, 0, 0, 0, 6, 0, 7]
overall_structure_terms = [
    'lung', 'pleura', 'cardiomediastinum', 'trachea', 'vessel', 'hilar', 'bones', 'diaphragm', 'abdomen'
]
