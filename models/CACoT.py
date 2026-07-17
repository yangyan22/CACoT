import os
import json
import torch
import torch.nn as nn
import lightning.pytorch as pl
from transformers import LlamaForCausalLM, LlamaTokenizer, AutoTokenizer, AutoModelForCausalLM
from evalcap.bleu.bleu import Bleu
from evalcap.rouge.rouge import Rouge
from evalcap.cider.cider import Cider
from evalcap.meteor.meteor import Meteor
from transformers import SwinModel
from lightning_tools.optim import config_optimizer
from peft import get_peft_model, LoraConfig, TaskType
import pdb
import torch.distributed as dist
import numpy as np
import pandas as pd
from radgraph import RadGraph,F1RadGraph
from score.extract import Extract





class CACoT(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.save_hyperparameters(args)
        print(f'Loading vision encoder:{args.vision_model}')
        self.visual_encoder = SwinModel.from_pretrained(args.vision_model)
        if args.vis_use_lora:
            peft_config_visual = LoraConfig(
                                    r=args.vis_r,
                                    lora_alpha=args.vis_alpha,
                                    target_modules=["query", "value"],
                                    lora_dropout=args.lora_dropout,
                                    bias="none",
                                    modules_to_save=["classifier"],
                                )
            self.visual_encoder = get_peft_model(self.visual_encoder, peft_config_visual)
            self.visual_encoder.print_trainable_parameters()
            print('Loading vision encoder with LoRA -- Done')
            
        elif args.freeze_vm:
            for name, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            print(f'Loading Frozen vision encoder:{args.vision_model} -- Done')
        else:
            print(f'Loading Trainable vision encoder:{args.vision_model} -- Done')
        print('Loading Llama')
        self.llama_tokenizer = AutoTokenizer.from_pretrained(args.llama_model)
        # self.llama_tokenizer.pad_token_id = 0
        self.llama_tokenizer.pad_token_id = 128004
        self.llama_tokenizer.pad_token = '<|finetune_right_pad_id|>' 
        self.llama_model = AutoModelForCausalLM.from_pretrained(args.llama_model, torch_dtype=torch.bfloat16, trust_remote_code=True)
        self.llama_model.generation_config.pad_token_id = self.llama_tokenizer.pad_token_id
        self.embed_tokens = self.llama_model.get_input_embeddings()
        
        if args.llm_use_lora:
            self.embed_tokens = self.llama_model.get_input_embeddings()
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM, inference_mode=False, r=args.llm_r, lora_alpha=args.llm_alpha, lora_dropout=args.lora_dropout
            )
            self.llama_model = get_peft_model(self.llama_model, peft_config)
            self.llama_model.print_trainable_parameters()
            print('Loading Llama LoRA Done')         
        else:
            self.embed_tokens = self.llama_model.get_input_embeddings()
            for name, param in self.llama_model.named_parameters():
                param.requires_grad = False
            print('Loading Llama Done')

        self.llama_proj = nn.Linear(self.visual_encoder.num_features, self.llama_model.config.hidden_size)
        self.layer_norm = nn.LayerNorm(self.llama_model.config.hidden_size)
        self.end_sym = args.end_sym
      
        self.prompt = "Generate a detailed chest X-ray report as a radiologist." # 'Please generate a radiology report that includes detailed reasoning chains, following an ordered diagnostic workflow based on anatomical structures. For each structure, provide a five-step reasoning process.'
        self.val_step_outputs = []
        self.val_step_ref = []
        self.val_step_ids = []
        self.test_step_outputs = []
        self.val_score = 0.0
        self.average_entropy_per_sample = []
        
        # Store loaded checkpoint epoch and step info
        self.loaded_epoch = 0
        self.loaded_step = 0

        if args.delta_file is not None:
            state_dict = torch.load(args.delta_file, map_location=torch.device(f'cuda:{torch.cuda.current_device()}'))['model']
            self.load_state_dict(state_dict=state_dict, strict=False)
            print(f'Load checkpoint from {args.delta_file}')

        self.fusion = nn.MultiheadAttention(self.visual_encoder.num_features, 8, batch_first=True)
        
    def score(self, ref, hypo):
        """
        ref, dictionary of reference sentences (id, sentence)
        hypo, dictionary of hypothesis sentences (id, sentence)
        score, dictionary of scores
        """
        scorers = [
            (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
            (Rouge(), "ROUGE_L"),
            (Cider(), "CIDEr")
        ]
        final_scores = {}
        for scorer, method in scorers:
            score, scores = scorer.compute_score(ref, hypo)
            if type(score) == list:
                for m, s in zip(method, score):
                    final_scores[m] = s
            else:
                final_scores[method] = score
        return final_scores

    def encode_img(self, images, bs):
        device = images.device   # [bs,3,3,224,224]
        image_embed = self.visual_encoder(images.view(-1, 3, 224, 224))['last_hidden_state'].to(device)
        image_embed = image_embed.view(bs, 3, 49, 1024)
        start_idx = 0
        count = 3
        new_image_embeds = self.fuse_and_sum(image_embed, start_idx, count)
        inputs_llama = self.llama_proj(new_image_embeds)
        atts_llama = torch.ones(inputs_llama.size()[:-1], dtype=torch.long).to(image_embed.device)

        return inputs_llama, atts_llama

    def fuse_and_sum(self, embeds, start_idx, count):
        new_embed = None
        for i in range(start_idx, start_idx + count):
            for j in range(i + 1, start_idx + count): 
            
                fusion_embed = self.fusion(embeds[:, i, :, :] , embeds[:, j, :, :], embeds[:, j, :, :])[0]
                reverse_fusion_embed = self.fusion(embeds[:, j, :, :], embeds[:, i, :, :], embeds[:, i, :, :])[0]
                if new_embed == None:
                    new_embed = fusion_embed + reverse_fusion_embed
                else:
                    new_embed = new_embed + fusion_embed + reverse_fusion_embed
        
        for i in range(start_idx, start_idx + count):
            if new_embed is None :
                new_embed = embeds[:, i, :, :]
            else:
                new_embed += embeds[:, i, :, :]
            
        return new_embed if new_embed is not None else embeds[start_idx]


    def prompt_wrap(self, img_embeds, atts_img):
        prompt=f'Human: <Img><ImageHere></Img> {self.prompt} Assistant:'
        batch_size = img_embeds.shape[0]
        p_before, p_after = prompt.split('<ImageHere>')
        p_before_tokens = self.llama_tokenizer(
            p_before, return_tensors="pt", add_special_tokens=False).to(img_embeds.device)
        p_after_tokens = self.llama_tokenizer(
            p_after, return_tensors="pt", add_special_tokens=False).to(img_embeds.device)
        p_before_embeds = self.embed_tokens(p_before_tokens.input_ids).expand(batch_size, -1, -1)
        p_after_embeds = self.embed_tokens(p_after_tokens.input_ids).expand(batch_size, -1, -1)
        wrapped_img_embeds = torch.cat([p_before_embeds, img_embeds, p_after_embeds], dim=1)
        wrapped_atts_img = atts_img[:, :1].expand(-1, wrapped_img_embeds.shape[1])
        return wrapped_img_embeds, wrapped_atts_img

    def forward(self, samples):
        image = samples["images"]
        bs = image.shape[0]
        img_embeds, atts_img = self.encode_img(image, bs)
        img_embeds = self.layer_norm(img_embeds)
        img_embeds, atts_img = self.prompt_wrap(img_embeds, atts_img)
        self.llama_tokenizer.padding_side = "right"
        text = [t + self.end_sym for t in samples["input_text"]]
        to_regress_tokens = self.llama_tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.hparams.max_length,
            add_special_tokens=False
        ).to(image[0].device)

        targets = to_regress_tokens.input_ids.masked_fill(
            to_regress_tokens.input_ids == self.llama_tokenizer.pad_token_id, -100
        )

        empty_targets = (
            torch.ones([atts_img.shape[0], atts_img.shape[1]+1],
                       dtype=torch.long).to(image[0].device).fill_(-100)  # plus one for bos
        )
        targets = torch.cat([empty_targets, targets], dim=1)

        bos = torch.ones([bs, 1],
                         dtype=to_regress_tokens.input_ids.dtype,
                         device=to_regress_tokens.input_ids.device) * self.llama_tokenizer.bos_token_id
        bos_embeds = self.embed_tokens(bos)
        atts_bos = atts_img[:, :1]

        to_regress_embeds = self.embed_tokens(to_regress_tokens.input_ids)
        inputs_embeds = torch.cat([bos_embeds, img_embeds, to_regress_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, atts_img, to_regress_tokens.attention_mask], dim=1)

        outputs = self.llama_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            labels=targets,
        )
        loss = outputs.loss
        return {"loss": loss}

    def training_step(self, batch, batch_idx):
        result = self(batch)
        self.log_dict(result, prog_bar=True)
        return result

    def save_checkpoint(self, eval_res):
        # Use loaded epoch/step if available (for validation), otherwise use trainer's values
        if hasattr(self, 'loaded_epoch') and hasattr(self, 'loaded_step') and (self.loaded_epoch > 0 or self.loaded_step > 0):
            current_epoch, global_step = self.loaded_epoch, self.loaded_step
        else:
            current_epoch, global_step = self.trainer.current_epoch, self.trainer.global_step
            
        param_grad_dic = {
            k: v.requires_grad for (k, v) in self.named_parameters() if v.requires_grad
        }
        state_dict = self.state_dict()
        for k in list(state_dict.keys()):
            if k not in param_grad_dic.keys():
                del state_dict[k]
        save_obj = {
            "model": state_dict,
            "config": self.hparams,
            "epoch": current_epoch,
            "step":global_step
        }
        os.makedirs(os.path.join(self.hparams.savedmodel_path, 'checkpoints'), exist_ok=True)
        save_to = os.path.join(
            self.hparams.savedmodel_path, 'checkpoints',
            "checkpoint_epoch{}_step{}_bleu{:3f}_cider{:3f}.pth".format(current_epoch, global_step, eval_res['Bleu_4'], eval_res['CIDEr']),
        )
        self.print("Saving checkpoint at step {} to {}.".format(global_step, save_to))
        torch.save(save_obj, save_to)
    

  
    
    def validation_step(self, samples, batch_idx):
        
        self.llama_tokenizer.padding_side = "right"
        to_regress_tokens = self.llama_tokenizer(  
            samples['input_text'],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.hparams.max_length,
            add_special_tokens=False
        )
        
        image = samples["images"]
        bs = image.shape[0]
        img_embeds, atts_img = self.encode_img(image, bs)
        img_embeds = self.layer_norm(img_embeds)

        img_embeds, atts_img = self.prompt_wrap(img_embeds, atts_img)

        bos = torch.ones([bs, 1],
                         dtype=atts_img.dtype,
                         device=atts_img.device) * self.llama_tokenizer.bos_token_id
        bos_embeds = self.embed_tokens(bos)
        atts_bos = atts_img[:, :1]

        inputs_embeds = torch.cat([bos_embeds, img_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, atts_img], dim=1)
        inputs_embeds = inputs_embeds.to(torch.bfloat16)
        outputs = self.llama_model.generate(
            inputs_embeds=inputs_embeds,
            num_beams=self.hparams.beam_size,
            do_sample=self.hparams.do_sample,
            min_new_tokens=self.hparams.min_new_tokens,
            max_new_tokens=self.hparams.max_new_tokens,
            repetition_penalty=self.hparams.repetition_penalty,
            length_penalty=self.hparams.length_penalty,
            temperature=self.hparams.temperature,
        )

        self.val_step_outputs.append(outputs)
        self.val_step_ref.append(samples["input_text"])
        self.val_step_ids.append(self.pad_and_convert_to_tensor(samples["id"]))
        return [outputs, to_regress_tokens["input_ids"], self.pad_and_convert_to_tensor(samples["id"])]
    
    def truncate_texts(self, input_texts, max_tokens=150):
        truncated_texts = []
        for text in input_texts:
            tokens = text.split()
            truncated_tokens = tokens[:max_tokens]
            truncated_text = ' '.join(truncated_tokens)
            truncated_texts.append(truncated_text)
        
        return truncated_texts
    
    def pad_and_convert_to_tensor(self, id_list, max_length=50):
        # Convert each string ID to bytes and pad to max_length
        byte_ids = [s.encode('utf-8') for s in id_list]
        padded_ids = [b.ljust(max_length, b'\0') for b in byte_ids]
        return torch.tensor([list(b) for b in padded_ids], dtype=torch.uint8)
    
    def convert_bytes_to_string(self, byte_list):
        byte_string = bytes(byte_list)
        stripped_string = byte_string.rstrip(b'\0')
        decoded_string = stripped_string.decode('utf-8')
        return decoded_string
    
    def decode(self, output_token):  # Test Only
        if output_token[0] == 128000:  # some users find that there is a start token <s> at the beginning. remove it
            output_token = output_token[1:]
        output_text = self.llama_tokenizer.decode(output_token, skip_special_tokens=True)

        return output_text
        

    def setup_distributed(self):
        if not dist.is_initialized():
            dist.init_process_group(backend='gloo')  # Initialize with gloo for CPU

    def merge(self,outputs):
        if dist.is_initialized():
            all_rank_outputs = [None for _ in range(dist.get_world_size())]    
            dist.all_gather_object(all_rank_outputs,outputs)
            outputs = [x for y in all_rank_outputs for x in y] ## all_rank_output[i]: i-th batch output 
        single_batch_output_cnt = len(outputs[0])
        ret = [[] for _ in range(single_batch_output_cnt)]
        for idx in range(single_batch_output_cnt):
            for batch in outputs:
                ret[idx].append(batch[idx])
        return ret
    
    def on_validation_epoch_end(self):
        self.setup_distributed()
        self.trainer.strategy.barrier()
        gathered_outputs = self.merge(self.val_step_outputs)
        gathered_ref = self.merge(self.val_step_ref)
        gathered_ids = self.merge(self.val_step_ids)
        gathered_outputs =  [item for sublist in gathered_outputs for item in sublist]
        gathered_ref = [item for sublist in gathered_ref for item in sublist]
        gathered_ids = [item for sublist in gathered_ids for item in sublist]
        
        if self.trainer.is_global_zero:
            ref, hypo, ids = gathered_ref, gathered_outputs, gathered_ids
            hypo = [self.decode(i) for i in hypo]
            hypo = [ i.replace('\n', ' ') for i in hypo]
            hypo = [ i.replace('  ', ' ') for i in hypo]
            ids = [self.convert_bytes_to_string(i) for i in ids]
            refs = {k: [v] for k, v in zip(ids, ref)}
            hypos = {k: [v] for k, v in zip(ids, hypo)} 

            eval_res = self.score(ref=refs, hypo=hypos)
            self.log_dict(eval_res, sync_dist=True, logger=True, rank_zero_only=True)

            result_folder = os.path.join(self.hparams.savedmodel_path, 'result')
            os.makedirs(result_folder, exist_ok=True)
            
            # Use loaded epoch/step if available (for validation), otherwise use trainer's values
            if hasattr(self, 'loaded_epoch') and hasattr(self, 'loaded_step') and (self.loaded_epoch > 0 or self.loaded_step > 0):
                current_epoch, global_step = self.loaded_epoch, self.loaded_step
            else:
                current_epoch, global_step = self.trainer.current_epoch, self.trainer.global_step
                
            json.dump(hypos, open(os.path.join(result_folder, f"result_{current_epoch}_{global_step}" + '.json'), 'w'))
            json.dump(refs, open(os.path.join(result_folder, f'refs_{current_epoch}_{global_step}.json'), 'w'))
            self.print(eval_res)

            self.val_step_outputs.clear()
            self.val_step_ids.clear()
            self.val_step_ref.clear()
            self.save_checkpoint(eval_res)
            torch.cuda.empty_cache()
            
    

    def test_step(self, samples, batch_idx):  # test 过程
        self.llama_tokenizer.padding_side = "right"
        to_regress_tokens = self.llama_tokenizer(   
            samples['input_text'],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.hparams.max_length,
            add_special_tokens=False
        )

        image = samples["images"]
        bs = image.shape[0]
        img_embeds, atts_img = self.encode_img(image,bs)
        img_embeds = self.layer_norm(img_embeds)

        img_embeds, atts_img = self.prompt_wrap(img_embeds, atts_img)

        bos = torch.ones([bs, 1],
                         dtype=atts_img.dtype,
                         device=atts_img.device) * self.llama_tokenizer.bos_token_id
        bos_embeds = self.embed_tokens(bos)
        atts_bos = atts_img[:, :1]

        inputs_embeds = torch.cat([bos_embeds, img_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, atts_img], dim=1)
        inputs_embeds = inputs_embeds.to(torch.bfloat16)
        outputs = self.llama_model.generate(
            inputs_embeds=inputs_embeds,
            num_beams=self.hparams.beam_size,
            do_sample=self.hparams.do_sample,
            min_new_tokens=self.hparams.min_new_tokens,
            max_new_tokens=self.hparams.max_new_tokens,
            repetition_penalty=self.hparams.repetition_penalty,
            length_penalty=self.hparams.length_penalty,
            temperature=self.hparams.temperature,
            return_dict_in_generate=True,
            output_scores=True
        )

        self.val_step_outputs.append(outputs.sequences if self.hparams.calculate_entropy else outputs)
        self.val_step_ref.append(samples["input_text"])
        self.val_step_ids.append(self.pad_and_convert_to_tensor(samples["id"]))
        if self.hparams.calculate_entropy:
            average_entropy_per_sample = self.calculate_average_entropy(outputs)
            self.average_entropy_per_sample.append(average_entropy_per_sample)
        torch.cuda.empty_cache()
        return [outputs.sequences if self.hparams.calculate_entropy else outputs, to_regress_tokens["input_ids"], self.pad_and_convert_to_tensor(samples["id"])]


    def on_test_epoch_end(self):  # test 结束后
        """
        This function is called at the end of the test epoch.
        It is recommended to test on single device to ensure each sample/batch gets evaluated exactly once. This is helpful to make sure benchmarking for research papers is done the right way. Otherwise, in a multi-device setting, samples could occur duplicated when DistributedSampler is used, for eg. with strategy="ddp". It replicates some samples on some devices to make sure all devices have same batch size in case of uneven inputs.
        """
        self.setup_distributed()
        self.trainer.strategy.barrier()
        gathered_outputs = self.merge(self.val_step_outputs)
        gathered_ref = self.merge(self.val_step_ref)
        gathered_ids = self.merge(self.val_step_ids)
        gathered_outputs =  [item for sublist in gathered_outputs for item in sublist]
        gathered_ref = [item for sublist in gathered_ref for item in sublist]
        gathered_ids = [item for sublist in gathered_ids for item in sublist]
        if self.args.calculate_entropy:
            gathered_entropy = self.merge(self.average_entropy_per_sample)
            gathered_entropy = [item for sublist in gathered_entropy for item in sublist] 

        
        if self.trainer.is_global_zero:
            ref, hypo, ids = gathered_ref, gathered_outputs, gathered_ids
            hypo = [self.decode(i) for i in hypo]
            hypo = [ i.replace('\n', ' ') for i in hypo]
            hypo = [ i.replace('  ', ' ') for i in hypo]
            ids = [self.convert_bytes_to_string(i) for i in ids]
            
            
            refs = {k: [v] for k, v in zip(ids, ref)}
            hypos = {k: [v] for k, v in zip(ids, hypo)}

            eval_res = self.score(ref=refs, hypo=hypos)
            self.log_dict(eval_res, sync_dist=True, logger=True, rank_zero_only=True)

            result_folder = os.path.join(self.hparams.savedmodel_path, 'result')
            os.makedirs(result_folder, exist_ok=True)
            
            # Use loaded epoch/step if available (for validation), otherwise use trainer's values
            if hasattr(self, 'loaded_epoch') and hasattr(self, 'loaded_step') and (self.loaded_epoch > 0 or self.loaded_step > 0):
                current_epoch, global_step = self.loaded_epoch, self.loaded_step
            else:
                current_epoch, global_step = self.trainer.current_epoch, self.trainer.global_step
                
            # Get segment index if segmentation is used
            segment_suffix = ""
            if self.args.segment_size > 0:
                segment_idx = int(os.environ.get('SEGMENT_IDX', 0))
                segment_suffix = f"_segment{segment_idx}"
            
            json.dump(hypos, open(os.path.join(result_folder, f"result_{current_epoch}_{global_step}{segment_suffix}.json"), 'w'))
            json.dump(refs, open(os.path.join(result_folder, f'refs_{current_epoch}_{global_step}{segment_suffix}.json'), 'w'))
            self.print(eval_res)
            if self.args.active_learning:
                if self.args.calculate_inconsistency:
                    self.calculate_inconsistency(ids,hypos,refs,result_folder,current_epoch,global_step,segment_suffix)
                if self.args.calculate_entropy:
                    entropy = gathered_entropy
                    self.calculate_entropy(ids,entropy,result_folder,current_epoch,global_step,segment_suffix)
            self.val_step_outputs.clear()
            self.val_step_ids.clear()
            self.val_step_ref.clear()
            # self.average_entropy_per_sample.clear()
            
    def calculate_average_entropy(self,outputs):
        logits = torch.stack(outputs.scores, dim=1)  #logits.shape [batch_size * beam_size, seq_len, vocab_size] 
        outputs_beam_indices = outputs.beam_indices # [bs,seq_len] 
        generated_ids = outputs.sequences  # [batch_size, seq_len]
        outputs_all_scores = []
        for batch_idx,beam_indices in enumerate(outputs_beam_indices): 
            outputs_scores = []
            for t,beam_indice in enumerate(beam_indices): 
                outputs_scores.append(logits[beam_indice][t])  # Save token score
            outputs_all_scores.append(outputs_scores) # Save sample score
        outputs_all_scores = torch.stack([torch.stack(scores) for scores in outputs_all_scores])
        probs = torch.softmax(outputs_all_scores, dim = -1)
        max_probs, max_indices = torch.max(probs, dim=-1)  # 每个 token 最大概率
        # Get the position of the first padding token
        target_token_id = -1  # 填充的 token id
        pos_result = []
        for i, seq in enumerate(outputs_beam_indices):
            positions = (seq == target_token_id).nonzero()
            if positions.numel() > 0: 
                pos_result.append([i, positions[0, 0].item()])
            else: 
                pos_result.append([i,len(seq)])
        position_values = [item[1] for item in pos_result]
        position_indices = torch.tensor(position_values, device=probs.device)
        range_tensor = torch.arange(max_probs.size(1), device=probs.device).unsqueeze(0)   
        mask = range_tensor < position_indices.unsqueeze(1)  # 只算填充前的最大概率的熵
        masked_probs = max_probs * mask
        sum_per_sample = -torch.sum(masked_probs * torch.log(masked_probs + 1e-9), dim=1)
        mean_per_sample = sum_per_sample / (position_indices+1e-8)  # 针对填充前的 token 加和求平均
        torch.cuda.empty_cache()  
        return mean_per_sample 
    
    def calculate_inconsistency(self,ids,hypos,refs,result_folder,current_epoch,global_step,segment_suffix=""):
        hypos = {key: Extract.results(value) for key, value in hypos.items()}
        refs = {key: Extract.refs(value) for key, value in refs.items()}
        hypos = [item[0] for item in hypos.values()]
        refs = [item[0] for item in refs.values()]
        f1radgraph = F1RadGraph(reward_level="complete", model_type="radgraph-xl")
        mean_reward, reward_list, hypothesis_annotation_lists, reference_annotation_lists = f1radgraph(hyps=hypos, refs=refs)
        results = {
            hyp_id: f1_score
            for hyp_id, f1_score in zip(ids, reward_list)
        }
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1]))
        json.dump(
            sorted_results,
            open(os.path.join(result_folder, f"consistency_{current_epoch}_{global_step}{segment_suffix}.json"), 'w'),
            indent=2  
        )    
    
    def calculate_entropy(self,ids,entropy,result_folder,current_epoch,global_step,segment_suffix=""):  # 熵的排序和保存
        if len(ids) != len(entropy):
            raise ValueError("The lengths of ids and entropy_values do not match")
        entropy_data = list(zip(ids, entropy))
        sorted_entropy_data = sorted(entropy_data, key=lambda x: x[1].item(), reverse=True)
        top_samples = [{"id": x[0], "entropy": x[1].item()} for x in sorted_entropy_data]
        # top_ids = [x[0].item() if isinstance(x[0], torch.Tensor) else x[0] for x in sorted_entropy_data[:top_n]]
        json.dump(
            top_samples,
            open(os.path.join(result_folder, f"entropy_{current_epoch}_{global_step}{segment_suffix}.json"), 'w'),
            indent=2  
        )    
                
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate, eps=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.hparams.max_epochs, eta_min=1e-6)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def get_progress_bar_dict(self):
        # don't show the version number
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        return items


# 向后兼容旧 checkpoint 中的类名
CoTRAL = CACoT

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer):
        optimizer.zero_grad()
    