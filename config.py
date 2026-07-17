"""
Configuration module for CACoT training and inference.

This module defines all command-line arguments and configuration parameters
for the CACoT model training, validation, and testing.
"""

import argparse
import os
import yaml
from typing import Any, Dict, List, Optional, Union
import torch


def create_parser() -> argparse.ArgumentParser:
    """
    Create and configure the argument parser for CACoT.
    
    Returns:
        argparse.ArgumentParser: Configured argument parser with all parameters.
    """
    parser = argparse.ArgumentParser(description="Hyper-parameters for CACoT medical image captioning model")
    
    # ========================= Project Configs ==========================
    parser.add_argument('--project', type=str, default=None, help="Project name")
    parser.add_argument('--version', type=str, default=None, help="Version name")
    
    # ========================= Dataset Configs ==========================
    parser.add_argument('--test', type=bool, default=False, help="Only run test set evaluation")
    parser.add_argument('--validate', type=bool, default=False, help="Only run validation set evaluation")
    parser.add_argument('--dataset', type=str, default='mimic_cxr', choices=['mimic_cxr', 'iu-xray'], help="Dataset to use for training/evaluation")
    parser.add_argument('--annotation', type=str, default='./assets/dataset_26w/cot_train_temporal_removed_test_original.json', help="Path to the annotation file of the dataset")
    parser.add_argument('--base_dir', type=str, default=None, help="Base directory containing the image files (or set MIMIC_FILE_DIR in .env)")
    parser.add_argument('--prefetch_factor', type=int, default=4, help="Number of batches to prefetch in data loader")
    parser.add_argument('--ids_path', type=str, default=None, help='对主动学习剩余样本计算 inconsistency, entropy')
    parser.add_argument('--use_history', type=bool, default=True, help="Whether to use historical data")

    # ========================= Model Settings ============================
    parser.add_argument('--vision_model', type=str, default='microsoft/swin-base-patch4-window7-224', help="Vision model to use for image encoding")
    parser.add_argument('--llama_model', type=str, default='meta-llama/Llama-2-7b-chat-hf', help="LLM model to use for text generation")
    parser.add_argument('--llm_r', type=int, default=16, help='Rank dimension for LLM LoRA matrices')
    parser.add_argument('--llm_alpha', type=int, default=16, help='Scaling factor for LLM LoRA')
    parser.add_argument('--vis_r', type=int, default=16, help='Rank dimension for vision LoRA matrices')
    parser.add_argument('--vis_alpha', type=int, default=16, help='Scaling factor for vision LoRA')
    parser.add_argument('--lora_dropout', type=float, default=0.1, help='Dropout rate for LoRA layers')
    parser.add_argument('--global_only', type=lambda x: (str(x).lower() == 'true'), default=False, help='Use global embedding only')
    parser.add_argument('--low_resource', type=bool, default=False, help="Enable low resource mode")
    parser.add_argument('--end_sym', type=str, default='<|eot_id|>', help="End of text symbol")
    parser.add_argument('--bert_path', type=str, default='google-bert/bert-base-uncased', help="Path to BERT model")
    
    # ========================= Training Config from training_config.py ==========================
    # Batch sizes
    parser.add_argument('--batch_size', type=int, default=4, help="Training batch size")
    parser.add_argument('--val_batch_size', type=int, default=8, help="Validation batch size")
    parser.add_argument('--test_batch_size', type=int, default=8, help="Test batch size")
    
    # Model configuration
    parser.add_argument('--freeze_vm', type=bool, default=False, help="Whether to freeze vision model")
    parser.add_argument('--vis_use_lora', type=bool, default=False, help="Whether to use LoRA for vision model")
    parser.add_argument('--llm_use_lora', type=bool, default=True, help="Whether to use LoRA for language model")
    
    # Training parameters
    parser.add_argument('--gradient_clip_val', type=float, default=1, help="Gradient clipping value")
    parser.add_argument('--max_length', type=int, default=160, help="Maximum sequence length")
    parser.add_argument('--min_new_tokens', type=int, default=100, help="Minimum number of new tokens to generate")
    parser.add_argument('--max_new_tokens', type=int, default=390, help="Maximum number of new tokens to generate")
    parser.add_argument('--repetition_penalty', type=float, default=2.0, help="Repetition penalty for text generation")
    parser.add_argument('--length_penalty', type=float, default=2.0, help="Length penalty for text generation")
    parser.add_argument('--num_workers', type=int, default=8, help="Number of workers for data loading")
    parser.add_argument('--max_epochs', type=int, default=8, help="Maximum number of training epochs")
    parser.add_argument('--limit_val_batches', type=float, default=1.0, help="Fraction of validation data to use")
    parser.add_argument('--val_check_interval', type=float, default=0.25, help="Validation check interval")
    parser.add_argument('--num_sanity_val_steps', type=int, default=2, help="Number of validation steps for sanity check")
    
    # CoT flags
    parser.add_argument('--add_views', type=bool, default=True, help="Whether to add view information")
    parser.add_argument('--add_cot', type=bool, default=True, help="Whether to add chain-of-thought reasoning")
    parser.add_argument('--add_disease', type=bool, default=True, help="Whether to add disease information")
    parser.add_argument('--add_structure', type=bool, default=True, help="Whether to add structure information")
    parser.add_argument('--structure_ordered', type=bool, default=True, help="Whether to order structures (六大类排序)")
    parser.add_argument('--add_severity', type=bool, default=True, help="Whether to add severity information")
    parser.add_argument('--add_probability', type=bool, default=True, help="Whether to add probability information")
    parser.add_argument('--use_region_priority', type=bool, default=True, help="Whether to prioritize small regions (region 内优先小区域)")
    parser.add_argument('--use_structure_priority', type=bool, default=False, help="Whether to prioritize large regions (region 内优先大区域)")
    parser.add_argument('--prob_merge', type=bool, default=True, help="Whether to merge probabilities")
    parser.add_argument('--severity_merge', type=bool, default=True, help="Whether to merge severities")
    parser.add_argument('--normal_last', type=bool, default=True, help="Whether to put normal findings last")
    
    # Active learning flags
    parser.add_argument('--calculate_entropy', type=bool, default=False, help="Whether to calculate entropy")
    parser.add_argument('--calculate_inconsistency', type=bool, default=False, help="Whether to calculate inconsistency")
    parser.add_argument('--active_learning', type=bool, default=False, help="Whether to use active learning")
    parser.add_argument('--segment_size', type=int, default=0, help="Size of data segments for batch processing (0 means no segmentation)")
    parser.add_argument('--auto_merge', type=bool, default=True, help="Automatically merge results after processing all segments")

    # ======================== SavedModel Configs ===========================
    parser.add_argument('--ckpt_file', type=str, default=None, help='上一步主动学习训练得到的 checkpoint，经过 change_checkpoint')
    parser.add_argument('--delta_file', type=str, default=None, help='Path to the delta file to load')
    parser.add_argument('--weights', type=List[float], default=[0.5, 0.5], help="Weights for ensemble scoring")
    parser.add_argument('--scorer_types', type=List[str], default=['Bleu_4', 'CIDEr'], help="Types of scorers to use for evaluation")

    # ========================= Learning Configs ==========================
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Initial learning rate')

    # ========================= Decoding Settings ==========================
    parser.add_argument('--beam_size', type=int, default=2, help="Beam size for beam search decoding")
    parser.add_argument('--do_sample', type=bool, default=False, help="Whether to use sampling for text generation")
    parser.add_argument('--no_repeat_ngram_size', type=int, default=2, help="Size of n-grams to avoid repeating")
    parser.add_argument('--num_beam_groups', type=int, default=1, help="Number of beam groups for diverse beam search")
    parser.add_argument('--diversity_penalty', type=float, default=0, help="Penalty for lack of diversity in beam search")
    parser.add_argument('--temperature', type=float, default=0, help="Temperature for sampling")

    # ====================== Pytorch Lightning ===========================
    parser.add_argument('--devices', type=int, default=None, help='Number of GPUs to use (None means use all available GPUs)')
    parser.add_argument('--gpu_ids', type=str, default=None, help='Comma-separated list of specific GPU IDs to use (e.g. "0,1,3"). Overrides --devices if provided')
    parser.add_argument('--num_nodes', type=int, default=1, help='Number of GPU nodes for distributed training')
    parser.add_argument('--accelerator', type=str, default="gpu", choices=["cpu", "gpu", "tpu", "ipu", "hpu", "mps"], help='Accelerator type to use')
    parser.add_argument('--strategy', type=str, default="deepspeed_stage_2", help='Distributed training strategy')
    parser.add_argument('--precision', type=str, default='bf16-mixed', help='Training precision (16, 32, bf16-mixed)')
    parser.add_argument('--limit_test_batches', type=float, default=1.0, help='Fraction of test dataset to check')
    parser.add_argument('--limit_train_batches', type=float, default=1.0, help='Fraction of training dataset to check')
    parser.add_argument('--every_n_train_steps', type=int, default=0, help='Save checkpoint every N training steps')
    parser.add_argument('--accumulate_grad_batches', type=int, default=4, help='Accumulate gradients over N batches before optimizer step')

    return parser


def get_device_count() -> int:
    """
    Get the number of available GPUs.
    
    Returns:
        Number of GPUs available for training.
    """
    cuda_devices = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if cuda_devices:
        return len(cuda_devices.split(','))
    return torch.cuda.device_count() if torch.cuda.is_available() else 1


def get_save_dir(project: str, version: str) -> str:
    """
    Get the save directory path based on project and version.
    
    Args:
        project: Project name
        version: Version name
        
    Returns:
        Save directory path
    """
    return f"./save/{project}/{version}"


def get_checkpoint_dir(project: str, version: str) -> str:
    """
    Get the checkpoint directory path based on project and version.
    
    Args:
        project: Project name
        version: Version name
        
    Returns:
        Checkpoint directory path
    """
    return f"{get_save_dir(project, version)}/checkpoints"


def get_result_dir(project: str, version: str) -> str:
    """
    Get the result directory path based on project and version.
    
    Args:
        project: Project name
        version: Version name
        
    Returns:
        Result directory path
    """
    return f"{get_save_dir(project, version)}/result"


def get_log_dir(project: str, version: str) -> str:
    """
    Get the log directory path based on project and version.
    
    Args:
        project: Project name
        version: Version name
        
    Returns:
        Log directory path
    """
    return f"{get_save_dir(project, version)}/logs"


def get_absolute_path(relative_path: str) -> str:
    """
    Convert relative path to absolute path.
    
    Args:
        relative_path: Relative path to convert
        
    Returns:
        Absolute path
    """
    project_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(project_root, relative_path.lstrip('./'))


def get_absolute_save_dir(project: str, version: str) -> str:
    """
    Get the absolute save directory path.
    
    Args:
        project: Project name
        version: Version name
        
    Returns:
        Absolute save directory path
    """
    return get_absolute_path(get_save_dir(project, version))


def get_absolute_checkpoint_dir(project: str, version: str) -> str:
    """
    Get the absolute checkpoint directory path.
    
    Args:
        project: Project name
        version: Version name
        
    Returns:
        Absolute checkpoint directory path
    """
    return get_absolute_path(get_checkpoint_dir(project, version))


def get_absolute_result_dir(project: str, version: str) -> str:
    """
    Get the absolute result directory path.
    
    Args:
        project: Project name
        version: Version name
        
    Returns:
        Absolute result directory path
    """
    return get_absolute_path(get_result_dir(project, version))


def load_config_from_yaml(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Dictionary containing configuration parameters
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def update_args_from_yaml(args: argparse.Namespace, config_path: str) -> argparse.Namespace:
    """
    Update command-line arguments with values from a YAML configuration file.
    
    Args:
        args: Command-line arguments
        config_path: Path to the YAML configuration file
        
    Returns:
        Updated arguments
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    config = load_config_from_yaml(config_path)
    
    # Update args with values from config
    for key, value in config.items():
        if hasattr(args, key):
            setattr(args, key, value)
    
    return args


# Create the global parser instance
parser = create_parser()

# Add config file argument
parser.add_argument('--config', type=str, default=None, 
                    help="Path to YAML configuration file (overrides command-line arguments)")