#!/usr/bin/env python
"""
Validation script for CACoT medical image captioning model.

This script allows running validation on a single checkpoint file without retraining.
The checkpoint file path must be provided as a command line argument.
"""

import os
import argparse
import json
from typing import List, Optional, Union

import torch
import torch.distributed as dist
from dotenv import load_dotenv
from lightning.pytorch import seed_everything

from config import parser as base_parser, get_device_count, get_result_dir, update_args_from_yaml
from dataset.data_module_multiviews import DataModule
from models.CACoT import CACoT
import lightning.pytorch as pl


def setup_seed(seed: int) -> None:
    """
    Set up random seeds for reproducibility.
    
    Args:
        seed: Random seed value to use for all random number generators.
    """
    # Set numpy and random seeds
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)
    
    # Set Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # Set PyTorch seeds
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU training
    torch.manual_seed(seed)
    
    # Enable deterministic algorithms
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False


def get_model_paths() -> tuple[str, str]:
    """
    Get model paths from environment variables.
    
    Returns:
        tuple: (vision_model_path, llama_model_path)
        
    Raises:
        ValueError: If required environment variables are not set.
    """
    vision_model_path = os.getenv("SWIN_BASE_PATCH4_WINDOW7_224_PATH")
    llama_model_path = os.getenv("LLAMA_3_2_3B_INSTRUCT_PATH")
    
    if not vision_model_path:
        raise ValueError(
            "SWIN_BASE_PATCH4_WINDOW7_224_PATH environment variable is not set. "
            "Please configure it in your .env file."
        )
    if not llama_model_path:
        raise ValueError(
            "LLAMA_3_2_3B_INSTRUCT_PATH environment variable is not set. "
            "Please configure it in your .env file."
        )
    
    return vision_model_path, llama_model_path


def configure_validation_args(args) -> None:
    """
    Configure validation-specific arguments.
    
    Args:
        args: Argument namespace to configure.
    """
    # Get data directory from environment if not set in config
    if not args.base_dir:
        base_dir = os.getenv("MIMIC_FILE_DIR")
        if not base_dir:
            raise ValueError(
                "MIMIC_FILE_DIR environment variable is not set and base_dir not in config. "
                "Please configure it in your .env file or config.yaml."
            )
        args.base_dir = base_dir
    
    # Set validation-specific configurations
    args.savedmodel_path = args.result_dir if args.result_dir else get_result_dir(args.project, args.version)
    
    # Set devices if not specified
    if not args.devices:
        args.devices = get_device_count()
    
    # Force validation mode
    args.validate = True
    args.test = False


def validate_checkpoint_file(checkpoint_file: str) -> bool:
    """
    Validate that the checkpoint file exists and has the correct extension.
    
    Args:
        checkpoint_file: Path to the checkpoint file to validate.
        
    Returns:
        True if the file is valid, False otherwise.
    """
    if not os.path.isfile(checkpoint_file):
        print(f"Error: {checkpoint_file} does not exist.")
        return False
    
    if not checkpoint_file.endswith('.pth'):
        print(f"Error: {checkpoint_file} is not a .pth file.")
        return False
    
    return True


def extract_epoch_step_from_filename(checkpoint_file: str) -> tuple[int, int]:
    """
    Extract epoch and step information from checkpoint filename.
    
    Args:
        checkpoint_file: Path to the checkpoint file.
        
    Returns:
        tuple: (epoch, step) extracted from filename, defaults to (0, 0) if not found.
    """
    import re
    
    filename = os.path.basename(checkpoint_file)
    
    # Try to match pattern: checkpoint_epoch{number}_step{number}_...
    pattern = r'checkpoint_epoch(\d+)_step(\d+)_'
    match = re.search(pattern, filename)
    
    if match:
        epoch = int(match.group(1))
        step = int(match.group(2))
        return epoch, step
    
    # If pattern not found, return defaults
    print(f"Warning: Could not extract epoch/step from filename: {filename}")
    return 0, 0


def run_validation(args, checkpoint_file: str) -> None:
    """
    Run validation on a specific checkpoint file.
    
    Args:
        args: Parsed command line arguments.
        checkpoint_file: Path to the checkpoint file to validate.
    """
    print(f"Running validation on checkpoint: {checkpoint_file}")
    
    # Initialize data module
    dm = DataModule(args)
    
    # Create trainer
    # Handle GPU selection
    if args.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids
        devices = len(args.gpu_ids.split(','))
    else:
        devices = args.devices  # None means use all available GPUs
    
    trainer = pl.Trainer(
        devices=devices,
        num_nodes=args.num_nodes,
        strategy=args.strategy,
        accelerator=args.accelerator,
        precision=args.precision,
        limit_val_batches=args.limit_val_batches,
        num_sanity_val_steps=args.num_sanity_val_steps,
    )
    
    # Get model paths and update args
    vision_model_path, llama_model_path = get_model_paths()
    args.vision_model = vision_model_path
    args.llama_model = llama_model_path
    
    # Update checkpoint path
    args.ckpt_file = checkpoint_file
    
    # Initialize model and load checkpoint manually
    model = CACoT(args)
    
    # Load checkpoint state dict and extract epoch/step info
    try:
        # Try loading as a standard PyTorch checkpoint
        checkpoint = torch.load(checkpoint_file, map_location='cpu')
        
        # Extract epoch and step from checkpoint content first
        epoch = checkpoint.get('epoch', 0)
        step = checkpoint.get('step', 0)
        
        # If not found in checkpoint content, try to extract from filename
        if epoch == 0 and step == 0:
            epoch, step = extract_epoch_step_from_filename(checkpoint_file)
        
        # Note: trainer.current_epoch and global_step are read-only properties
        # We'll store the epoch/step info in the model instead
        
        print(f"Loaded checkpoint from epoch {epoch}, step {step}")
        
        # Check if the checkpoint contains a 'model' or 'state_dict' key
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # Assume the checkpoint is just the state dict
            state_dict = checkpoint
            
        # Load state dict into model
        model.load_state_dict(state_dict, strict=False)
        
        # Set the loaded epoch and step in the model for proper checkpoint saving
        model.loaded_epoch = epoch
        model.loaded_step = step
        
        print(f"Successfully loaded checkpoint from {checkpoint_file}")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return
    
    # Run validation
    trainer.validate(model, datamodule=dm)
    
    # Clean up
    torch.cuda.empty_cache()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def parse_args():
    """
    Parse command line arguments specific to validation.
    
    Returns:
        Parsed arguments.
    """
    # Start with the base parser
    parser = base_parser
    
    # Add validation-specific arguments
    parser.add_argument(
        '--checkpoint_file',
        type=str,
        help='Path to a single checkpoint file (.pth)'
    )
    parser.add_argument(
        '--result_dir',
        type=str,
        default=None,
        help='Directory to save validation results'
    )
    
    # Config argument is already added in config.py
    
    return parser.parse_args()


def main():
    """Main entry point for the validation script."""
    # Load environment variables
    load_dotenv()
    
    # Get seed from environment
    seed = int(os.getenv("SEED", 66))
    
    # Set up seeds and clear cache
    torch.cuda.empty_cache()
    seed_everything(seed, workers=True)
    setup_seed(seed)
    
    # Parse arguments
    args = parse_args()
    
    # Load configuration from YAML if specified
    if args.config:
        print(f"Loading configuration from {args.config}")
        args = update_args_from_yaml(args, args.config)
    
    # Get project and version information
    project = args.project
    version = args.version
    
    # Configure arguments
    args.dataset = args.dataset
    
    # Validate checkpoint file
    if not validate_checkpoint_file(args.checkpoint_file):
        print("Invalid checkpoint file. Exiting.")
        return
    
    # Configure validation-specific arguments
    configure_validation_args(args)
    
    # Create result directory if it doesn't exist
    os.makedirs(args.savedmodel_path, exist_ok=True)
    
    # Print configuration
    print(f"Dataset: {args.dataset}")
    print(f"Annotation file: {args.annotation}")
    print(f"Result directory: {args.savedmodel_path}")
    print(f"Checkpoint file: {args.checkpoint_file}")
    
    # Set seeds again before validation
    seed_everything(seed, workers=True)
    
    # Run validation
    run_validation(args, args.checkpoint_file)
    print(f"Validation completed for {args.checkpoint_file}")


if __name__ == '__main__':
    main()
