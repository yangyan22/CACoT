"""
Training script for CACoT medical image captioning model.

This module provides the main training pipeline for the CACoT model,
including data loading, model initialization, training, validation, and testing.
"""

import os
import random
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from dotenv import load_dotenv
from lightning.pytorch import seed_everything
from pprint import pprint

from config import parser, get_device_count, get_save_dir, update_args_from_yaml
from dataset.data_module_multiviews import DataModule
from lightning_tools.callbacks import add_callbacks
from models.CACoT import CACoT
import lightning.pytorch as pl


def setup_seed(seed: int) -> None:
    """
    Set up random seeds for reproducibility.
    
    Args:
        seed: Random seed value to use for all random number generators.
    """
    # Set numpy and random seeds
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


def configure_training_args(args) -> None:
    """
    Configure training-specific arguments.
    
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
    
    # Set training-specific configurations
    if not hasattr(args, 'savedmodel_path') or not args.savedmodel_path:
        args.savedmodel_path = get_save_dir(args.project, args.version)
    
    # Set devices if not specified
    if not args.devices:
        args.devices = get_device_count()
    
    # ids_path is provided via CLI or config; keep whatever was set


def train(args) -> None:
    """
    Main training function.
    
    Args:
        args: Parsed command line arguments.
    """
    # Initialize data module and callbacks
    dm = DataModule(args)
    callbacks = add_callbacks(args)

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
        val_check_interval=args.val_check_interval,
        limit_val_batches=args.limit_val_batches,
        max_epochs=args.max_epochs,
        num_sanity_val_steps=args.num_sanity_val_steps,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=callbacks["callbacks"],
        logger=callbacks["loggers"]
    )
    
    # Get model paths and update args
    vision_model_path, llama_model_path = get_model_paths()
    args.vision_model = vision_model_path
    args.llama_model = llama_model_path
    
    # Initialize model
    if args.ckpt_file is not None:
        model = CACoT.load_from_checkpoint(
            args.ckpt_file, 
            strict=False, 
            args=args, 
            map_location='cpu'
        )
    else:
        model = CACoT(args)

    # Run training, validation, or testing
    if args.test:
        trainer.test(model, datamodule=dm)
    elif args.validate:
        trainer.validate(model, datamodule=dm)
    else:
        trainer.fit(model, datamodule=dm)


def main() -> None:
    """Main entry point for the training script."""
    # Load environment variables
    load_dotenv()
    
    # Get seed from environment
    seed = int(os.getenv("SEED", 66))
    
    # Set up seeds and clear cache
    torch.cuda.empty_cache()
    seed_everything(seed, workers=True)
    setup_seed(seed)
    
    # Parse arguments
    args = parser.parse_args()
    
    # Load configuration from YAML if specified
    if args.config:
        print(f"Loading configuration from {args.config}")
        args = update_args_from_yaml(args, args.config)
    
    # Get project and version information
    project = args.project
    version = args.version
    savepath = get_save_dir(project, version)
    
    # Create save directory if it doesn't exist
    if not os.path.exists(savepath):
        os.makedirs(savepath)
        print(f"Folder '{savepath}' created.")
    else:
        print(f"Folder '{savepath}' already exists.")
    
    # Configure arguments
    args.dataset = args.dataset
    
    # Configure training-specific arguments
    configure_training_args(args)
    
    # Create save directory
    os.makedirs(args.savedmodel_path, exist_ok=True)
    
    # Print configuration
    pprint(vars(args))
    
    # Set seeds again before training
    seed_everything(seed, workers=True)
    
    # Check if we should use segmented testing
    if args.test and args.segment_size > 0:
        # Import here to avoid circular imports
        from segment_manager import run_segmented_test
        run_segmented_test(args)
    else:
        # Start training or regular testing
        train(args)
    
    # Clean up distributed processes
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
