"""
Segment Manager for CACoT testing.

This module provides functionality for automatic segmentation and merging
of test results when processing large datasets.
"""

import os
import json
import glob
import argparse
import subprocess
from pathlib import Path


def count_samples_in_file(file_path):
    """Count the number of samples in a JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return len(data)


def merge_inconsistency_files(result_folder, epoch, step):
    """
    Merge all inconsistency result files from different segments.
    
    Args:
        result_folder: Path to the folder containing result files
        epoch: Epoch number
        step: Step number
    
    Returns:
        Path to the merged file
    """
    print("Merging inconsistency files...")
    pattern = os.path.join(result_folder, f"inconsistency_{epoch}_{step}_segment*.json")
    file_paths = glob.glob(pattern)
    
    if not file_paths:
        print(f"No inconsistency files found matching pattern: {pattern}")
        return None
    
    merged_dict = {}
    for path in file_paths:
        print(f"Processing file: {path}")
        with open(path, 'r') as f:
            data = json.load(f)
            merged_dict.update(data)
    
    # Sort by inconsistency score (ascending)
    sorted_data = dict(sorted(merged_dict.items(), key=lambda item: item[1]))
    
    output_path = os.path.join(result_folder, f"inconsistency_{epoch}_{step}_merged.json")
    with open(output_path, "w") as f:
        json.dump(sorted_data, f, indent=2)
    
    print(f"Merged inconsistency file saved to: {output_path}")
    return output_path


def merge_entropy_files(result_folder, epoch, step):
    """
    Merge all entropy result files from different segments.
    
    Args:
        result_folder: Path to the folder containing result files
        epoch: Epoch number
        step: Step number
    
    Returns:
        Path to the merged file
    """
    print("Merging entropy files...")
    pattern = os.path.join(result_folder, f"entropy_{epoch}_{step}_segment*.json")
    file_paths = glob.glob(pattern)
    
    if not file_paths:
        print(f"No entropy files found matching pattern: {pattern}")
        return None
    
    merged_list = []
    for path in file_paths:
        print(f"Processing file: {path}")
        with open(path, "r") as f:
            data = json.load(f)
            merged_list.extend(data)
    
    # Sort by entropy value (descending)
    sorted_list = sorted(merged_list, key=lambda x: x["entropy"], reverse=True)
    
    output_path = os.path.join(result_folder, f"entropy_{epoch}_{step}_merged.json")
    with open(output_path, "w") as f:
        json.dump(sorted_list, f, indent=2)
    
    print(f"Merged entropy file saved to: {output_path}")
    return output_path


def run_segmented_test(args):
    """
    Run the test in segments and merge results.
    
    Args:
        args: Command line arguments
    """
    # First, get the total number of samples
    with open(args.ids_path, 'r') as f:
        total_samples = len(json.load(f))
    
    print(f"Total samples to process: {total_samples}")
    
    # Calculate number of segments
    num_segments = (total_samples + args.segment_size - 1) // args.segment_size
    print(f"Processing in {num_segments} segments of size {args.segment_size}")
    
    # Create base command
    base_cmd = ["python", "train_mimic.py"]
    for arg_name, arg_value in vars(args).items():
        if arg_name in ['segment_size', 'auto_merge']:
            continue  # Skip these as we handle them specially
        
        if isinstance(arg_value, bool):
            if arg_value:
                base_cmd.append(f"--{arg_name}")
        elif arg_value is not None:
            base_cmd.append(f"--{arg_name}")
            base_cmd.append(str(arg_value))
    
    base_cmd.append(f"--segment_size")
    base_cmd.append(str(args.segment_size))
    
    # Run each segment
    for segment_idx in range(num_segments):
        print(f"\n{'='*80}\nProcessing segment {segment_idx+1}/{num_segments}\n{'='*80}")
        
        # Set environment variable for segment index
        env = os.environ.copy()
        env["SEGMENT_IDX"] = str(segment_idx)
        
        # Run the command
        process = subprocess.Popen(base_cmd, env=env)
        process.wait()
        
        if process.returncode != 0:
            print(f"Error processing segment {segment_idx}. Return code: {process.returncode}")
            return False
    
    # Merge results if auto_merge is enabled
    if args.auto_merge:
        # We need to determine the epoch and step from the saved files
        result_folder = os.path.join(args.savedmodel_path, 'result')
        
        # Find any result file to get epoch and step
        pattern = os.path.join(result_folder, "result_*_*_segment0.json")
        result_files = glob.glob(pattern)
        
        if not result_files:
            print("No result files found for merging.")
            return False
        
        # Extract epoch and step from filename
        filename = os.path.basename(result_files[0])
        parts = filename.split('_')
        epoch = parts[1]
        step = parts[2].split('_')[0]  # Remove segment suffix
        
        # Merge inconsistency files if they exist
        if args.calculate_inconsistency:
            merge_inconsistency_files(result_folder, epoch, step)
        
        # Merge entropy files if they exist
        if args.calculate_entropy:
            merge_entropy_files(result_folder, epoch, step)
    
    return True


if __name__ == "__main__":
    # This allows the module to be run directly for merging existing results
    parser = argparse.ArgumentParser(description="Merge segmented test results")
    parser.add_argument('--result_folder', type=str, required=True, help="Path to the folder containing result files")
    parser.add_argument('--epoch', type=int, required=True, help="Epoch number")
    parser.add_argument('--step', type=int, required=True, help="Step number")
    parser.add_argument('--merge_inconsistency', action='store_true', help="Merge inconsistency files")
    parser.add_argument('--merge_entropy', action='store_true', help="Merge entropy files")
    
    args = parser.parse_args()
    
    if args.merge_inconsistency:
        merge_inconsistency_files(args.result_folder, args.epoch, args.step)
    
    if args.merge_entropy:
        merge_entropy_files(args.result_folder, args.epoch, args.step)
