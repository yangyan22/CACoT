# CACoT

CACoT is a multimodal framework for radiology report generation on chest X-rays. It combines a Swin Transformer vision encoder with a LLaMA-based language model, structured Chain-of-Thought (CoT) supervision, and an iterative active learning pipeline to efficiently select informative training samples.

## Highlights

- **Structured CoT supervision**: Reports are augmented with view, device, anatomical region, disease, severity, and probability annotations during training.
- **Multi-view fusion**: Supports up to 3 chest X-ray views per study via multi-head attention.
- **Parameter-efficient fine-tuning**: LoRA adapters on the LLM (and optionally the vision encoder).
- **Active learning**: Iteratively selects ~10% of the candidate pool per round using token-level entropy and RadGraph-based inconsistency scores.
- **Scalable inference**: Segment-based testing and automatic result merging for large unlabeled pools.

## Project Structure

```
CACoT/
├── train_mimic.py              # Main training / validation / testing entry point
├── val_mimic.py                # Single-checkpoint validation
├── batch_validate.py           # Batch validation over a checkpoint folder
├── segment_manager.py          # Segmented AL inference and result merging
├── score.py                    # Combined AL score (entropy + inconsistency)
├── merge.py                    # Merge segmented AL result files
├── change_checkpoint.py        # Convert custom .pth to Lightning format
├── extract_data.py             # Subsample training annotations
├── filtered_data_cut_short.py  # Build AL candidate pool
├── config.py                   # CLI arguments and path helpers
├── configs/default_config.yaml # Default hyperparameters
├── models/CACoT.py             # Core model (Swin + LLaMA + LoRA)
├── dataset/                    # Data loading and CoT construction
├── lightning_tools/            # Callbacks and optimizer config
├── evalcap/                    # In-training evaluation metrics
├── score/                      # Full evaluation suite (RadGraph, RaTEScore, etc.)
└── MIMIC_AL/                   # Active learning sample selection pipeline
    ├── first_step/  … fourth_step/
    └── data/                   # Per-round selected / unselected ID lists
```

## Requirements

- Python >= 3.10
- CUDA-capable GPU(s) recommended (multi-GPU via PyTorch Lightning + DeepSpeed)
- Java runtime (for METEOR / PTBTokenizer evaluation)

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note**: `torch` and `deepspeed` builds are hardware-dependent. Install the CUDA-matched PyTorch wheel from [pytorch.org](https://pytorch.org) before running `pip install -r requirements.txt` if needed.

## Environment Setup

Copy the example environment file and fill in your local paths:

```bash
cp .env.example .env
```

| Variable | Required | Description |
|----------|----------|-------------|
| `SWIN_BASE_PATCH4_WINDOW7_224_PATH` | Yes | Local path to Swin-Base vision encoder |
| `LLAMA_3_2_3B_INSTRUCT_PATH` | Yes | Local path to LLaMA-3.2-3B-Instruct |
| `MIMIC_FILE_DIR` | Yes* | Root directory of MIMIC-CXR image files |
| `SEED` | No | Random seed (default: 66) |
| `CUDA_VISIBLE_DEVICES` | No | GPU selection |

\* Can also be set via `--base_dir` or `base_dir` in the YAML config.

## Data Preparation

### 1. MIMIC-CXR Images

Download [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/) (requires PhysioNet credentialing). Images should follow the standard layout:

```
MIMIC_FILE_DIR/
└── p10/p10000032/s50414267/<image_hash>.jpg
```

### 2. Annotation File

Place the CoT-annotated JSON under `assets/dataset_26w/`:

```
assets/dataset_26w/cot_train_temporal_removed_test_original.json
```

Each split (`train`, `val`, `test`) contains samples with fields such as `id`, `image_path`, `image_paths`, `token`, `view`, `entity`, `region`, `severity`, and `probability`.

> The `assets/` directory is excluded from version control. Please obtain annotations separately or prepare them following the dataset format described above.

### 3. Pretrained Models

Download and place locally (or set HuggingFace cache paths):

- [microsoft/swin-base-patch4-window7-224](https://huggingface.co/microsoft/swin-base-patch4-window7-224)
- [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) (requires Meta license acceptance)

## Quick Start

### Training

```bash
python train_mimic.py \
  --config configs/default_config.yaml \
  --project mimic_cxr \
  --version my_experiment
```

Key flags:

| Flag | Description |
|------|-------------|
| `--config` | Load hyperparameters from YAML |
| `--project` / `--version` | Output goes to `save/<project>/<version>/` |
| `--ids_path` | Restrict training to a subset of sample IDs (for AL rounds) |
| `--active_learning` | Enable active learning mode |
| `--calculate_entropy` | Compute token-level entropy during testing |
| `--calculate_inconsistency` | Compute RadGraph F1 inconsistency during testing |
| `--segment_size` | Process large pools in segments (0 = no segmentation) |
| `--test` / `--validate` | Run test or validation only |

### Validation

```bash
python val_mimic.py \
  --checkpoint_file save/mimic_cxr/my_experiment/checkpoints/epoch0-step1000.pth \
  --result_dir save/mimic_cxr/my_experiment/result
```

### Batch Validation

```bash
python batch_validate.py save/mimic_cxr/my_experiment/checkpoints/
```

### Evaluation

```bash
cd score
python test.py --project mimic_cxr --version my_experiment
```

Metrics include BLEU, ROUGE, CIDEr, METEOR, RadGraph F1, and RaTEScore.

## Active Learning Pipeline

The AL workflow iteratively expands the labeled set by ~10% of the candidate pool per round.

```
[Prep] filtered_data_cut_short.py
  └─ Filter candidate pool (token length > 30, exclude "rotation")
       → MIMIC_AL/data/filtered/all_train_ids_cut_short30_rotation.json

[Step 1] MIMIC_AL/first_step/step1.py
  └─ Random 10% initial selection
       → first_step/v1_first_step_data.json (labeled)
       → first_step/v1_first_step_unselected_data.json (pool)

[Train] python train_mimic.py --ids_path <selected_ids> ...

[Score] python train_mimic.py --test True \
        --active_learning True \
        --calculate_entropy True \
        --calculate_inconsistency True \
        --ids_path <unselected_ids> \
        --segment_size 50000

[Merge] segment_manager.py (auto) or merge.py (manual)

[Combine] python score.py --result_dir save/<project>/<version>/result
  └─ combined_score = entropy + 0.1 × (1 − RadGraph_F1)

[Step 2–4] MIMIC_AL/second_step … fourth_step
  └─ Select next 10% and update labeled / unselected pools
```

### Merging Segmented Results

```bash
# Inconsistency (dict format)
python merge.py --type inconsistency \
  --input save/.../result/inconsistency_0_0_segment0.json \
           save/.../result/inconsistency_0_0_segment1.json \
  --output save/.../result/inconsistency_merged.json

# Entropy (list format)
python merge.py --type entropy \
  --input save/.../result/entropy_0_0_segment0.json \
           save/.../result/entropy_0_0_segment1.json \
  --output save/.../result/entropy_merged.json
```

### AL Step Scripts

```bash
# Step 2: merge entropy / inconsistency selections
python MIMIC_AL/second_step/step2.py --project mimic_cxr --version <al_round>

# Step 3: combined-score selection
python MIMIC_AL/third_step/step3.py

# Step 4: final-round selection
python MIMIC_AL/fourth_step/step4.py
```

## Configuration

All hyperparameters can be set via CLI or `configs/default_config.yaml`. Important defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` | 4 | Training batch size |
| `accumulate_grad_batches` | 4 | Gradient accumulation steps |
| `learning_rate` | 1e-4 | Initial learning rate |
| `max_epochs` | 8 | Training epochs |
| `llm_use_lora` | true | LoRA on language model |
| `strategy` | deepspeed_stage_2 | Distributed training strategy |
| `precision` | bf16-mixed | Mixed precision training |

Outputs are saved under:

```
save/<project>/<version>/
├── checkpoints/    # Model checkpoints
├── result/         # Generation results and AL scores
└── logs/           # TensorBoard and CSV logs
```

## Checkpoint Conversion

If you have checkpoints saved in custom `.pth` format (`model` key), convert them for Lightning loading:

```bash
python change_checkpoint.py --ckpt_dir save/mimic_cxr/my_experiment/checkpoints/
```

## Analysis Tools

```bash
# Entropy distribution visualization
python entropy_distrubution.py --input save/.../result/entropy_0_0.json

# Inconsistency distribution visualization
python inconsis_distrubution.py --input save/.../result/consistency_0_0.json
```

## Third-Party Components

This project includes evaluation code adapted from:

- [MS COCO Caption Evaluation](https://github.com/tylin/coco-caption) (BLEU, METEOR, CIDEr)
- [RadGraph](https://github.com/jbdel/RadGraph) for entity-graph F1
- [RaTEScore](https://github.com/MAGIC-AI4Med/RaTEScore) for radiology-specific scoring
- Stanford CoreNLP 3.4.1 (included JAR for tokenization)

Please review and comply with the respective licenses when using these components.

## Data & Model Licenses

- **MIMIC-CXR**: Requires PhysioNet credentialing and data use agreement.
- **LLaMA 3.2**: Subject to the [Meta Llama license](https://llama.meta.com/llama-downloads/).
- **Swin Transformer**: MIT License.
