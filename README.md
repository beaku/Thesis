# Analogical Mapping Extraction from Internet Memes

This repository contains the code, dataset, and evaluation scripts for a thesis project studying whether Vision-Language Models (VLMs) can extract the analogical structure of internet memes — mapping meme text labels to visual objects and categorising the relational logic between them.

---

## Project Overview

Internet memes communicate meaning through analogy: a text label is mapped onto a visual object, and together they form a conceptual relationship (e.g. *functional role*, *internal state*, *physical quality*). This project evaluates whether VLMs can extract these mappings in structured JSON form, and whether enriching the prompt with commonsense knowledge (via COMET-2020) improves extraction quality.

**Two knowledge-representation (KR) conditions:**
- **Baseline** — structured prompt with visual context only
- **COMET** — same prompt augmented with COMET commonsense triples

**Four models evaluated:**
- Qwen2-VL-7B-Instruct
- Qwen3-VL-7B-Instruct
- Pixtral-12B-Instruct
- Llama-4 Maverick (17B×128E MoE, via vLLM)

**Dataset:** 262 meme images across 8 templates (*Always Has Been*, *Distracted Boyfriend*, *Epic Handshake*, *Gru's Plan*, *Is This a Pigeon*, *Left Exit 12*, *Running Away Balloon*, *Woman Yelling at Cat*).

---

## Repository Structure

```
.
├── dataset/
│   ├── raw_images/          # Original meme images, organised by template
│   └── annotated_images/    # YOLOv8 + EasyOCR annotated versions
├── results/
│   ├── qwen2_baseline_kr_results.jsonl
│   ├── qwen2_comet_kr_results.jsonl
│   ├── qwen3_baseline_kr_results.jsonl
│   ├── qwen3_comet_kr_results.jsonl
│   ├── pixtral_baseline_kr_results.jsonl
│   ├── pixtral_comet_kr_results.jsonl
│   ├── maverick_baseline_kr_results.jsonl
│   ├── maverick_comet_kr_results.jsonl
│   └── modified_maverick_*.jsonl   # Prose-converted Maverick outputs
├── hpc_baseline_analogy.py  # Main inference script (all models, both KR conditions)
├── unified_evaluate.py      # Rule-based automated evaluation
├── results_evaluation.py    # Interactive manual evaluation (human scorer)
├── results_visual.py        # Generates all figures and LaTeX tables
├── thesis_env.yml           # Conda environment spec
└── .env                     # Local config (not committed — see below)
```

---

## Pipeline

```
Raw images  →  OCR + YOLO annotation  →  KR prompt construction
                                              ↓           ↓
                                         Baseline     COMET-augmented
                                              ↓           ↓
                                         VLM inference (vLLM / HF)
                                              ↓
                                     Raw output (.jsonl)
                                              ↓
                              Post-processing (Maverick prose → JSON)
                                              ↓
                              Analogical mappings { JSON }
                                    ↓              ↓
                           Automated eval     Manual eval
                                    ↓              ↓
                                Results & comparison
```

Each JSONL result entry has the structure:

```json
{
  "image_path": "Distracted_Boyfriend/Distracted_Boyfriend_001.jpg",
  "category": "Distracted_Boyfriend",
  "timestamp": "2025-01-01T12:00:00",
  "ocr_detected": [[x1, y1, x2, y2, "[TXT-1]", "ME"], ...],
  "mappings": {...},
  "llm_response": {
    "analogical_mappings": [
      {
        "text_label": "ME",
        "mapped_object": "[OBJ-3] person in blue plaid shirt",
        "relationship_category": "Functional role",
        "formal_relationship": "ME acts as the distracted agent as [OBJ-3] looks away",
        "justification": "..."
      }
    ]
  }
}
```

---

## Setup

### 1. Clone and create the environment

```bash
git clone <repo-url>
cd Thesis
conda env create -f thesis_env.yml
conda activate thesis
```

For vLLM (required for Maverick), install separately after activating the environment:

```bash
pip install vllm
```

### 2. Configure `.env`

Copy the template and fill in your values:

```bash
cp .env.example .env
```

Key variables:

```ini
HF_TOKEN=hf_...                         # Hugging Face token (for gated models)

DATASET_RAW_DIR=dataset/raw_images
DATASET_ANNOTATED_DIR=dataset/annotated_images
RESULTS_DIR=results

YOLO_MODEL_VERSION=yolov8n.pt
YOLO_CONFIDENCE_THRESHOLD=0.4
OCR_PROBABILITY_THRESHOLD=0.3

QWEN_MAX_TOKENS=512
```

---

## Running Inference

### Locally

```bash
python hpc_baseline_analogy.py --model qwen2
python hpc_baseline_analogy.py --model qwen3
python hpc_baseline_analogy.py --model pixtral
python hpc_baseline_analogy.py --model maverick   # requires vLLM
```

Each run appends to `results/<model>_baseline_kr_results.jsonl` and is **resumable** — already-processed images are skipped automatically.

To run the COMET condition, pass `--condition comet`:

```bash
python hpc_baseline_analogy.py --model qwen2 --condition comet
```

---

## Running on an HPC Cluster (SLURM)

### Environment setup on the cluster

```bash
module load 2024
module load Anaconda3/2024.06-1
module load CUDA/12.4.0

conda env create -f thesis_env.yml
conda activate thesis
pip install vllm
```

### Example SLURM job scripts

**Qwen2 / Qwen3 / Pixtral — single GPU**

```bash
#!/bin/bash
#SBATCH --job-name=meme_qwen2
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu

module load 2024 Anaconda3/2024.06-1 CUDA/12.4.0
conda activate thesis

cd $HOME/Thesis
python hpc_baseline_analogy.py --model qwen2
python hpc_baseline_analogy.py --model qwen2 --condition comet
```

**Llama-4 Maverick — multi-GPU (vLLM tensor parallelism)**

Maverick is a 17B×128E MoE model and requires multiple GPUs. vLLM handles tensor parallelism automatically when `tensor_parallel_size` is set in the script.

```bash
#!/bin/bash
#SBATCH --job-name=meme_maverick
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=4
#SBATCH --mem=120G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu

module load 2024 Anaconda3/2024.06-1 CUDA/12.4.0
conda activate thesis

# Disable FlashInfer JIT (may conflict with cluster CUDA module paths)
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd $HOME/Thesis
python hpc_baseline_analogy.py --model maverick
python hpc_baseline_analogy.py --model maverick --condition comet
```

Submit with:

```bash
mkdir -p logs
sbatch job_qwen2.sh
sbatch job_maverick.sh
```

Monitor with:

```bash
squeue -u $USER
tail -f logs/meme_qwen2_<jobid>.out
```

### Tips for HPC runs

- **Resumability** — the script checks the output JSONL for already-processed images. Safe to resubmit if a job times out.
- **Storage** — JSONL outputs and annotated images can grow large; use scratch/project storage rather than home directories.
- **CUDA modules** — if `flash-attn` fails to build, remove it from `thesis_env.yml` and rely on `torch`'s native SDPA attention.
- **HF model cache** — set `HF_HOME` to a shared project directory to avoid re-downloading models for each job:
  ```bash
  export HF_HOME=/projects/<group>/hf_cache
  ```

---

## Post-processing (Maverick only)

Maverick produces prose responses for ~45% of entries instead of JSON. Convert them before evaluation:

```bash
# (already done — outputs are in results/modified_maverick_*.jsonl)
# To re-run conversion from scratch, use the logic in convert_prose_v3.py
```

---

## Evaluation

### Automated (rule-based)

Evaluates all result files and writes `claude_<model>_<condition>_kr_results.csv`:

```bash
python unified_evaluate.py
```

Scores produced per image:
- **Overall mapping score** (1–5) — holistic correctness of all mappings
- **Relationship score** (1–5) — quality of each formal relationship triplet
- **Category accuracy** (0/1) — whether the relationship category is correct

### Manual (interactive)

Launches an interactive CLI that shows the annotated meme image and prompts for scores. Samples 4 images per category (32 total) using a fixed random seed for reproducibility:

```bash
python results_evaluation.py
```

Configure `RESULTS_FILE` and `OUTPUT_CSV` at the top of the script to target different models. Progress is saved after every image and the session is resumable.

---

## Results & Visualisation

Regenerate all figures and LaTeX tables from the evaluation CSVs:

```bash
python results_visual.py
```

Outputs:
| File | Description |
|---|---|
| `model_comparison_tables.tex` | LaTeX tables (overall scores, COMET delta, per-category) |
| `fig_overall_scores.png` | Grouped bar chart: overall / rel. / cat. acc. |
| `fig_comet_delta.png` | Diverging bars: COMET − Baseline per model |
| `fig_category_heatmap.png` | Heatmap: score per model × template |
| `fig_category_bars.png` | Per-template grouped bars, Baseline vs COMET |
| `fig_mappings_per_image.png` | Avg mappings produced per image |
| `fig_pipeline_simple.png` | Quarter-page pipeline diagram |

---

## Key Results Summary

| Model | KR | Overall (1–5) | Rel. Score (1–5) | Cat. Acc. (%) |
|---|---|---|---|---|
| Qwen2-VL | Baseline | 3.59 | 3.00 | 73.9 |
| Qwen2-VL | COMET | 3.72 | 3.03 | 74.9 |
| Qwen3-VL | Baseline | 3.51 | 2.85 | 73.6 |
| Qwen3-VL | COMET | 3.55 | 2.84 | 73.2 |
| Pixtral | Baseline | 3.52 | 2.85 | 74.8 |
| Pixtral | COMET | 3.45 | 2.79 | 73.3 |
| Maverick | Baseline | **3.96** | **3.05** | 84.6 |
| Maverick | COMET | 3.76 | 3.04 | **87.2** |

---

## Dependencies

Core dependencies (see `thesis_env.yml` for full list):

- Python 3.10
- PyTorch + CUDA 12.4
- `transformers`, `accelerate`, `qwen-vl-utils`
- `vllm` (Maverick inference only)
- `ultralytics` (YOLOv8 object detection)
- `easyocr` (text detection)
- `opencv-python`
- `python-dotenv`
- `pandas`, `matplotlib`, `seaborn`, `openpyxl`
