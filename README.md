# Qwen2.5-7B SQL Expert: QLoRA Fine-Tuning Project

This project demonstrates how to fine-tune a large language model (**Qwen2.5-7B-Instruct**) into a specialized **Text-to-SQL** generator using **QLoRA** (4-bit Quantized Low-Rank Adaptation). 

By leveraging LoRA, we significantly reduced the trainable parameters to ~0.13%, enabling efficient training on a single consumer-grade GPU (RTX 3090 Ti).

## 🚀 Project Overview

The goal is to transform a conversational AI into a precise SQL translator that:
1.  **Eliminates Redundancy**: Focuses purely on SQL output without conversational filler.
2.  **Schema Awareness**: Accurately maps natural language questions to provided `CREATE TABLE` contexts.
3.  **Low Latency**: Reduces inference time by cutting down unnecessary token generation.

## 🛠️ Tech Stack
* **Base Model**: Qwen/Qwen2.5-7B-Instruct
* **Technique**: QLoRA (4-bit NF4 quantization)
* **Libraries**: `transformers`, `peft`, `trl`, `bitsandbytes`
* **Hardware**: NVIDIA RTX 3090 Ti (24GB VRAM)

## 📊 Hyperparameters & Configuration
- **Rank (r)**: 16 (The precision of the "patch" matrix)
- **LoRA Alpha**: 32 (Scaling factor for adaptation signal)
- **Target Modules**: `q_proj`, `v_proj`, `k_proj`, `o_proj`
- **Learning Rate**: 2e-4 with Cosine Decay
- **Batch Size**: 4 (Gradient Accumulation: 4)
- **Max Sequence Length**: 512 tokens

## 📂 Repository Structure
* `data_prep.py`: Preprocesses raw data into instruction-following JSONL format.
* `train.py`: Main script for QLoRA fine-tuning and training curve visualization.
* `inference.py`: Script to load the base model merged with LoRA adapters for testing.
* `compare_models.py`: A quantitative comparison tool between the Base Model and Tuned Model.

## 📈 Results
After 100 steps of fine-tuning, the model shifted from a "verbose assistant" to a "SQL specialist":
* **Base Model**: Output includes explanations and markdown blocks (Slow).
* **LoRA Model**: Output is clean, executable SQL code (Fast & Reliable).

## 🔧 How to Use
1. Install dependencies: `pip install torch transformers peft trl bitsandbytes`
2. Prepare data: `python data_prep.py`
3. Train: `python train.py`
4. Inference: `python inference.py`

---
*Note: The base model weights (~15GB) are not included in this repo. They will be automatically downloaded from Hugging Face Hub upon first run.*