# Parameter-Efficient Fine-Tuning with Unsloth (Text-to-SQL)

End-to-end **QLoRA** fine-tuning of `Qwen2.5-3B-Instruct` for **Natural Language to SQL** using **Unsloth**, built for the **SkillCraft Technology — AI Engineering Internship (Task 02)**. Runs completely self-contained on a free **Google Colab T4 GPU (<15 GB VRAM)** with zero API keys, zero Hugging Face tokens, and Weights & Biases disabled.

## Overview

This project fine-tunes an open-weight Small Language Model (`unsloth/Qwen2.5-3B-Instruct-bnb-4bit`) to convert SQLite `CREATE TABLE` schemas and natural language questions into clean, executable SQL queries—with no markdown fences or extra commentary. The untouched base model is benchmarked first, then compared side-by-side against the fine-tuned model on the exact same held-out, SQLite-verified test split.

## Key Features

- **SQLite-Verified Dataset Pipeline:** Loads `b-mc2/sql-create-context` (shuffled with `seed=42`, scanned up to `8,000` rows), filters entries to `≤ 1,800` characters, deduplicates on `(question, context)`, and validates every schema and gold query inside an in-memory SQLite engine (`:memory:`). Splits cleanly into `1,000` train, `120` validation, and `30` held-out test examples.
- **4-Bit QLoRA Fine-Tuning (Unsloth):** Attaches rank-16 LoRA adapters across all 7 attention and MLP linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with Unsloth gradient checkpointing, `adamw_8bit`, cosine LR schedule, and automatic `fp16`/`bf16` selection for T4 hardware.
- **Response-Only Loss Masking:** Uses Unsloth's `train_on_responses_only` (`<|im_start|>user\n` / `<|im_start|>assistant\n`) with an automated unmasked-token check so optimization focuses strictly on generating the SQL output (falling back safely to standard SFT loss if markers are absent).
- **Automated Multi-Metric Evaluation:** Benchmarks both Base and Fine-Tuned models deterministically (`do_sample=False`, `max_new_tokens=128`) on **Raw Exact Match**, **Cleaned Exact Match**, **SQLite Executability**, **Strict Format Compliance**, **Token F1**, **Sequence Similarity**, and **Average Latency**.
- **Deployment-Ready Exports:** Saves lightweight LoRA adapter weights + tokenizer (`./exports/qwen2.5-3b-sql-lora`), optionally exports a standalone merged 16-bit model (`./exports/qwen2.5-3b-sql-merged-16bit`) when sufficient disk space (`≥ 10 GB`) is available, and includes a toggleable `q4_k_m` GGUF export for local deployment (`llama.cpp` / Ollama).
- **Unseen Schema Sanity Test & Optional Gradio UI:** Verifies generalization on a multi-table `customers` / `orders` schema and includes an optional Gradio web demo with live SQLite validation.

## Training Configuration

| Parameter | Value |
| :--- | :--- |
| Base Model | `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (Apache 2.0, ungated) |
| Dataset | `b-mc2/sql-create-context` (SQLite-verified & deduplicated) |
| Splits (Train / Val / Test) | `1,000` / `120` / `30` |
| Max Sequence Length | `1024` |
| LoRA Config | `r=16`, `lora_alpha=16`, `lora_dropout=0`, `bias="none"` |
| Epochs & Batch Size | `2` epochs, batch `4`, grad accum `4` (effective batch `16`) |
| Optimizer & Scheduler | `adamw_8bit`, cosine LR, `lr=2e-4`, `warmup_steps=15`, `weight_decay=0.01` |
| Logging / Eval Steps | Log every `5` steps · Evaluate & checkpoint every `25` steps (best `eval_loss` restored) |
| Hardware Target | Google Colab free T4 GPU (`<15 GB` VRAM) |

## Run Summary

<!-- Paste your actual GPU, peak VRAM, training time, final train/val loss, and adapter size from run_metadata.json here -->

## Training & Validation Loss Curves

Tracks step-level training loss (raw + 3-step moving average), validation loss checkpoints, and the cosine learning rate schedule.

![Training Loss Curve](training_loss_curve.png)

> Step-by-step training logs are stored in [`training_log_history.csv`](training_log_history.csv).

## Side-by-Side Comparison (Base Model vs. Fine-Tuned Model)

Evaluated deterministically on the same `30` held-out SQLite-verified test queries:

<!-- Paste the Markdown table from task02_outputs/README.md or comparison_summary.csv here -->

![Model Comparison](model_comparison.png)

> Full per-query predictions and SQLite pass/fail flags are available in [`comparison_examples.csv`](comparison_examples.csv).

## Output Structure

```text
SCT_AI_02/
├── SCT_AI_02_Unsloth_Text2SQL.ipynb   # Complete Colab notebook with outputs
├── training_loss_curve.png            # Train/val loss & cosine LR schedule
├── model_comparison.png               # Base vs. Fine-Tuned grouped bar chart
├── comparison_summary.csv             # Aggregate evaluation metrics & deltas
├── comparison_examples.csv            # Per-query side-by-side predictions
├── training_log_history.csv           # Full trainer step log
├── run_metadata.json                  # Runtime stats, VRAM & export metadata
├── requirements.txt                   # Python dependencies
└── README.md                          # Project documentation
```

*(Model weight exports—the LoRA adapter and optional merged 16-bit checkpoint—are written separately under `./exports/` to keep the repository lightweight.)*

## How to Run (Google Colab)

1. Open the notebook in Google Colab (or click the **Open in Colab** badge above).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all** (Cells 1–8 run end-to-end with no API keys or tokens; Cell 9 launches the optional Gradio UI).

## Author

- **Adithya S** — B.E. in AI & ML, BMS Institute of Technology and Management, Bengaluru
- **LinkedIn:** [linkedin.com/in/adithya-s06](https://www.linkedin.com/in/adithya-s06)
- **GitHub:** [github.com/adithya-s06](https://github.com/adithya-s06)
