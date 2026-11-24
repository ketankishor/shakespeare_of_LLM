<div align="center">

# Inside Large Language Models: Building a Generative AI Engine from Scratch in Python
### *From Character-Level Shakespeare Training to a Zero-Training Open-Weights GPT-2 Terminal LLM*

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Scratch%20Implementation-EE4C2C?logo=pytorch&logoColor=white)
![Parameters](https://img.shields.io/badge/Open%20Weights-124.44M%20GPT--2-10B981)
![CBSE Class XII](https://img.shields.io/badge/CBSE%20Class%20XII-Informatics%20Practices%20(065)-2563EB)

**Author:** Ketan Kishor Das (Class XII A, Roll No. 37) • **School:** DAV Public School Koylanagar  
**Internal Examiner:** Manish Kumar • **Session:** 2026–2027

[**Read the Full Project Report (`PROJECT_REPORT.md`)**](PROJECT_REPORT.md) • [**Download Printable A4 Word Report (`.docx`)**](Class12_IP_Project_Report_Ketan_Kishor_Das.docx)

</div>

---

## Overview

In this CBSE Class 12 Informatics Practices (065) investigatory project, I built Large Language Models from scratch in pure Python & PyTorch across **three progressive stages**—starting with a 1-character lookup table on Shakespeare's plays (`input.txt`), scaling to a Multi-Head Self-Attention Mini-GPT trained from scratch, and finishing with a **124.44-Million-parameter Interactive Terminal LLM (`local_gpt2_app.py`)** that loads official open-source GPT-2 weights (requiring **zero training**) and streams live responses word-by-word on any standard CPU!

<div align="center">
  <img src="fig_8_2_terminal_local_gpt2.png" alt="Interactive Local GPT-2 Terminal Session" width="820"/>
</div>

---

## Three-Stage Architecture Progression

| Stage | Script | Parameters | Vocabulary | Training Required | Key Outcome |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Build 1: Bigram Baseline** | [`bigram.py`](bigram.py) | `4,225` | 65 chars | ~6 sec on CPU | Looks 1 character back; reaches `2.49` val loss |
| **Build 2: Mini-GPT** | [`gpt.py`](gpt.py) / [`gpt_cpu_demo.py`](gpt_cpu_demo.py) | `0.21M – 10.8M` | 65 chars | ~2 min on CPU | Multi-Head Self-Attention; learns speaker names & verse (`1.82` CPU / `1.49` GPU loss) |
| **Build 3: Local GPT-2 CLI** | [`local_gpt2_app.py`](local_gpt2_app.py) | **`124.44M`** | 50,257 words | **Zero (Open Weights)** | Interactive `You > ` prompt with KV-Cache streaming live essays in ~9s on CPU |

<div align="center">
  <img src="fig_7_1_loss_curves.png" alt="Training and Validation Loss Curves" width="820"/>
</div>

---

## Quick Start (Run on Your Own Computer)

### 1. Clone the Repository & Install Dependencies
```bash
git clone <your-github-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

### 2. Run the Interactive 124M Local GPT-2 Terminal LLM (Zero Training Needed!)
```bash
python local_gpt2_app.py
```
- Type **any prompt** at `You > ` and press **Enter** — watch `LLM > ` stream generated text live to your terminal!
- Type `exit` or `quit` to close the session.

### 3. Train the Shakespeare Models from Scratch (Builds 1 & 2)
```bash
# Build 1: Train the 1-character Bigram baseline (~6 seconds on CPU)
python bigram.py

# Build 2A: Train the 4-layer Mini-GPT on CPU (~2 minutes on CPU)
python gpt_cpu_demo.py

# Build 2B: Beginner-commented Mini-GPT walkthrough
python gpt_explained_simple.py
```

---

## Repository Structure

```text
├── README.md                                         # Repository overview & quick-start guide
├── PROJECT_REPORT.md                                 # Complete CBSE Class 12 Project Report (native GitHub Markdown!)
├── Class12_IP_Project_Report_Ketan_Kishor_Das.docx   # Print-ready A4 Word Report (spiral-binding margins)
├── local_gpt2_app.py                                 # Build 3: Interactive 124.44M GPT-2 Terminal LLM (KV-Cached)
├── gpt.py                                            # Build 2: Full 6-layer Character-Level Mini-GPT
├── gpt_cpu_demo.py                                   # Build 2 (CPU): Fast 4-layer Mini-GPT for laptop CPUs
├── gpt_explained_simple.py                           # Beginner-friendly line-by-line commented Mini-GPT
├── bigram.py                                         # Build 1: Simple 65x65 Bigram baseline model
├── Building_a_GPT_Notebook.ipynb                     # Interactive Jupyter Notebook walkthrough
├── input.txt                                         # Tiny Shakespeare dataset (1.11 MB, 40,000 lines)
├── requirements.txt                                  # Python dependencies (torch, tiktoken, transformers)
└── fig_*.png                                         # Diagrams, loss graphs, and terminal screenshots (flat root layout)
```

---

## Full Project Documentation

- **Read directly on GitHub:** Open **[`PROJECT_REPORT.md`](PROJECT_REPORT.md)** to read all 9 chapters, the *Training Deep-Dive (Builds 1 & 2)*, architecture diagrams, loss curves, and collapsible source code right in your browser.
- **Print / Submit:** Download **[`Class12_IP_Project_Report_Ketan_Kishor_Das.docx`](Class12_IP_Project_Report_Ketan_Kishor_Das.docx)** (formatted for ISO A4 with a 2 cm left spiral-binding gutter and 1 cm top/bottom/right margins).
