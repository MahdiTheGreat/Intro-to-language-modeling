# Natural Language Processing, Language Modeling & RAG Systems (DAT450 / DIT249)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E.svg)](https://huggingface.co/)
[![LangChain](https://img.shields.io/badge/RAG-LangChain%20%7C%20ChromaDB-1C3C3C.svg)](https://www.langchain.com/)

A structured, end-to-end collection of **Natural Language Processing (NLP)**, **Neural Language Modeling**, **Probabilistic Topic Modeling**, **Parameter-Efficient Fine-Tuning (LoRA)**, and **Retrieval-Augmented Generation (RAG)** systems developed for the **DAT450 / DIT249: Natural Language Processing** curriculum.

---

## Table of Contents
- [Repository Architecture](#repository-architecture)
- [Capstone Project: Stock Sentiment Analysis with RAG](#capstone-project-stock-sentiment-analysis-with-rag)
- [Programming Assignments & Technical Reports](#programming-assignments--technical-reports)
  - [Assignment 1: Neural Language Modeling & Word Embeddings](#assignment-1-neural-language-modeling--word-embeddings)
  - [Assignment 2: Recurrent Language Modeling & Text Generation](#assignment-2-recurrent-language-modeling--text-generation)
  - [Assignment 3: Topic Modeling with LDA & Collapsed Gibbs Sampling](#assignment-3-topic-modeling-with-lda--collapsed-gibbs-sampling)
  - [Assignment 4: Transformer Fine-Tuning & Custom LoRA Implementation](#assignment-4-transformer-fine-tuning--custom-lora-implementation)
  - [Assignment 5: Biomedical Retrieval-Augmented Generation (PubMedQA)](#assignment-5-biomedical-retrieval-augmented-generation-pubmedqa)
  - [Reference Specifications (2025 Curriculum)](#reference-specifications-2025-curriculum)
- [Interactive Lecture & Lab Demos](#interactive-lecture--lab-demos)
- [Getting Started](#getting-started)

---

## Repository Architecture

```text
Intro-to-language-modeling/
├── README.md
├── .gitignore
├── stock_analysis/                                        # Capstone: Financial Sentiment Analysis with RAG
│   ├── README.md                                          # Detailed documentation & benchmarks
│   ├── Independent_Project_Spec.pdf                       # Official project specification
│   ├── Stock_Sentiment_Analysis_with_RAG.pdf              # Final ACL-format research paper
│   ├── Sentiment-Analysis-for-Stock-Prediction.mp4        # Video walkthrough & presentation
│   ├── assets/rag_pipeline.png                            # RAG pipeline architecture diagram
│   ├── stock_market_analysis.ipynb                        # Unified FinBERT + ARIMA + Llama 3.2 pipeline
│   ├── evaluation_notebook.ipynb                          # Batch evaluation across 20 stocks
│   └── *.py                                               # Modular retrieval, prompting, inference & eval
├── assignments/
│   ├── assignment_1_intro_language_modeling/
│   │   ├── Assignment_1_Spec.pdf                          # Assignment specification
│   │   └── intro_to_language_modeling.ipynb               # Neural LM, vocabulary, embeddings & perplexity
│   ├── assignment_2_rnn_language_modeling/
│   │   └── assignment_2_rnn_lm.ipynb                      # RNN/LSTM sequence modeling & Top-k sampling
│   ├── assignment_3_topic_modeling/
│   │   ├── Assignment_3_IMRAD.pdf                         # IMRAD scientific report
│   │   └── Assignment_3_lda_gibbs.ipynb                   # LDA via Collapsed Gibbs Sampling & UMass score
│   ├── assignment_4_bert_lora_finetuning/
│   │   └── Assignment_4_bert_lora.ipynb                   # DistilBERT full vs. head vs. custom LoRA on IMDb
│   ├── assignment_5_pubmedqa_rag/
│   │   ├── Assignment_4_2025_RAG_Spec.pdf                 # RAG assignment specification
│   │   └── Retrieval_augmented_text_generation.ipynb      # LangChain + BioBERT + ChromaDB + Llama 3.2 1B
│   └── course_specifications_2025/
│       ├── Assignment_2_2025_Transformer_Spec.pdf         # OLMo 2 Transformer reimplementation spec
│       └── Assignment_5_2025_SFT_LoRA_DPO_Spec.pdf        # SFT, LoRA & DPO preference tuning spec
├── demos/
│   ├── Comparing_fine_tuning_methods.ipynb                # BERT, GPT-2, attention maps & PEFT comparison
│   ├── LoRA_demo.ipynb                                    # Minimal PyTorch LoRA layer walkthrough
│   └── Session_4_demo.ipynb                               # PyTorch Embedding & LSTM introduction
└── data/
    ├── lmdemo.zip                                         # Wikipedia text corpus (train/val/test)
    ├── full_vocab                                         # Precomputed corpus vocabulary
    ├── token_counter.json                                 # Token frequency statistics
    └── example.txt                                        # Sample input text
```

---

## Capstone Project: Stock Sentiment Analysis with RAG

Directory: [`stock_analysis/`](stock_analysis/) | Spec: [`Independent_Project_Spec.pdf`](stock_analysis/Independent_Project_Spec.pdf) | Paper: [`Stock_Sentiment_Analysis_with_RAG.pdf`](stock_analysis/Stock_Sentiment_Analysis_with_RAG.pdf) | Video: [`Sentiment-Analysis-for-Stock-Prediction.mp4`](stock_analysis/Sentiment-Analysis-for-Stock-Prediction.mp4)

An explainable financial NLP and Retrieval-Augmented Generation pipeline built in accordance with ACL short-paper guidelines. Given an equity ticker, the system gathers live news, company financials, technical indicators, and statistical forecasts to classify stock sentiment into 5 tiers (`Strong Buy` through `Strong Sell`) with explicit natural language reasoning.

![Stock Sentiment RAG Pipeline](stock_analysis/assets/rag_pipeline.png)

- **Specialized Model Delegation:** **FinBERT** (`yiyanghkust/finbert-tone`) scores Alpha Vantage news articles weighted by relevance, preventing prompt saturation before **Meta Llama 3.2 3B Instruct** synthesizes the final verdict.
- **Quantitative-to-Qualitative Summarization:** Yahoo Finance metrics (`marketCap`, trailing `P/E`, `dividendYield`, `beta`), `MACD` crossover trends, sub-period linear regression slopes, and `auto_arima` forecasts are converted into thresholded linguistic summaries.
- **Empirical Evaluation:** Benchmarked across **20 Blue-Chip and Growth stocks** against Wall Street analyst consensus distributions using 3-trial majority voting, achieving **40.0% accuracy** on both groups (outperforming the 25.0% uniform random baseline).

For full module breakdown, evaluation formulas, and setup commands, see [`stock_analysis/README.md`](stock_analysis/README.md).

---

## Programming Assignments & Technical Reports

### Assignment 1: Neural Language Modeling & Word Embeddings
Directory: [`assignments/assignment_1_intro_language_modeling/`](assignments/assignment_1_intro_language_modeling/) | Spec: [`Assignment_1_Spec.pdf`](assignments/assignment_1_intro_language_modeling/Assignment_1_Spec.pdf)

Implements end-to-end statistical text preprocessing, vocabulary engineering, and a window-based neural language model from scratch over Wikipedia text (`data/lmdemo.zip`):
- **Text Processing & Vocabulary (`VocabularyBuilder`):** Sentence tokenization with `spaCy`, special tokens (`BEGINNING`, `END`, `UNKNOWN`), frequency thresholding, and bi-directional token-to-ID indexing.
- **Neural Architecture & Training (`SimpleANN`, `TrainingDataPreparer`):** Context-window sequence batching with PyTorch `DataLoader` and validation checkpointing via `EarlyStopping`.
- **Evaluation & Representation Analysis:** Quantitative evaluation using **Perplexity** alongside qualitative **nearest-neighbor word embedding queries** and **TruncatedSVD / PCA** embedding projections.

---

### Assignment 2: Recurrent Language Modeling & Text Generation
Directory: [`assignments/assignment_2_rnn_language_modeling/`](assignments/assignment_2_rnn_language_modeling/)

Extends language modeling from fixed-context windows to sequential recurrent architectures capable of autoregressive text generation:
- **Sequential Modeling:** Compares stacked recurrent architectures with sequence padding (`PAD`) and shifted next-token cross-entropy training across 147,059 training paragraphs and 17,874 validation paragraphs.
- **Convergence & Perplexity:** Validation perplexity dropped from **136.54** (Epoch 1) to **71.89** at the best checkpoint (Epoch 8 via `EarlyStopping`), drastically outperforming the fixed-window feedforward baseline (~15,902 perplexity).
- **Autoregressive Decoding (`random_sampling`):** Implements temperature scaling and **Top-k filtering** while masking `UNKNOWN` and `PAD` logits for fluent multi-sentence generation.

---

### Assignment 3: Topic Modeling with LDA & Collapsed Gibbs Sampling
Directory: [`assignments/assignment_3_topic_modeling/`](assignments/assignment_3_topic_modeling/) | IMRAD Paper: [`Assignment_3_IMRAD.pdf`](assignments/assignment_3_topic_modeling/Assignment_3_IMRAD.pdf)

Implements **Latent Dirichlet Allocation (LDA)** from scratch without external topic-modeling libraries on an 80% split of the *20 Newsgroups* dataset:
- **Inference Algorithm:** Collapsed Gibbs sampling (`lda_gibbs_sampling`) maintaining document-topic ($n_{d,k}$), topic-word ($n_{k,w}$), and topic total ($n_k$) count matrices over 150 iterations.
- **Topic Coherence Benchmark (UMass Score):**

| Topic Count ($K$) | Dirichlet Priors ($\alpha = \beta$) | Average UMass Score |
| :---: | :---: | :---: |
| $K = 5$ | $0.1$ | `-37.5995` |
| $K = 5$ | $0.01$ | `-37.8211` |
| $K = 10$ | $0.1$ | `-33.0151` |
| **$K = 10$** | **$0.01$** | **`-32.5916`** |

- **Key Analysis:** Discovered semantically coherent topics (e.g., religion/philosophy, cryptography/PGP, motorcycles, NASA/space, hockey/NHL) and analyzed in the accompanying IMRAD paper why document-level co-occurrence sparsity affects UMass coherence on short forum posts.

---

### Assignment 4: Transformer Fine-Tuning & Custom LoRA Implementation
Directory: [`assignments/assignment_4_bert_lora_finetuning/`](assignments/assignment_4_bert_lora_finetuning/)

Benchmarks three adaptation paradigms for **DistilBERT** (`distilbert-base-uncased`) binary sentiment classification on the **IMDb movie review** dataset:
- **Custom Low-Rank Adaptation (`LinearBlockWithLoRA`):** Built from scratch in PyTorch by wrapping query and value attention linear projections (`q_lin`, `v_lin`) with frozen pretrained weight matrices $W$ and trainable low-rank adapters $B \cdot A$ (rank $r = 8$, $\alpha = 0.01$).
- **Empirical Trade-Offs (Parameter Efficiency vs. Validation Accuracy):**

| Fine-Tuning Strategy | Trainable Parameters | % of Base Model | Validation Accuracy |
| :--- | :---: | :---: | :--- |
| **Full Fine-Tuning** | `66,955,010` | `100.0%` | **89.6%** peak (Epoch 9) |
| **Classification Head Only** | `592,130` | `0.88%` | **84.2%** peak (Epoch 8–9) |
| **Custom LoRA ($r = 8$)** | **`147,456`** | **`0.22%`** | **83.4%** after Epoch 1 alone |

---

### Assignment 5: Biomedical Retrieval-Augmented Generation (PubMedQA)
Directory: [`assignments/assignment_5_pubmedqa_rag/`](assignments/assignment_5_pubmedqa_rag/) | Spec: [`Assignment_4_2025_RAG_Spec.pdf`](assignments/assignment_5_pubmedqa_rag/Assignment_4_2025_RAG_Spec.pdf)

Builds and iteratively optimizes a LangChain RAG pipeline answering yes/no biomedical research questions across **890 PubMedQA** (`ori_pqal.json`) documents:
- **Pipeline Stack:** Biomedical embeddings (`dmis-lab/biobert-base-cased-v1.1`), **ChromaDB** vector store, and `meta-llama/Llama-3.2-1B-Instruct` orchestrated via LangChain LCEL.
- **Ablation & Optimization Results (F1 Score):**

| Pipeline Configuration | Retrieval / Prompting Strategy | F1 Score |
| :--- | :--- | :---: |
| **Closed-Book Baseline** | No retrieved context | `0.4723` |
| **Few-Shot RAG** | `LengthBasedExampleSelector` prompt engineering | `0.6006` |
| **Standard RAG** | BioBERT + ChromaDB (Retriever Hit Rate: `60.67%`) | `0.6143` |
| **Multi-Query RAG** | `MultiQueryRetriever` query expansion | `0.6259` |
| **Hierarchical RAG** | **`ParentDocumentRetriever`** + `InMemoryStore` | **`0.6975`** |

---

### Reference Specifications (2025 Curriculum)
Directory: [`assignments/course_specifications_2025/`](assignments/course_specifications_2025/)
- [`Assignment_2_2025_Transformer_Spec.pdf`](assignments/course_specifications_2025/Assignment_2_2025_Transformer_Spec.pdf) — Reimplementing the OLMo 2 Transformer architecture (RoPE, SwiGLU MLP, Multi-Head Attention) for text generation.
- [`Assignment_5_2025_SFT_LoRA_DPO_Spec.pdf`](assignments/course_specifications_2025/Assignment_5_2025_SFT_LoRA_DPO_Spec.pdf) — Instruction tuning and alignment comparing Pretrained OLMo-2-0425-1B, Full SFT, LoRA SFT, and **Direct Preference Optimization (DPO)** on `alpaca-cleaned`.

---

## Interactive Lecture & Lab Demos
Directory: [`demos/`](demos/)
- [`Comparing_fine_tuning_methods.ipynb`](demos/Comparing_fine_tuning_methods.ipynb) — BERT tokenization, masked language modeling, GPT-2 next-word probabilities, attention heatmap visualization (`plot_attention`), and BERT document classification benchmarks.
- [`LoRA_demo.ipynb`](demos/LoRA_demo.ipynb) — Focused standalone PyTorch walkthrough of `LinearBlockWithLoRA` vs. standard linear fine-tuning.
- [`Session_4_demo.ipynb`](demos/Session_4_demo.ipynb) — Interactive PyTorch `nn.Embedding` and `nn.LSTM` mechanics.

---

## Getting Started

```bash
git clone https://github.com/MahdiTheGreat/Intro-to-language-modeling.git
cd Intro-to-language-modeling

# Core deep learning & NLP stack
pip install torch transformers datasets evaluate spacy nltk scikit-learn pandas numpy matplotlib tqdm

# Financial RAG project extras
pip install yfinance pmdarima requests

# Biomedical LangChain RAG extras
pip install langchain langchain-huggingface langchain-chroma langchain-community langchain-text-splitters
```
