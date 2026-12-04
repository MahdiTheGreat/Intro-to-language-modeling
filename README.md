# Language Modeling, Transformer Fine-Tuning & RAG Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E.svg)](https://huggingface.co/)
[![LangChain](https://img.shields.io/badge/RAG-LangChain%20%7C%20ChromaDB-1C3C3C.svg)](https://www.langchain.com/)

A collection of **Natural Language Processing (NLP)**, **Neural Language Modeling**, **Probabilistic Topic Modeling**, **Parameter-Efficient Fine-Tuning (LoRA)**, and **Retrieval-Augmented Generation (RAG)** projects implemented in PyTorch, Hugging Face Transformers, and LangChain.

The repository spans foundational language architectures built from scratch—feedforward neural LMs, recurrent text generators, Collapsed Gibbs Sampling LDA, and custom low-rank attention adapters—culminating in two domain-specific RAG pipelines for **Financial Equity Sentiment Analysis** and **Biomedical Question Answering**.

---

## Table of Contents
- [Repository Architecture](#repository-architecture)
- [Featured Project: Stock Sentiment Analysis with RAG](#featured-project-stock-sentiment-analysis-with-rag)
- [NLP & Language Modeling Projects](#nlp--language-modeling-projects)
  - [1. Biomedical Retrieval-Augmented Generation (PubMedQA)](#1-biomedical-retrieval-augmented-generation-pubmedqa)
  - [2. DistilBERT Fine-Tuning & Custom LoRA Implementation](#2-distilbert-fine-tuning--custom-lora-implementation)
  - [3. LDA Topic Modeling with Collapsed Gibbs Sampling](#3-lda-topic-modeling-with-collapsed-gibbs-sampling)
  - [4. Recurrent Neural Language Modeling & Text Generation](#4-recurrent-neural-language-modeling--text-generation)
  - [5. Feedforward Neural Language Modeling & Word Embeddings](#5-feedforward-neural-language-modeling--word-embeddings)
- [Interactive Prototypes & Demos](#interactive-prototypes--demos)
- [Getting Started](#getting-started)

---

## Repository Architecture

```text
Intro-to-language-modeling/
├── README.md
├── .gitignore
├── stock_analysis/                                        # Flagship: Financial Sentiment Analysis with RAG
│   ├── README.md                                          # Architecture, evaluation methodology & benchmarks
│   ├── Stock_Sentiment_Analysis_with_RAG.pdf              # Technical research paper (ACL short-paper format)
│   ├── Sentiment-Analysis-for-Stock-Prediction.mp4        # Video presentation & code walkthrough
│   ├── assets/rag_pipeline.png                            # RAG pipeline architecture diagram
│   ├── stock_market_analysis.ipynb                        # Unified FinBERT + ARIMA + Llama 3.2 pipeline
│   ├── evaluation_notebook.ipynb                          # Batch evaluation across 20 stocks
│   └── *.py                                               # Modular retrieval, prompting, inference & eval
├── projects/
│   ├── biomedical_rag_pubmedqa/
│   │   └── retrieval_augmented_text_generation.ipynb      # LangChain + BioBERT + ChromaDB + Llama 3.2 1B
│   ├── bert_lora_finetuning/
│   │   └── bert_lora_finetuning.ipynb                     # DistilBERT full vs. head vs. custom LoRA on IMDb
│   ├── lda_topic_modeling/
│   │   ├── README.md                                      # Technical report, methodology & UMass benchmarks
│   │   └── lda_topic_modeling.ipynb                       # LDA via Collapsed Gibbs Sampling & UMass score
│   ├── rnn_language_modeling/
│   │   └── rnn_language_modeling.ipynb                    # RNN/LSTM sequence modeling & Top-k sampling
│   └── neural_language_modeling/
│       └── intro_to_language_modeling.ipynb               # Neural LM, vocabulary, embeddings & perplexity
├── demos/
│   ├── Comparing_fine_tuning_methods.ipynb                # BERT, GPT-2, attention maps & PEFT comparison
│   ├── LoRA_demo.ipynb                                    # Minimal PyTorch LoRA layer walkthrough
│   └── lstm_embedding_demo.ipynb                          # PyTorch nn.Embedding & nn.LSTM mechanics
└── data/
    ├── lmdemo.zip                                         # Wikipedia text corpus (train/val/test)
    ├── full_vocab                                         # Precomputed corpus vocabulary
    ├── token_counter.json                                 # Token frequency statistics
    └── example.txt                                        # Sample input text
```

---

## Featured Project: Stock Sentiment Analysis with RAG

Directory: [`stock_analysis/`](stock_analysis/) | Paper: [`Stock_Sentiment_Analysis_with_RAG.pdf`](stock_analysis/Stock_Sentiment_Analysis_with_RAG.pdf) | Video: [`Sentiment-Analysis-for-Stock-Prediction.mp4`](stock_analysis/Sentiment-Analysis-for-Stock-Prediction.mp4)

An explainable financial NLP and Retrieval-Augmented Generation pipeline that synthesizes real-time financial news, company fundamentals, technical indicators, and statistical price forecasts to classify equity sentiment into five tiers (`Strong Buy` through `Strong Sell`) alongside detailed natural language justifications.

![Stock Sentiment RAG Pipeline](stock_analysis/assets/rag_pipeline.png)

- **Specialized Model Delegation:** **FinBERT** (`yiyanghkust/finbert-tone`) scores Alpha Vantage news articles weighted by relevance, avoiding context saturation before **Meta Llama 3.2 3B Instruct** synthesizes the final investment thesis.
- **Quantitative-to-Qualitative Summarization:** Yahoo Finance metrics (`marketCap`, trailing `P/E`, `dividendYield`, `beta`), `MACD` crossover trends, sub-period linear regression slopes, and `auto_arima` forecasts are converted into thresholded natural language context.
- **Consensus Evaluation:** Benchmarked across **20 Blue-Chip and Growth equities** against Wall Street analyst consensus distributions using 3-trial majority voting, achieving **40.0% accuracy** on both categories (outperforming the 25.0% uniform random baseline).

For module documentation, consensus math, and usage instructions, see [`stock_analysis/README.md`](stock_analysis/README.md).

---

## NLP & Language Modeling Projects

### 1. Biomedical Retrieval-Augmented Generation (PubMedQA)
Notebook: [`projects/biomedical_rag_pubmedqa/retrieval_augmented_text_generation.ipynb`](projects/biomedical_rag_pubmedqa/retrieval_augmented_text_generation.ipynb)

Constructs and benchmarks an end-to-end LangChain RAG pipeline answering yes/no biomedical research questions across **890 PubMedQA** (`ori_pqal.json`) documents:
- **Pipeline Stack:** Biomedical embeddings (`dmis-lab/biobert-base-cased-v1.1`), **ChromaDB** vector store, and `meta-llama/Llama-3.2-1B-Instruct` orchestrated via LangChain LCEL.
- **Retrieval & Prompt Optimization (F1 Score):**

| Pipeline Configuration | Retrieval / Prompting Strategy | F1 Score |
| :--- | :--- | :---: |
| **Closed-Book Baseline** | No retrieved context | `0.4723` |
| **Few-Shot RAG** | `LengthBasedExampleSelector` prompt engineering | `0.6006` |
| **Standard RAG** | BioBERT + ChromaDB (Retriever Hit Rate: `60.67%`) | `0.6143` |
| **Multi-Query RAG** | `MultiQueryRetriever` query expansion | `0.6259` |
| **Hierarchical RAG** | **`ParentDocumentRetriever`** + `InMemoryStore` | **`0.6975`** |

---

### 2. DistilBERT Fine-Tuning & Custom LoRA Implementation
Notebook: [`projects/bert_lora_finetuning/bert_lora_finetuning.ipynb`](projects/bert_lora_finetuning/bert_lora_finetuning.ipynb)

Evaluates adaptation trade-offs for **DistilBERT** (`distilbert-base-uncased`) binary sentiment classification on the **IMDb movie review** dataset:
- **Custom Low-Rank Adaptation (`LinearBlockWithLoRA`):** Built from scratch in PyTorch by wrapping query and value attention projections (`q_lin`, `v_lin`) with frozen pretrained weights $W$ and trainable low-rank matrices $B \cdot A$ ($r = 8$, $\alpha = 0.01$).
- **Parameter Efficiency vs. Validation Accuracy:**

| Fine-Tuning Strategy | Trainable Parameters | % of Base Model | Validation Accuracy |
| :--- | :---: | :---: | :--- |
| **Full Fine-Tuning** | `66,955,010` | `100.0%` | **89.6%** peak (Epoch 9) |
| **Classification Head Only** | `592,130` | `0.88%` | **84.2%** peak (Epoch 8–9) |
| **Custom LoRA ($r = 8$)** | **`147,456`** | **`0.22%`** | **83.4%** after Epoch 1 |

---

### 3. LDA Topic Modeling with Collapsed Gibbs Sampling
Directory: [`projects/lda_topic_modeling/`](projects/lda_topic_modeling/) | Report: [`projects/lda_topic_modeling/README.md`](projects/lda_topic_modeling/README.md) | Notebook: [`lda_topic_modeling.ipynb`](projects/lda_topic_modeling/lda_topic_modeling.ipynb)

Implements **Latent Dirichlet Allocation (LDA)** from scratch via **Collapsed Gibbs Sampling** (`lda_gibbs_sampling`) over an 80% split of the *20 Newsgroups* dataset:
- Sweeps topic counts $K \in \{5, 10\}$ and symmetric Dirichlet priors $\alpha = \beta \in \{0.1, 0.01\}$ over 150 sampling iterations.
- Achieves best intrinsic **UMass Topic Coherence** of **`-32.5916`** at $K = 10, \alpha = \beta = 0.01$, extracting clean semantic clusters across religion, cryptography/PGP, motorcycles, Middle East geopolitics, NHL hockey, aerospace, and X11 graphics.

---

### 4. Recurrent Neural Language Modeling & Text Generation
Notebook: [`projects/rnn_language_modeling/rnn_language_modeling.ipynb`](projects/rnn_language_modeling/rnn_language_modeling.ipynb)

Upgrades next-token prediction from fixed context windows to sequential recurrent modeling across 147,059 training paragraphs and 17,874 validation paragraphs (`data/lmdemo.zip`):
- **Training & Convergence:** Employs padded sequence batching and shifted cross-entropy loss with `EarlyStopping`, lowering validation **Perplexity** from **136.54** (Epoch 1) to **71.89** at the best checkpoint (Epoch 8).
- **Autoregressive Decoding (`random_sampling`):** Implements temperature scaling and **Top-k filtering** while masking `UNKNOWN` and `PAD` token logits for multi-sentence text generation.

---

### 5. Feedforward Neural Language Modeling & Word Embeddings
Notebook: [`projects/neural_language_modeling/intro_to_language_modeling.ipynb`](projects/neural_language_modeling/intro_to_language_modeling.ipynb)

Establishes the end-to-end NLP preprocessing and neural modeling foundation:
- **Vocabulary & Tokenization (`VocabularyBuilder`):** Implements `spaCy` tokenization, special boundary tokens (`BEGINNING`, `END`, `UNKNOWN`), frequency pruning, and sliding-window sequence generation (`TrainingDataPreparer`).
- **Representation Analysis:** Trains a dense feedforward network (`SimpleANN`) evaluated via validation perplexity (`15,902.16`), inspecting learned embedding spaces with cosine **nearest-neighbor search** and **TruncatedSVD / PCA** projections.

---

## Interactive Prototypes & Demos
Directory: [`demos/`](demos/)
- [`Comparing_fine_tuning_methods.ipynb`](demos/Comparing_fine_tuning_methods.ipynb) — BERT tokenization, masked language modeling, GPT-2 next-word probabilities, attention heatmap visualization (`plot_attention`), and BERT document classification benchmarks.
- [`LoRA_demo.ipynb`](demos/LoRA_demo.ipynb) — Minimal standalone PyTorch walkthrough of `LinearBlockWithLoRA` vs. standard linear fine-tuning.
- [`lstm_embedding_demo.ipynb`](demos/lstm_embedding_demo.ipynb) — Interactive PyTorch `nn.Embedding` and `nn.LSTM` mechanics.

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
