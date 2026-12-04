# Natural Language Processing, Language Modeling & RAG Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E.svg)](https://huggingface.co/)
[![LangChain](https://img.shields.io/badge/RAG-LangChain%20%7C%20ChromaDB-1C3C3C.svg)](https://www.langchain.com/)

A comprehensive collection of **Natural Language Processing (NLP)**, **Statistical & Neural Language Modeling**, **Transformer Fine-Tuning (Full vs. LoRA)**, and **Retrieval-Augmented Generation (RAG)** systems implemented in PyTorch, Hugging Face Transformers, and LangChain.

The repository culminates in a flagship financial NLP project—**Stock Sentiment Analysis with RAG**—alongside a biomedical **PubMedQA RAG** pipeline and foundational language modeling architectures built from scratch.

---

## Table of Contents
- [Featured Project: Stock Sentiment Analysis with RAG](#featured-project-stock-sentiment-analysis-with-rag)
- [Biomedical Question Answering with RAG (PubMedQA)](#biomedical-question-answering-with-rag-pubmedqa)
- [Core NLP & Language Modeling Modules](#core-nlp--language-modeling-modules)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)

---

## Featured Project: Stock Sentiment Analysis with RAG

Location: [`stock_analysis/`](stock_analysis/)

An explainable financial analysis pipeline that synthesizes **real-time financial news sentiment**, **historical market data**, **ARIMA trend forecasts**, and **qualitative company summaries** to generate stock recommendations (`Strong Buy`, `Buy`, `Hold`, `Sell`, `Strong Sell`) accompanied by natural language justifications.

![Stock Sentiment RAG Architecture](stock_analysis/assets/rag_pipeline.png)

### Key Highlights
- **Delegated Multi-Model Pipeline:** Separates domain-specific sentiment extraction (**FinBERT**, `yiyanghkust/finbert-tone`) from high-level reasoning and synthesis (**Meta Llama 3.2 3B Instruct**), avoiding context overload in the LLM prompt.
- **Quantitative-to-Qualitative Feature Engineering:** Converts Yahoo Finance fundamentals (`marketCap`, trailing `P/E`, `dividendYield`, `beta`), technical indicators (`MACD` signal crossovers, sub-period linear regression slopes), and `auto_arima` forecasts into structured natural language summaries.
- **Relevance-Weighted News Aggregation:** Pulls recent financial articles via the Alpha Vantage News Sentiment API and computes relevance-weighted sentiment across five discrete classes.
- **Consensus Evaluation Benchmark:** Evaluated across **20 NASDAQ/NYSE equities** (10 Blue-Chip and 10 Growth stocks) using 3-trial majority voting against Wall Street analyst consensus distributions, achieving **40% overall accuracy** (outperforming the 25% random baseline).

### Project Deliverables & Artifacts
- **Research Paper:** [Stock Sentiment Analysis with RAG (PDF)](stock_analysis/Stock_Sentiment_Analysis_with_RAG.pdf)
- **Project Demo & Walkthrough Video:** [Sentiment-Analysis-for-Stock-Prediction.mp4](stock_analysis/Sentiment-Analysis-for-Stock-Prediction.mp4)
- **Full End-to-End Notebook:** [`stock_market_analysis.ipynb`](stock_analysis/stock_market_analysis.ipynb)
- **Detailed Module Documentation:** [`stock_analysis/README.md`](stock_analysis/README.md)

---

## Biomedical Question Answering with RAG (PubMedQA)

Location: [`stock_analysis/Retrieval_augmented_text_generation_revised.ipynb`](stock_analysis/Retrieval_augmented_text_generation_revised.ipynb) & [`remaining_codes/Retrieval_augmented_text_generation.ipynb`](remaining_codes/Retrieval_augmented_text_generation.ipynb)

A domain-specific biomedical Retrieval-Augmented Generation system evaluated on **PubMedQA** (`ori_pqal.json`, 890 yes/no research questions):
- **Biomedical Embeddings & Vector Store:** Encodes PubMed abstracts and chunked contexts with `dmis-lab/biobert-base-cased-v1.1` indexed in **ChromaDB**.
- **Generator:** Uses `meta-llama/Llama-3.2-1B-Instruct` via LangChain LCEL (`RunnablePassthrough` + `ChatPromptTemplate`).
- **Retrieval & Prompt Optimization:** Benchmarks closed-book baseline vs. standard RAG, **Few-Shot Prompt Engineering** (`LengthBasedExampleSelector`), **Multi-Query Retrieval** (`MultiQueryRetriever`), and **Hierarchical Parent Document Retrieval** (`ParentDocumentRetriever` + `InMemoryStore`) using **F1 score** and retriever hit-rate metrics.

---

## Core NLP & Language Modeling Modules

Location: [`remaining_codes/`](remaining_codes/)

| Domain | Key Notebooks | Core Architectures & Techniques |
| :--- | :--- | :--- |
| **Transformer Fine-Tuning & LoRA** | [`Assignment_4.ipynb`](remaining_codes/Assignment_4.ipynb)<br>[`LoRA_demo.ipynb`](remaining_codes/LoRA_demo.ipynb)<br>[`Comparing_fine_tuning_methods.ipynb`](remaining_codes/Comparing_fine_tuning_methods.ipynb) | • Custom PyTorch **Low-Rank Adaptation (`LinearBlockWithLoRA`)** injected into Query/Value attention projections.<br>• Empirical comparison of **Full Fine-Tuning**, **Final-Layer Tuning**, and **LoRA** trainable parameter counts & accuracy.<br>• BERT tokenization, masked language modeling, GPT-2 next-token probabilities, and multi-head **attention visualization**. |
| **Probabilistic Topic Modeling** | [`Assignment_3_final.ipynb`](remaining_codes/Assignment_3_final.ipynb)<br>[`Assignment_3_cleaned.ipynb`](remaining_codes/Assignment_3_cleaned.ipynb) | • From-scratch **Latent Dirichlet Allocation (LDA)** trained via **Collapsed Gibbs Sampling** on the *20 Newsgroups* corpus.<br>• Topic-word weighting and intrinsic evaluation using **UMass Topic Coherence**. |
| **Recurrent Neural Language Models** | [`assignment_2.ipynb`](remaining_codes/assignment_2.ipynb)<br>[`assignmnent_2_final_v2.ipynb`](remaining_codes/assignmnent_2_final_v2.ipynb)<br>[`Session_4_demo.ipynb`](remaining_codes/Session_4_demo.ipynb) | • Word-level **RNN / LSTM** sequence models trained with `EarlyStopping` checkpoints and PyTorch `DataLoader`.<br>• Autoregressive text generation using **temperature scaling** and **Top-k sampling**. |
| **Feedforward & Statistical LMs** | [`intro_to_language_modeling.ipynb`](remaining_codes/intro_to_language_modeling.ipynb)<br>[`modified_intro_to_language_modeling.ipynb`](remaining_codes/modified_intro_to_language_modeling.ipynb)<br>[`neural_network.ipynb`](remaining_codes/neural_network.ipynb) | • Corpus tokenization, vocabulary construction (`VocabularyBuilder`), sliding-window context encoding (`TrainingDataPreparer`), and custom PyTorch `SimpleANN` next-word prediction models. |

---

## Repository Structure

```text
Intro-to-language-modeling/
├── README.md
├── .gitignore
├── stock_analysis/
│   ├── README.md                                          # Detailed documentation for Stock RAG
│   ├── Stock_Sentiment_Analysis_with_RAG.pdf              # Technical report & evaluation paper
│   ├── Sentiment-Analysis-for-Stock-Prediction.mp4        # Video presentation & walkthrough
│   ├── assets/
│   │   └── rag_pipeline.png                               # RAG system architecture diagram
│   ├── stock_market_analysis.ipynb                        # Unified FinBERT + ARIMA + Llama 3.2 pipeline
│   ├── evaluation_notebook.ipynb                          # Batch ticker evaluation notebook
│   ├── Retrieval_augmented_text_generation_revised.ipynb  # Biomedical PubMedQA RAG pipeline
│   ├── fetch_news.py                                      # Alpha Vantage news ingestion & filtering
│   ├── fetch_company_summary.py                           # Yahoo Finance fundamentals & MACD/Beta text synthesizer
│   ├── stock_price_fetching.py                            # Historical price movement correlator
│   ├── generate_system_prompt.py                          # Context aggregator & prompt builder
│   ├── llama_model.py                                     # Llama 3.2 CUDA inference wrapper
│   └── evaluate.py                                        # Analyst consensus scoring & regex parser
└── remaining_codes/
    ├── Assignment_4.ipynb                                 # BERT Fine-Tuning vs. Custom LoRA implementation
    ├── Comparing_fine_tuning_methods.ipynb                # BERT, GPT-2, Attention maps & PEFT benchmarks
    ├── LoRA_demo.ipynb                                    # Lightweight LoRA layer implementation
    ├── Assignment_3_final.ipynb                           # Collapsed Gibbs Sampling LDA & UMass coherence
    ├── assignmnent_2_final_v2.ipynb                       # RNN language modeling & Top-k sampling
    ├── modified_intro_to_language_modeling.ipynb          # Neural language model (SimpleANN)
    └── Retrieval_augmented_text_generation.ipynb          # Initial PubMedQA RAG implementation
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended for Llama 3.2 / FinBERT / BERT inference)
- Hugging Face access token (for gated `meta-llama/Llama-3.2-*` checkpoints)
- Alpha Vantage API key (for live financial news retrieval)

### Installation
```bash
git clone https://github.com/MahdiTheGreat/Intro-to-language-modeling.git
cd Intro-to-language-modeling

pip install torch transformers yfinance pmdarima scikit-learn pandas numpy requests tqdm
# Optional (for RAG notebooks):
pip install langchain langchain-huggingface langchain-chroma langchain-community langchain-text-splitters
```

For instructions on running the financial sentiment & RAG pipeline, see [`stock_analysis/README.md`](stock_analysis/README.md).
