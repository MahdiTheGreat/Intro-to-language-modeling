# Stock Sentiment Analysis with RAG

[![FinBERT](https://img.shields.io/badge/Sentiment-FinBERT-blue.svg)](https://huggingface.co/yiyanghkust/finbert-tone)
[![Llama 3.2](https://img.shields.io/badge/Reasoning-Llama%203.2%203B%20Instruct-purple.svg)](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
[![ARIMA](https://img.shields.io/badge/Forecasting-Auto--ARIMA-green.svg)](https://alkaline-ml.com/pmdarima/)
[![Report PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](Stock_Sentiment_Analysis_with_RAG.pdf)
[![Demo Video](https://img.shields.io/badge/Walkthrough-MP4%20Video-orange.svg)](Sentiment-Analysis-for-Stock-Prediction.mp4)

An explainable **Retrieval-Augmented Generation (RAG)** system for equity sentiment classification and financial reasoning. Given a stock ticker, the pipeline retrieves real-time financial news, company fundamentals, technical price trends, and time-series forecasts, transforms quantitative metrics into structured natural language context, and leverages **Meta Llama 3.2 3B Instruct** alongside **FinBERT** to output both a 5-tier investment rating (`Strong Buy`, `Buy`, `Hold`, `Sell`, `Strong Sell`) and a transparent rationale.

---

## Resources & Media
- **Technical Report:** [`Stock_Sentiment_Analysis_with_RAG.pdf`](Stock_Sentiment_Analysis_with_RAG.pdf)
- **Presentation & Code Walkthrough Video:** [`Sentiment-Analysis-for-Stock-Prediction.mp4`](Sentiment-Analysis-for-Stock-Prediction.mp4)
- **Primary Unified Notebook:** [`stock_market_analysis.ipynb`](stock_market_analysis.ipynb)

---

## System Architecture

The architecture splits retrieval and representation across specialized modules before assembling a unified prompt for generative reasoning:

![RAG Pipeline Flowchart](assets/rag_pipeline.png)

```mermaid
flowchart LR
    U["User Ticker Query"] --> N["Alpha Vantage News API"]
    U --> Y["Yahoo Finance API"]

    N --> FB["FinBERT (yiyanghkust/finbert-tone)"]
    FB --> NS["Relevance-Weighted News Sentiment"]

    Y --> CS["Rule-Based NLP Company Summary<br/>(Cap, P/E, Dividend, MACD, Beta, 52W Range)"]
    Y --> AR["Auto-ARIMA Price Forecast &<br/>Linear Regression Slope Trends"]

    NS & CS & AR --> SP["System Prompt Constructor"]
    SP --> LLM["Llama-3.2-3B-Instruct"]
    LLM --> OUT["Rating + Natural Language Justification"]
```

### Design Principles
1. **Model Specialization (FinBERT + Llama 3.2):** Instead of saturating the LLM context window with raw news article bodies, financial news sentiment is pre-extracted by **FinBERT** (`yiyanghkust/finbert-tone`), weighted by Alpha Vantage's relevance score, and summarized cleanly into a 5-point scale (`Negative`, `Slightly Negative`, `Neutral`, `Slightly Positive`, `Positive`).
2. **Rule-Based Quantitative Summarization:** Continuous financial metrics are translated into interpretable linguistic descriptors:
   - **Valuation & Scale:** Market capitalization tier (`large-cap`, `mid-cap`, `small-cap`), `P/E` quartile classification, dividend yield status, and 52-week range position.
   - **Volatility & Momentum:** `Beta` volatility relative to the market, `MACD` vs. signal line crossover regime, maximum annual drawdown, and quartile-ranked sub-period **Linear Regression** slopes (`detect_trend`).
   - **Time-Series Forecasting:** Short-horizon `auto_arima` projection (`get_arima_forecast`) predicting directional price expansion or contraction.

---

## Evaluation Methodology & Results

Because true future stock returns are unknown at inference time and justifications require domain expertise, model predictions are benchmarked against **professional Wall Street analyst consensus distributions** fetched via Yahoo Finance (`get_recommendations()`).

### Consensus Ground-Truth Criterion
Let $\mathbf{y} \in \mathbb{R}^5$ denote the analyst recommendation count vector across `[Strong Buy, Buy, Hold, Sell, Strong Sell]` corresponding to indices $\{1, 2, 3, 4, 5\}$:
- Majority consensus class: $y_{\text{majority}} = \arg\max_{i \in \{1..5\}} y_i$
- Weighted mean consensus: $y_{\text{avg}} = \frac{\sum_{i=1}^5 i \cdot y_i}{\sum_{i=1}^5 y_i}$

A prediction $y_{\text{out}} \in \{1..5\}$ is scored as **correct** if it matches the majority opinion **or** falls within the bracket surrounding the weighted average:

$$y_{\text{out}} = y_{\text{majority}} \quad \lor \quad y_{\text{out}} \in \left[\lfloor y_{\text{avg}} \rfloor, \lceil y_{\text{avg}} \rceil\right]$$

Each stock is evaluated across **3 stochastic generation trials** using majority voting to mitigate sampling variance.

### Benchmark Portfolio (20 Equities)

| Category | Tickers Evaluated | Trials / Ticker | Accuracy | Random Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **Blue-Chip Stocks (10)** | `AAPL`, `MSFT`, `KO`, `PG`, `JNJ`, `DIS`, `WMT`, `JPM`, `MCD`, `GE` | 3 (majority vote) | **40.0%** | 25.0% |
| **Growth Stocks (10)** | `TSLA`, `AMZN`, `NVDA`, `GOOG`, `META`, `NFLX`, `SHOP`, `SQ`, `CRM`, `UBER` | 3 (majority vote) | **40.0%** | 25.0% |
| **Overall Average (20)** | Full 20-stock benchmark | 60 runs total | **40.0%** | 25.0% |

---

## Module Breakdown

| File | Role |
| :--- | :--- |
| [`stock_market_analysis.ipynb`](stock_market_analysis.ipynb) | Complete end-to-end pipeline integrating Alpha Vantage news, FinBERT scoring, `auto_arima` forecasting, Llama 3.2 inference, and 20-stock evaluation. |
| [`fetch_news.py`](fetch_news.py) | Queries Alpha Vantage `NEWS_SENTIMENT` API, strips corporate legal suffixes, caches raw CSV feeds, and filters articles by relevance threshold. |
| [`fetch_company_summary.py`](fetch_company_summary.py) | Extracts Yahoo Finance company profiles, 1-year OHLCV metrics, MACD trend states, beta volatility, and converts them to natural language text (`stock_info_to_text`). |
| [`generate_system_prompt.py`](generate_system_prompt.py) | Combines company summaries and filtered news into structured financial analyst system prompts (`get_system_prompt`). |
| [`llama_model.py`](llama_model.py) | Executes CUDA-accelerated text generation using Hugging Face causal language models (`run_llama`). |
| [`evaluate.py`](evaluate.py) | Parses the LLM's earliest recommendation label via regex and validates alignment against Yahoo Finance analyst consensus (`evaluate`). |
| [`stock_price_fetching.py`](stock_price_fetching.py) | Aligns news publication timestamps with granular historical price intervals (`1d`, `1h`, `1m`) to measure inter-article price changes. |
| [`evaluation_notebook.ipynb`](evaluation_notebook.ipynb) | Interactive evaluation runner across the Blue-Chip and Growth stock baskets. |
| [`Retrieval_augmented_text_generation_revised.ipynb`](Retrieval_augmented_text_generation_revised.ipynb) | Biomedical PubMedQA RAG system comparing BioBERT vector retrieval, MultiQuery, ParentDocument, and Few-Shot prompting. |

---

## Running the Pipeline

### 1. Install Dependencies
```bash
pip install transformers torch yfinance pmdarima scikit-learn pandas numpy requests
```

### 2. Configure API Keys & Tokens
- Authenticate with Hugging Face (`huggingface-cli login`) to download `meta-llama/Llama-3.2-3B-Instruct`.
- Provide an Alpha Vantage API key to `get_news_sentiment()` in [`fetch_news.py`](fetch_news.py) (free tier supports 25 requests/day).

### 3. Execute Prompt Construction & Evaluation
Run [`stock_market_analysis.ipynb`](stock_market_analysis.ipynb) in Google Colab (T4/L4 GPU recommended) or locally:
```python
from generate_system_prompt import get_system_prompt
from evaluate import evaluate

prompt = get_system_prompt("TSLA")
# Pass prompt to Llama 3.2 model, then evaluate output:
is_aligned = evaluate(response, "TSLA")
```

---

## Authors & Citation
Authored by **Mahdi Afarideh**, **Jakob Svensson**, and **Maximilian Forsell**. For full methodological details, challenges, limitations, and ethical considerations, refer to [`Stock_Sentiment_Analysis_with_RAG.pdf`](Stock_Sentiment_Analysis_with_RAG.pdf).
