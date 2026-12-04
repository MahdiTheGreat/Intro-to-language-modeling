# Topic Modeling with Latent Dirichlet Allocation (Collapsed Gibbs Sampling)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Topic Modeling](https://img.shields.io/badge/Algorithm-LDA%20%7C%20Collapsed%20Gibbs%20Sampling-green.svg)](lda_topic_modeling.ipynb)
[![Evaluation](https://img.shields.io/badge/Metric-UMass%20Topic%20Coherence-purple.svg)](#evaluation--results)

A from-scratch implementation of **Latent Dirichlet Allocation (LDA)** using **Collapsed Gibbs Sampling** for unsupervised topic discovery over the *20 Newsgroups* corpus (`sklearn.datasets.fetch_20newsgroups`), evaluated intrinsically with **UMass Topic Coherence**.

---

## Methodology

### Generative Model & Inference
In LDA (Blei et al., 2003), each document $d$ in a corpus of size $D$ is modeled as a mixture over $K$ latent topics $\theta_d \sim \text{Dir}(\alpha)$, where each topic $k$ defines a multinomial distribution over a vocabulary of size $V$, $\phi_k \sim \text{Dir}(\beta)$. Because exact posterior inference $p(z, \theta, \phi \mid w)$ is intractable, topic assignments $z_{d,n}$ are approximated via **Collapsed Gibbs Sampling** (`lda_gibbs_sampling`), iteratively resampling each word token's topic assignment conditioned on the remaining corpus assignments using count matrices:
- $n_{d,k}$: number of tokens in document $d$ assigned to topic $k$
- $n_{k,w}$: count of vocabulary term $w$ assigned to topic $k$
- $n_k$: total tokens assigned to topic $k$ across the corpus

### Corpus Preprocessing
- **Dataset:** 80% training split of the *20 Newsgroups* dataset (~18,000 newsgroup documents across 20 discussion categories).
- **Filtering:** Stripped email headers and footers (`extract_body`), removed non-alphabetic characters, filtered English stop words, and pruned infrequent vocabulary terms occurring fewer than 10 times across the corpus.

---

## Evaluation & Results

Models were trained for **150 Gibbs sampling iterations** across four combinations of topic count $K \in \{5, 10\}$ and symmetric Dirichlet priors $\alpha = \beta \in \{0.1, 0.01\}$, and evaluated using **UMass Coherence** (Mimno et al., 2011) over the top $M = 20$ highest-probability terms $V^{(k)}$ per topic:

$$C(k, V^{(k)}) = \sum_{m=2}^{M} \sum_{l=1}^{m-1} \ln \frac{D(v_m^{(k)}, v_l^{(k)}) + 1}{D(v_m^{(k)})}$$

where $D(v)$ is document frequency and $D(v_m, v_l)$ is pairwise co-document frequency.

| Topic Count ($K$) | Dirichlet Priors ($\alpha = \beta$) | Average UMass Score |
| :---: | :---: | :---: |
| $K = 5$ | $0.1$ | `-37.5995` |
| $K = 5$ | $0.01$ | `-37.8211` |
| $K = 10$ | $0.1$ | `-33.0151` |
| **$K = 10$** | **$0.01$** | **`-32.5916`** |

### Discovered Topics ($K = 10, \alpha = \beta = 0.01$)
Top-ranked terms clearly separate distinct semantic themes:
- **Topic 1 (Religion & Skepticism):** `atheists`, `morality`, `atheism`, `religions`, `intellect`, `scepticism`, `gospel`, `theology`
- **Topic 3 (Motorcycles & Automotive):** `bike`, `bmw`, `honda`, `motorcycle`, `motorcycles`, `gear`, `tires`, `yamaha`, `harley`
- **Topic 4 (Middle East Geopolitics):** `israeli`, `turkish`, `armenia`, `muslim`, `arab`, `turks`, `soldiers`, `turkey`, `israelis`
- **Topic 5 (Cryptography & Security):** `encryption`, `escrow`, `crypto`, `pgp`, `wiretap`, `cryptography`, `privacy`, `clipper`, `rsa`, `nsa`
- **Topic 7 (Ice Hockey & Sports):** `hockey`, `nhl`, `detroit`, `playoffs`, `braves`, `leafs`, `pitching`, `penguins`, `bruins`
- **Topic 8 (Graphics & Windowing Systems):** `bios`, `font`, `fonts`, `svga`, `xlib`, `sparc`, `openwindows`, `xterm`, `xview`
- **Topic 9 (Space & Aerospace):** `lunar`, `planetary`, `spacecraft`, `orbital`, `propulsion`, `engines`, `satellites`, `payloads`

### Discussion
Although extracted topics exhibit strong semantic cohesion to human readers, absolute UMass scores remain negative due to pairwise co-occurrence sparsity across relatively short forum posts. Future extensions include replacing UMass with embedding-aware coherence ($C_V$) and modeling multi-word collocations (e.g., `Mac OS`, `Windows XP`).

---

## Notebook
Open [`lda_topic_modeling.ipynb`](lda_topic_modeling.ipynb) for the complete implementation, preprocessing pipeline, Collapsed Gibbs Sampler, and topic-word visualizations.
