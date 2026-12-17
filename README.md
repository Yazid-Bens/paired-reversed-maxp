# Paired Reversed Chunk MaxP: A Black-Box Indexing Method to Reduce End-of-Passage Position Bias in Dense Retrievers

**Authors:** Mohamed El Yazid Bensirat<sup>1</sup> and [Mohammed SALEM](https://orcid.org/0000-0001-7052-5978)<sup>1,2</sup>  
**Affiliation:** <sup>1</sup>LISYS Lab, University of Mascara, Algeria  
**Contact:** `bensamine29@gmail.com` | `salem@univ-mascara.dz`  
**Paper:** [PDF](paper/paired_reversed_maxp_paper.pdf) *(add the compiled PDF to `paper/` if you upload it)*

---

## Abstract

Dense text retrievers often favor the start of a passage and lose accuracy when the needed fact sits near the end. Existing fixes either retrain the encoder on balanced data or edit its internal attention weights during indexing. Both options fail when a system uses frozen weights, optimized attention kernels, or a hosted embedding API. We test a simple black-box indexing method called **Paired Reversed Chunk MaxP**. At indexing time, each passage is split into sentences and reversed at the sentence level. A frozen encoder embeds both the original passage and the reversed copy, storing two vectors under the same document identifier. At query time, the query is encoded once in normal order, each passage is scored by the maximum similarity of its two vectors (*MaxP*), and the original untouched text is passed to the reader.

Across four frozen embedding models on an aligned 3,000-query *FineWeb-PosQ* subset (9,579 passages), the method raises mean end-of-passage nDCG@10 from **72.79** to **84.47** (**+11.68** points), lifts harmonic mean (HM) from **79.99** to **84.88**, and cuts the Positional Sensitivity Index (PSI) from **0.176** to **0.062** (**-64.9%**), while lowering start-of-passage nDCG@10 by only **0.71** points. It beats 1-vector averaging baselines on HM for all four models and gives lower PSI and higher end scores than matched 2-vector half-splitting, though half-splitting stays stronger on middle passages and edges HM on three of four models. On *SQuAD-PosQ* (10,000 queries), it lowers PSI by **54.8%–74.6%** across three models. On *NanoBEIR-en* (13 datasets), average nDCG@10 changes by **+0.08** points, showing no general drop. In an ablation, sentence reversal outperforms word and paragraph reversal on both HM and PSI while keeping query search time around **0.21–0.24 ms** per query (vs. 0.05 ms for the baseline). In downstream RAG with `bge-m3` and a local `Qwen3-8B` generator (600 queries), Hit@3 increases by **+2.33** points overall (*p* = 0.0030) and **+6.00** at the 500+ tail (*p* = 0.0032); overall F1 rises by **+1.10** (*p* = 0.1242, not significant), while tail F1 improves significantly (**+2.84** on 400+–500+, *p* = 0.0388; **+3.46** on 500+, *p* = 0.0346).

## How It Works

1. **Sentence-reverse at index time:** Split each passage into sentences `[s_1, ..., s_n]` with NLTK `sent_tokenize` and form `d_rev = [s_n, ..., s_1]` (leave `d` unchanged when `n <= 1`). Words inside each sentence stay in normal order.
2. **Store two vectors per passage:** Encode both `d` and `d_rev` with the same frozen encoder (L2-normalized) and store both vectors pointing to the same `doc_id` (2x vector index, 2x one-time offline encoding; raw text is stored once).
3. **Score with MaxP at query time:** Encode the query `q` once in normal order, retrieve the top-`2k` vectors, keep `max(e_q · e_orig, e_q · e_rev)` per `doc_id`, and send the **original untouched text** to the generator.

```python
from nltk.tokenize import sent_tokenize

def reverse_sentences(text: str) -> str:
    sents = sent_tokenize(text)
    return text if len(sents) <= 1 else " ".join(reversed(sents))
```

## Main Results

### FineWeb-PosQ-Tiny (4-Model Mean, 9,579 Passages, 3,000 Queries, FP32)

Evaluated across `Qwen3-Embedding-0.6B`, `BAAI/bge-m3`, `Alibaba-NLP/gte-multilingual-base`, and `Alibaba-NLP/gte-base-en-v1.5` (`max_seq_length=2048`). Full per-model tables are in `src/results/fix5_step3_all_models_fp32.csv`.

| Method | Vecs/doc | Begin | Middle | End | HM (↑) | PSI (↓) | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unmodified Baseline | 1 | 88.37 | 80.45 | 72.79 | 79.99 | 0.176 | 77.71 |
| **Paired Reversed MaxP (Ours)** | 2 | 87.66 | 82.68 | **84.47** | 84.88 | 0.062 | 82.47 |
| 1-Vector Mean (ReverseEOL-style) | 1 | 85.75 | 82.23 | 81.62 | 83.15 | 0.053 | 80.51 |
| 2-Way Half-Split MaxP | 2 | **88.53** | **86.12** | 80.80 | **85.02** | 0.088 | **82.74** |
| Segment Embed Avg (SEA) | 1 | 81.78 | 84.02 | 80.49 | 82.06 | **0.043** | 79.23 |

![FineWeb-PosQ-Tiny bucket-level nDCG@10 and HM across four models](assets/fig_fineweb_posq.png)

### Summary of Other Experiments

- **SQuAD-PosQ-Tiny** (10,000 queries, 20,081 Wikipedia passages, 3 models, FP16): PSI drops from `0.135 -> 0.053` (-60.7%) on `Qwen3-Embedding-0.6B`, `0.104 -> 0.047` (-54.8%) on `bge-m3`, and `0.063 -> 0.016` (-74.6%) on `gte-multilingual-base`, beating 2-Way Half-Split MaxP on both PSI and the `500+` tail on all three models (while Half-Split scores higher overall HM due to `0+` chunk-shortening gains).
- **NanoBEIR-en** (13 datasets, 3 models, FP32): Mean nDCG@10 moves by `+0.08` across all 39 model-dataset pairs (19 wins, 3 ties, 17 losses): `Qwen3-Embedding-0.6B` `-0.25`, `bge-m3` `+0.26`, `gte-multilingual-base` `+0.23`.
- **Granularity Ablation** (aligned 9,579 passages, 3,000 queries, FP16): Sentence-reversed MaxP beats word- and paragraph-reversed MaxP on HM, PSI, and MRR@10 for both `Qwen3-Embedding-0.6B` (HM `82.99`, PSI `0.061`) and `bge-m3` (HM `85.31`, PSI `0.077`).
- **Downstream RAG QA** (600 stratified SQuAD-PosQ queries, `bge-m3` top-3 + `qwen3:8b`, two-sided paired bootstrap with 10,000 resamples):
  - Overall (*n* = 600): Hit@3 `+2.33` (*p* = 0.0030), EM `+1.50` (*p* = 0.0562, ns), F1 `+1.10` (*p* = 0.1242, ns).
  - Tail 400+ & 500+ (*n* = 200): Hit@3 `+4.00` (*p* = 0.0050), EM `+2.50` (*p* = 0.0584, ns), F1 `+2.84` (*p* = 0.0388).
  - 500+ only (*n* = 100): Hit@3 `+6.00` (*p* = 0.0032), EM `+3.00` (*p* = 0.1026, ns), F1 `+3.46` (*p* = 0.0346).

## Main Trade-Offs and Limitations

- **2x vector index and 2x offline encoding:** Works with zero internal model hooks or hyperparameters, at the cost of twice the vector memory and twice the one-time encoding time. Raw passage text is still stored once.
- **Middle-of-passage accuracy:** Reversing sentences moves the end to the front, leaving the middle roughly in place. Matched 2-way half-splitting remains stronger on middle passages (`+3.45` mean Middle nDCG@10 on *FineWeb-PosQ-Tiny*).
- **Scope:** All four tested models use single-token pooling (`[CLS]` or last-token); mean-pooled encoders, hosted APIs, non-English benchmarks, and a direct head-to-head run against *CLS-Soft* are left for future work.

## Repository Structure

```text
paired-reversed-maxp/
├── assets/
│   └── fig_fineweb_posq.png
├── src/
│   └── setup.ipynb
├── src/results/
│   ├── fix5_step3_all_models_fp32.csv
│   ├── step5a_nanobeir.csv
│   ├── step5b_squad_posq.csv
│   ├── fix5_step5c_granularity_aligned_9579.csv
│   └── step6_rag_qa.csv
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup and Reproduction

Experiments were run on a single desktop PC (NVIDIA RTX 3080 10 GB VRAM, AMD Ryzen 5 5500, 32 GB RAM) with Python 3.13, `torch 2.15.0` (`cu128`), `sentence-transformers 6.3.0`, `transformers 5.27.1`, `datasets 5.2.0`, `ranx 0.3.21`, and NLTK `punkt_tab`.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Install PyTorch matching your CUDA version, then install dependencies
pip install -r requirements.txt

# 3. Download NLTK sentence tokenizer data
python -c "import nltk; nltk.download('punkt_tab')"
```

For the downstream RAG QA experiment (Step 6) only, install [Ollama](https://ollama.com/) and pull the local generator:

```bash
ollama pull qwen3:8b
```

Run the notebook cells in order to regenerate the CSV files in `src/results/`. Datasets (`NovaSearch/FineWeb-PosQ`, SQuAD 2.0, and NanoBEIR-en) and embedding models are downloaded automatically from Hugging Face on first run (see [NovaSearch/FineWeb-PosQ](https://huggingface.co/datasets/NovaSearch/FineWeb-PosQ)).

## Citation

If you use this code or results in your work, please cite:

```bibtex
@misc{bensirat2026pairedreversed,
  title        = {Paired Reversed Chunk MaxP: A Black-Box Indexing Method to Reduce End-of-Passage Position Bias in Dense Retrievers},
  author       = {Bensirat, Mohamed El Yazid and Salem, Mohammed},
  year         = {2026},
  howpublished = {\url{https://github.com/Yazid-Bens/paired-reversed-maxp}},
  note         = {LISYS Lab, University of Mascara, Algeria}
}
```

## License

This project is released under the [MIT License](LICENSE).
