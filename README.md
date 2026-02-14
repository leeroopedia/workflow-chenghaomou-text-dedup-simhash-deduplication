# SimHash Text Deduplication

> Near-duplicate text detection using SimHash fingerprinting with bit-difference bucketing and Union-Find clustering.

## Overview

### What is this?

This pipeline detects and removes near-duplicate documents from text datasets. It works by converting each document into a compact binary fingerprint (SimHash) that preserves similarity — similar documents produce fingerprints that differ in only a few bits. Documents with fingerprints within a configurable Hamming distance are grouped together, and duplicates are removed.

### Why use this?

Large text datasets (web crawls, document collections, training corpora) frequently contain near-duplicate content that inflates dataset size, skews statistics, and degrades model training. Manually identifying duplicates is infeasible at scale. This pipeline automates the process using an efficient fingerprinting approach that avoids expensive pairwise comparisons.

### When to use this?

Use this pipeline when you need to:
- Clean training data for language models by removing near-duplicate text
- Deduplicate web crawl data where exact matching misses reformatted copies
- Detect plagiarism or content reuse across document collections
- Reduce redundancy in any large text corpus

**Example use cases:**
- Deduplicating Common Crawl or OSCAR web text before LLM pretraining
- Cleaning academic paper collections to find near-identical submissions
- Removing reformatted duplicates from news article archives

---

## Quick Start

### Prerequisites

- Python 3.10+
- Sufficient RAM for your dataset (fingerprints are compact, but the dataset itself needs to fit in memory)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-chenghaomou-text-dedup-simhash-deduplication.git
cd workflow-chenghaomou-text-dedup-simhash-deduplication
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with the default configuration
python scripts/run_pipeline.py --config config/default.toml

# Override output directory
python scripts/run_pipeline.py --config config/default.toml --output-dir results/

# Enable false positive verification
python scripts/run_pipeline.py --config config/default.toml --check-false-positive

# Use 128-bit fingerprints with stricter threshold
python scripts/run_pipeline.py --config config/default.toml --f 128 --bit-diff 4
```

---

## Project Structure

```
workflow-chenghaomou-text-dedup-simhash-deduplication/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.toml                    # Default pipeline configuration
│   └── example_with_verification.toml  # Config with false positive verification
├── scripts/
│   └── run_pipeline.py                 # Main entry point (CLI)
├── src/
│   ├── __init__.py
│   ├── pipeline.py                     # Pipeline orchestrator
│   ├── config/
│   │   ├── __init__.py
│   │   ├── pipeline_config.py          # TOML-based pipeline configuration
│   │   └── simhash_config.py           # SimHash algorithm parameters
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py                   # Dataset loading (local files / HuggingFace)
│   ├── fingerprint/
│   │   ├── __init__.py
│   │   ├── simhash.py                  # Core SimHash computation
│   │   └── permutation.py              # Bit permutation structures for bucketing
│   ├── clustering/
│   │   ├── __init__.py
│   │   └── cluster.py                  # Bucketing + Union-Find clustering
│   ├── verification/
│   │   ├── __init__.py
│   │   └── false_positive_check.py     # Optional Jaccard-based verification
│   ├── io/
│   │   ├── __init__.py
│   │   └── saver.py                    # Dataset and cluster output
│   └── utils/
│       ├── __init__.py
│       ├── hashfunc.py                 # xxHash3 wrappers
│       ├── tokenization.py             # N-gram generation
│       ├── union_find.py               # Disjoint Set Union data structure
│       ├── jaccard.py                  # Jaccard similarity computation
│       └── timer.py                    # Pipeline step timing
└── tests/
    ├── __init__.py
    ├── test_simhash.py                 # Tests for core algorithms
    └── test_config.py                  # Tests for configuration loading
```

**Why this structure?** The pipeline is organized by processing stage — each directory maps to one step in the deduplication workflow. This makes it straightforward to modify or extend individual stages (e.g., swapping the fingerprint algorithm or adding a new verification method) without affecting the rest of the pipeline.

---

## Configuration

All pipeline behavior is controlled through TOML configuration files. See `config/default.toml` for a fully commented example.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `algorithm.f` | Fingerprint bit length (64 or 128). Larger values give finer-grained similarity detection. | `64` |
| `algorithm.bit_diff` | Maximum Hamming distance to consider two documents as duplicates. | `3` |
| `algorithm.num_bucket` | Number of blocks for the permutation bucketing scheme. Must be > `bit_diff`. | `4` |
| `algorithm.ngram_size` | Size of character n-grams for tokenization. | `3` |
| `algorithm.min_length` | Minimum number of tokens for a document to be fingerprinted. | `5` |
| `algorithm.check_false_positive` | Enable Jaccard similarity verification of candidates. | `false` |
| `algorithm.jaccard_threshold` | Jaccard similarity threshold for false positive verification. | `0.5` |
| `output.skip_filtering` | If `true`, keep all documents but add cluster labels. | `false` |
| `output.save_clusters` | Save cluster assignments as a pickle file. | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline executes these steps in order:

1. **Configuration Loading** — Parses the TOML config into typed objects. SimHash-specific parameters (bit width, permutation scheme) are validated and bit permutation masks are auto-generated.

2. **Data Loading** — Loads text data from local parquet/CSV/JSON files or pre-saved HuggingFace Datasets. An internal index column is added for tracking.

3. **SimHash Fingerprinting** — Each document is tokenized into n-grams, each n-gram is hashed, and a weighted bit accumulator produces the final binary fingerprint. The fingerprint is split across bucket keys via bit permutations.

4. **Bit-Difference Bucketing & Union-Find Clustering** — Documents sharing a bucket key are compared pairwise by Hamming distance. Pairs within the `bit_diff` threshold are merged using a Union-Find data structure for transitive closure.

5. **False Positive Verification** (optional) — Candidate clusters are verified by computing exact Jaccard similarity on n-gram token sets. Only pairs meeting the `jaccard_threshold` are kept, and clusters are rebuilt from verified pairs.

6. **Duplicate Removal & Output** — Documents flagged as duplicates are removed (unless `skip_filtering` is set). The deduplicated dataset is saved to disk, optionally with cluster metadata.

### Advanced Options

```bash
# Override specific parameters from the command line
python scripts/run_pipeline.py --config config/default.toml \
    --f 128 \
    --bit-diff 4 \
    --ngram-size 5 \
    --num-proc 8 \
    --output-dir output/run_128bit

# See all available options
python scripts/run_pipeline.py --help
```

### Input Format

The pipeline expects data loadable by HuggingFace `datasets`:

- **Local files**: Parquet, CSV, or JSON files in a directory. Set `input.input_type = "local_files"` and provide `input.read_arguments.path`.
- **HuggingFace Dataset**: A pre-saved Dataset on disk. Set `input.input_type = "local_hf_dataset"` and provide the path in `input.read_arguments`.

---

## Development

### Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Each module has docstrings explaining its purpose and key functions.

---

## How SimHash Works

SimHash is a locality-sensitive hashing technique that produces compact binary fingerprints preserving cosine similarity:

1. **Tokenize** the document into n-grams
2. **Hash** each n-gram to a fixed-length bit vector
3. **Accumulate** weighted votes: +1 for each 1-bit, -1 for each 0-bit
4. **Threshold** each dimension: positive sum → 1, otherwise → 0

The resulting fingerprint has the property that similar documents produce fingerprints with small Hamming distance. The bucketing scheme uses bit permutations to efficiently find candidate pairs without exhaustive O(n²) comparison.

---

## References

- [text-dedup](https://github.com/ChenghaoMou/text-dedup) — Original implementation by Chenghao Mou
- [Detecting Near-Duplicates for Web Crawling](https://dl.acm.org/doi/10.1145/1242572.1242592) — Manku, Jain, Sarma (WWW 2007)
- [simhash-py Architecture](https://github.com/seomoz/simhash-py#architecture) — Bit permutation bucketing reference

---

## License

This project is provided under the Apache-2.0 License. See the original [text-dedup](https://github.com/ChenghaoMou/text-dedup) repository for the upstream license.
