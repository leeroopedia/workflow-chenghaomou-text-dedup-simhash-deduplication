"""SimHash deduplication pipeline orchestrator.

Coordinates the full end-to-end workflow:
1. Configuration loading
2. Data loading
3. SimHash fingerprinting
4. Bit-difference bucketing and Union-Find clustering
5. Optional false positive verification
6. Duplicate removal and output
"""

from __future__ import annotations

import logging

from datasets import Dataset

from src.clustering.cluster import assign_clusters, cluster
from src.config.pipeline_config import PipelineConfig
from src.config.simhash_config import SimHashConfig
from src.data.loader import load_and_preprocess
from src.io.saver import save_dataset
from src.utils.timer import Timer
from src.verification.false_positive_check import check_false_positives

logger = logging.getLogger(__name__)


def fingerprint(algo: SimHashConfig, ds: Dataset) -> Dataset:
    """Compute SimHash fingerprints for each document.

    Parameters
    ----------
    algo : SimHashConfig
        The algorithm configuration.
    ds : Dataset
        The input dataset with text and index columns.

    Returns
    -------
    Dataset
        A dataset with fingerprint columns (``__key__``, ``__val__``, index).
    """
    embedded: Dataset = ds.map(
        function=algo.get_embed_func(),
        input_columns=[algo.text_column, algo.internal_index_column],
        remove_columns=[
            col for col in ds.column_names if col != algo.internal_index_column
        ],
        num_proc=algo.num_proc,
        with_indices=False,
        batched=True,
        batch_size=1,
        desc="Computing SimHash fingerprints...",
    )
    return embedded


def remove_duplicates(
    algo: SimHashConfig,
    ds: Dataset,
    skip_filtering: bool = False,
) -> Dataset:
    """Remove documents marked as duplicates.

    Parameters
    ----------
    algo : SimHashConfig
        The algorithm configuration.
    ds : Dataset
        The dataset with ``__duplicate__`` column.
    skip_filtering : bool
        If True, keep all documents (useful when you want cluster labels only).

    Returns
    -------
    Dataset
        The filtered dataset (or original if skip_filtering is True).
    """
    if not skip_filtering:
        result: Dataset = ds.filter(
            function=lambda record: not record["__duplicate__"],
            with_indices=False,
            num_proc=algo.num_proc,
            desc="Removing duplicates...",
        )
        return result
    return ds


def run_pipeline(config: PipelineConfig, algo: SimHashConfig) -> None:
    """Execute the full SimHash deduplication pipeline.

    Parameters
    ----------
    config : PipelineConfig
        The pipeline configuration.
    algo : SimHashConfig
        The SimHash algorithm configuration.
    """
    timer = Timer()

    with timer("Total"):
        with timer("Data Loading"):
            ds, original_len = load_and_preprocess(config, algo)

        with timer("SimHash Fingerprinting"):
            embedded = fingerprint(algo, ds)

        with timer("Clustering"):
            assignment = cluster(algo, embedded)
            ds = assign_clusters(algo, ds, assignment)

        with timer("False Positive Verification"):
            if algo.check_false_positive:
                ds, assignment = check_false_positives(algo, ds)
            else:
                logger.info("Skipping false positive verification (disabled)")

        with timer("Duplicate Removal"):
            final_data = remove_duplicates(algo, ds, config.output.skip_filtering)

        with timer("Saving"):
            save_dataset(config, algo, final_data=final_data, clusters=assignment)

        with timer("Cleanup"):
            if config.output.clean_cache:
                ds.cleanup_cache_files()
                final_data.cleanup_cache_files()
                logger.info("Cleaned up cache files")

    timer.report({
        "Documents before": original_len,
        "Documents after": len(final_data),
        "Duplicates removed": original_len - len(final_data),
    })
