"""Save deduplicated datasets and cluster metadata to disk."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

from datasets import Dataset

from src.config.pipeline_config import PipelineConfig
from src.config.simhash_config import SimHashConfig

logger = logging.getLogger(__name__)


def save_dataset(
    config: PipelineConfig,
    algo: SimHashConfig,
    final_data: Dataset,
    clusters: dict[int, int],
) -> None:
    """Save the deduplicated dataset and optional cluster metadata.

    Parameters
    ----------
    config : PipelineConfig
        The pipeline configuration with output settings.
    algo : SimHashConfig
        The algorithm configuration specifying column names.
    final_data : Dataset
        The deduplicated dataset to save.
    clusters : dict[int, int]
        The cluster assignments (child -> parent mapping).
    """
    output_dir = Path(config.output.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.output.save_clusters:
        if not config.output.keep_index_column:
            logger.warning("Saving clusters requires keep_index_column; enabling it.")
            config.output.keep_index_column = True
        clusters_path = output_dir / "clusters.pickle"
        with open(clusters_path, "wb") as f:
            pickle.dump(clusters, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Saved cluster assignments to {clusters_path}")

    columns_to_remove: set[str] = {
        algo.internal_index_column,
        algo.cluster_column,
    }
    if config.output.keep_index_column:
        columns_to_remove.discard(algo.internal_index_column)
    if config.output.keep_cluster_column or config.output.save_clusters:
        columns_to_remove.discard(algo.cluster_column)

    columns_to_remove_filtered = [
        col for col in columns_to_remove if col in final_data.column_names
    ]
    if columns_to_remove_filtered:
        final_data = final_data.remove_columns(columns_to_remove_filtered)

    final_data.save_to_disk(config.output.output_dir, num_proc=algo.num_proc)
    logger.info(f"Saved deduplicated dataset to {config.output.output_dir}")
