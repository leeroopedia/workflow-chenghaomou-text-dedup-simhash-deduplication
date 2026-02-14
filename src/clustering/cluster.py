"""Bit-difference bucketing and Union-Find clustering for SimHash fingerprints.

Documents are grouped into buckets by their permuted fingerprint prefix.
Within each bucket, pairs with Hamming distance <= bit_diff are merged
using a Union-Find data structure for transitive closure.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from bitarray import frozenbitarray
from datasets import Dataset

from src.config.simhash_config import SimHashConfig
from src.utils.union_find import UnionFind

logger = logging.getLogger(__name__)


def cluster(algo: SimHashConfig, ds: Dataset) -> dict[int, int]:
    """Cluster documents by comparing SimHash fingerprints within buckets.

    Documents sharing a bucket key (permuted fingerprint prefix) are compared
    pairwise. Pairs with Hamming distance at or below ``algo.bit_diff`` are
    merged in a Union-Find structure.

    Parameters
    ----------
    algo : SimHashConfig
        The algorithm configuration.
    ds : Dataset
        The fingerprinted dataset with ``__key__``, ``__val__``, and index columns.

    Returns
    -------
    dict[int, int]
        Mapping from child document index to parent (cluster representative).
        Only non-trivial entries (child != parent) are included.
    """
    uf = UnionFind()
    buckets: dict[Any, list[tuple[int, frozenbitarray]]] = defaultdict(list)

    indices = ds[algo.internal_index_column]
    keys_list = ds["__key__"]
    vals_list = ds["__val__"]

    total = len(ds)
    log_interval = max(1, total // 10)

    for i, (idx, key, sig_bytes) in enumerate(
        zip(indices, keys_list, vals_list, strict=True)
    ):
        sig = frozenbitarray(buffer=sig_bytes)
        key_tuple = tuple(key)

        for other_idx, other_sig in buckets[key_tuple]:
            if other_idx == idx:
                continue
            if (sig ^ other_sig).count(1) <= algo.bit_diff:
                uf.union(idx, other_idx)

        buckets[key_tuple].append((idx, sig))

        if (i + 1) % log_interval == 0:
            logger.info(f"Clustering progress: {i + 1}/{total}")

    clusters = uf.get_clusters()
    result = {k: v for k, v in clusters.items() if k != v}
    logger.info(f"Found {len(result)} duplicate documents across {len(set(result.values()))} clusters")
    return result


def assign_clusters(
    algo: SimHashConfig,
    ds: Dataset,
    parents: dict[int, int],
) -> Dataset:
    """Assign cluster IDs and duplicate flags to each document.

    Parameters
    ----------
    algo : SimHashConfig
        The algorithm configuration.
    ds : Dataset
        The original dataset.
    parents : dict[int, int]
        The cluster assignment mapping (child -> parent).

    Returns
    -------
    Dataset
        The dataset with added cluster and duplicate columns.
    """
    ds = ds.map(
        function=lambda record: {
            algo.cluster_column: parents.get(
                record[algo.internal_index_column],
                record[algo.internal_index_column],
            ),
            "__duplicate__": record[algo.internal_index_column] in parents,
        },
        with_indices=False,
        num_proc=algo.num_proc,
        desc="Assigning clusters...",
    )
    return ds
