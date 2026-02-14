"""False positive verification using Jaccard similarity on n-gram token sets.

SimHash bucketing can produce false positives — document pairs that land in the
same bucket but are not truly near-duplicates. This module verifies candidate
clusters by computing exact Jaccard similarity between all pairs within each
cluster, then re-clusters using only verified pairs.
"""

from __future__ import annotations

import logging
from collections import defaultdict

from datasets import Dataset

from src.config.simhash_config import SimHashConfig
from src.utils.jaccard import jaccard_similarity
from src.utils.union_find import UnionFind

logger = logging.getLogger(__name__)


def check_false_positives(
    algo: SimHashConfig,
    ds: Dataset,
) -> tuple[Dataset, dict[int, int]]:
    """Verify candidate clusters using Jaccard similarity.

    Filters the dataset to candidates (documents marked as duplicates),
    groups them by cluster, and performs pairwise Jaccard similarity
    comparison within each cluster. Only pairs meeting the threshold
    are kept, and clusters are rebuilt from verified pairs.

    Parameters
    ----------
    algo : SimHashConfig
        The algorithm configuration with threshold and tokenizer settings.
    ds : Dataset
        The dataset with cluster assignments and ``__duplicate__`` flags.

    Returns
    -------
    tuple[Dataset, dict[int, int]]
        The updated dataset with refined cluster assignments, and
        the new verified parent mapping.
    """
    ds_candidates: Dataset = ds.filter(
        function=lambda x: x["__duplicate__"],
        num_proc=algo.num_proc,
    )

    if len(ds_candidates) == 0:
        logger.info("No candidates to verify")
        return ds, {}

    # Group candidates by cluster
    cluster_groups: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for record in ds_candidates:
        cluster_id = record[algo.cluster_column]
        idx = record[algo.internal_index_column]
        text = record[algo.text_column]
        cluster_groups[cluster_id].append((idx, text))

    cluster_num = len(cluster_groups)
    tokenizer = algo.get_ngrams_func()

    verified_pairs = 0
    true_pairs: list[tuple[int, int, int]] = []

    for cluster_id, members in cluster_groups.items():
        if len(members) < 2:
            continue

        for i, (idx1, text1) in enumerate(members):
            tokens1 = set(tokenizer(text1))
            for j in range(i + 1, len(members)):
                idx2, text2 = members[j]
                verified_pairs += 1

                tokens2 = set(tokenizer(text2))
                similarity = jaccard_similarity(tokens1, tokens2)

                if similarity >= algo.jaccard_threshold:
                    true_pairs.append((idx1, idx2, cluster_id))

    # Build new cluster assignments from verified pairs
    uf = UnionFind()
    for idx1, idx2, _ in true_pairs:
        uf.union(idx1, idx2)

    new_parents = uf.get_clusters()
    new_parents = {k: v for k, v in new_parents.items() if k != v}

    total_true_positives = len(new_parents)
    total_false_positives = len(ds_candidates) - total_true_positives
    total_true_positive_clusters = len(set(new_parents.values()))

    logger.info(f"Verified {cluster_num} clusters / {verified_pairs} pairs")
    logger.info(f"False Positives : {total_false_positives}")
    logger.info(f"True Positives  : {total_true_positives}")
    logger.info(f"True Clusters   : {total_true_positive_clusters}")

    # Update cluster assignments
    ds = ds.map(
        function=lambda record: {
            algo.cluster_column: new_parents.get(
                record[algo.internal_index_column],
                record[algo.internal_index_column],
            )
        },
        with_indices=False,
        num_proc=algo.num_proc,
        desc="Updating clusters after verification...",
    )

    return ds, new_parents
