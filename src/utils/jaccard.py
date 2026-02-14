"""Jaccard similarity computation for false positive verification."""


def jaccard_similarity(
    doc1: set[str] | set[bytes],
    doc2: set[str] | set[bytes],
) -> float:
    """Compute the Jaccard similarity between two sets of tokens.

    The Jaccard similarity is defined as |intersection| / |union|.
    Returns 1.0 if both sets are empty.

    Parameters
    ----------
    doc1 : set[str] | set[bytes]
        The first set of tokens.
    doc2 : set[str] | set[bytes]
        The second set of tokens.

    Returns
    -------
    float
        The Jaccard similarity in [0.0, 1.0].

    Examples
    --------
    >>> jaccard_similarity({"a", "b", "c"}, {"b", "c", "d"})
    0.5
    >>> jaccard_similarity(set(), set())
    1.0
    """
    if (union_size := len(doc1 | doc2)) == 0:
        return 1.0
    return len(doc1 & doc2) / union_size
