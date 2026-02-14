"""N-gram tokenization utilities."""

from collections.abc import Iterator
from itertools import tee


def ngrams(sequence: list[str], n: int, min_length: int = 5) -> Iterator[tuple[str, ...]]:
    """Generate n-grams from a sequence of tokens.

    Parameters
    ----------
    sequence : list[str]
        The sequence of tokens.
    n : int
        The n-gram size.
    min_length : int
        Minimum sequence length to produce n-grams. Sequences shorter than
        this return an empty iterator.

    Returns
    -------
    Iterator[tuple[str, ...]]
        An iterator of n-gram tuples.

    Examples
    --------
    >>> list(ngrams(["a", "b", "c", "d", "e"], n=3, min_length=5))
    [('a', 'b', 'c'), ('b', 'c', 'd'), ('c', 'd', 'e')]
    >>> list(ngrams(["a", "b"], n=3, min_length=5))
    []
    """
    if len(sequence) < min_length:
        return iter([])
    if len(sequence) < n:
        return iter([tuple(sequence)])
    iterables = tee(iter(sequence), n)
    for i, sub_iterable in enumerate(iterables):
        for _ in range(i):
            next(sub_iterable, None)
    return zip(*iterables, strict=False)
