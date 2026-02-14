"""SimHash algorithm configuration with bit permutation generation."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from itertools import permutations
from typing import Any

import numpy as np
from bitarray import bitarray, frozenbitarray

from src.fingerprint.permutation import Mask, Permutation
from src.utils.hashfunc import xxh3_hash
from src.utils.tokenization import ngrams


@dataclass
class SimHashConfig:
    """Configuration for the SimHash deduplication algorithm.

    Attributes
    ----------
    text_column : str
        Name of the column containing document text.
    ngram_size : int
        Size of character n-grams for tokenization.
    f : int
        Fingerprint bit length (64 or 128).
    bit_diff : int
        Maximum allowed Hamming distance between fingerprints.
    num_bucket : int
        Number of blocks for bit permutation bucketing.
    min_length : int
        Minimum number of tokens for a document to be fingerprinted.
    seed : int
        Random seed for hash functions.
    num_proc : int
        Number of parallel processes for dataset operations.
    batch_size : int
        Batch size for dataset map operations.
    check_false_positive : bool
        Whether to verify clusters with Jaccard similarity.
    jaccard_threshold : float
        Jaccard similarity threshold for false positive verification.
    index_column : str | None
        Optional name of an existing index column.
    cluster_column : str
        Name of the cluster assignment column.
    internal_index_column : str
        Name of the internal index column added during processing.
    """

    text_column: str = "text"
    ngram_size: int = 3
    f: int = 64
    bit_diff: int = 3
    num_bucket: int = 4
    min_length: int = 5
    seed: int = 42
    num_proc: int = field(default_factory=lambda: max(1, os.cpu_count() or 1))
    batch_size: int = 1000
    check_false_positive: bool = False
    jaccard_threshold: float = 0.5
    index_column: str | None = None
    cluster_column: str = "__CLUSTER__"
    internal_index_column: str = "__INDEX__"

    # Computed fields (set in __post_init__)
    _max_block_size: int = field(init=False, repr=False)
    _min_block_size: int = field(init=False, repr=False)
    _x: int = field(init=False, repr=False)
    _y: int = field(init=False, repr=False)
    _perms: list[Permutation] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.num_bucket <= self.bit_diff:
            raise ValueError(
                f"num_bucket ({self.num_bucket}) must be greater than bit_diff ({self.bit_diff})"
            )

        self._max_block_size = math.ceil(self.f / self.num_bucket)
        self._min_block_size = math.floor(self.f / self.num_bucket)

        x, y = 0, 0
        while True:
            x += 1
            if (self.f - x * self._max_block_size) % self._min_block_size == 0:
                y = (self.f - x * self._max_block_size) // self._min_block_size
                break

        assert x * self._max_block_size + y * self._min_block_size == self.f, (
            f"{x=} w/ {self._max_block_size}, {y=} w/ {self._min_block_size} are invalid"
        )
        self._x = x
        self._y = y
        self._perms = self._create_permutations()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimHashConfig:
        """Create a SimHashConfig from a dictionary (typically from TOML parsing).

        Parameters
        ----------
        data : dict[str, Any]
            Dictionary of algorithm parameters.

        Returns
        -------
        SimHashConfig
            The constructed configuration.
        """
        known_fields = {f.name for f in cls.__dataclass_fields__.values() if f.init}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)

    @property
    def hash_func(self) -> Callable[[bytes], int]:
        """Get the hash function configured for this fingerprint size."""
        return partial(xxh3_hash, seed=self.seed, bits=self.f)

    def _get_tokenize_func(self) -> Callable[[str], list[str]]:
        """Get the word tokenization function."""
        non_alpha = re.compile(r"\W", re.UNICODE)

        def tokenize(content: str) -> list[str]:
            return [t for t in non_alpha.split(content.lower()) if t]

        return tokenize

    def get_ngrams_func(self) -> Callable[[str], set[bytes]]:
        """Get a function that tokenizes text into n-gram byte sets.

        Returns
        -------
        Callable[[str], set[bytes]]
            A function that takes text and returns a set of byte n-grams.
        """
        tokenize_func = self._get_tokenize_func()

        def get_ngrams(content: str) -> set[bytes]:
            return {
                bytes(" ".join(t).lower(), "utf-8")
                for t in ngrams(tokenize_func(content), self.ngram_size, self.min_length)
            }

        return get_ngrams

    def get_embed_func(self) -> Callable[[list[str], list[int]], dict[str, Any]]:
        """Get the embedding function that computes SimHash fingerprints.

        Returns
        -------
        Callable
            A function that takes text and index columns and returns fingerprint data.
        """
        from src.fingerprint.simhash import compute, unsigned_hash

        tokenizer = self.get_ngrams_func()

        def embed(text_col: list[str], idx_col: list[int]) -> dict[str, Any]:
            tokens = tokenizer(text_col[0])
            if tokens:
                sig = compute([
                    unsigned_hash(t, self.hash_func, length=self.f // 8)
                    for t in tokens
                ])
            else:
                sig = bitarray(self.f)
                sig.setall(0)

            keys: list[tuple[bytes, bytes]] = []
            if self._perms:
                for perm in self._perms:
                    keys.append((
                        perm.search_mask.tobytes(),
                        (perm.permute(sig) & perm.search_mask).tobytes(),
                    ))
            val = sig.tobytes()
            return {
                "__key__": keys,
                "__val__": [val for _ in keys],
                self.internal_index_column: [idx_col[0] for _ in keys],
            }

        return embed

    def _create_permutations(self) -> list[Permutation]:
        """Create bit permutations for the bucketing scheme.

        Returns
        -------
        list[Permutation]
            The list of permutation objects for bucket key generation.
        """
        masks: list[Mask] = []
        start = end = 0

        for _ in range(self.num_bucket):
            block_size = self._max_block_size if self._x > 0 else self._min_block_size
            start, end = end, min(end + block_size, self.f)
            if start >= end:
                break
            mask: bitarray = bitarray(self.f)
            mask.setall(0)
            mask[start:end] = 1
            masks.append(Mask(val=mask, width=end - start, start=start, end=end))

        results: list[Permutation] = []
        indices = set(range(len(masks)))
        for fixed in permutations(indices, self.num_bucket - self.bit_diff):
            changing = sorted(indices - set(fixed))
            blocks = [masks[i] for i in fixed] + [masks[i] for i in changing]
            results.append(Permutation(self.f, self.bit_diff, self.num_bucket, blocks))

        return results
