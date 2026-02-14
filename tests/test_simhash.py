"""Tests for SimHash fingerprinting and utility modules."""

import sys
from pathlib import Path

import pytest
from bitarray import bitarray
from bitarray.util import int2ba, ba2int

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.fingerprint.simhash import compute, unsigned_hash
from src.utils.hashfunc import xxh3_hash
from src.utils.jaccard import jaccard_similarity
from src.utils.tokenization import ngrams
from src.utils.union_find import UnionFind


class TestSimHashCompute:
    def test_compute_basic(self):
        h1 = int2ba(13352372148217134600, length=64)
        h2 = int2ba(5020219685658847592, length=64)
        result = compute([h1, h2])
        assert ba2int(result) == 74633958390507528

    def test_compute_single_hash(self):
        h = int2ba(42, length=64)
        result = compute([h])
        assert result == h

    def test_compute_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute([])

    def test_compute_output_length(self):
        h1 = int2ba(100, length=64)
        h2 = int2ba(200, length=64)
        result = compute([h1, h2])
        assert len(result) == 64


class TestUnsignedHash:
    def test_hash_length_64(self):
        from functools import partial
        hf = partial(xxh3_hash, seed=0, bits=64)
        result = unsigned_hash(b"hello world", hf, length=8)
        assert len(result) == 64

    def test_hash_length_128(self):
        from functools import partial
        hf = partial(xxh3_hash, seed=0, bits=128)
        result = unsigned_hash(b"hello world", hf, length=16)
        assert len(result) == 128

    def test_deterministic(self):
        from functools import partial
        hf = partial(xxh3_hash, seed=0, bits=64)
        r1 = unsigned_hash(b"test", hf, length=8)
        r2 = unsigned_hash(b"test", hf, length=8)
        assert r1 == r2


class TestJaccardSimilarity:
    def test_identical_sets(self):
        assert jaccard_similarity({"a", "b", "c"}, {"a", "b", "c"}) == 1.0

    def test_disjoint_sets(self):
        assert jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self):
        assert jaccard_similarity({"a", "b", "c"}, {"b", "c", "d"}) == 0.5

    def test_empty_sets(self):
        assert jaccard_similarity(set(), set()) == 1.0

    def test_one_empty_set(self):
        assert jaccard_similarity({"a"}, set()) == 0.0


class TestNgrams:
    def test_basic_ngrams(self):
        result = list(ngrams(["a", "b", "c", "d", "e"], n=3, min_length=5))
        assert result == [("a", "b", "c"), ("b", "c", "d"), ("c", "d", "e")]

    def test_short_sequence(self):
        result = list(ngrams(["a", "b"], n=3, min_length=5))
        assert result == []

    def test_sequence_shorter_than_n(self):
        result = list(ngrams(["a", "b", "c", "d", "e"], n=7, min_length=5))
        assert result == [("a", "b", "c", "d", "e")]


class TestUnionFind:
    def test_basic_union(self):
        uf = UnionFind()
        uf.union(1, 2)
        assert uf.find(1) == uf.find(2)

    def test_transitive_closure(self):
        uf = UnionFind()
        uf.union(1, 2)
        uf.union(2, 3)
        assert uf.find(1) == uf.find(3)

    def test_separate_components(self):
        uf = UnionFind()
        uf.union(1, 2)
        uf.union(3, 4)
        assert uf.find(1) != uf.find(3)

    def test_get_clusters(self):
        uf = UnionFind()
        uf.union(1, 2)
        uf.union(2, 3)
        clusters = uf.get_clusters()
        assert clusters[1] == clusters[2] == clusters[3]

    def test_reset(self):
        uf = UnionFind()
        uf.union(1, 2)
        uf.reset()
        assert len(uf.parent) == 0


class TestXXH3Hash:
    def test_32bit(self):
        h = xxh3_hash(b"hello", seed=0, bits=32)
        assert 0 <= h < 2**32

    def test_64bit(self):
        h = xxh3_hash(b"hello", seed=0, bits=64)
        assert 0 <= h < 2**64

    def test_128bit(self):
        h = xxh3_hash(b"hello", seed=0, bits=128)
        assert 0 <= h < 2**128

    def test_deterministic(self):
        h1 = xxh3_hash(b"test", seed=42, bits=64)
        h2 = xxh3_hash(b"test", seed=42, bits=64)
        assert h1 == h2
