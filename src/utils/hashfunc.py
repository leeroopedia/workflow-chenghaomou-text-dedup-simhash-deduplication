"""Hash function wrappers for SimHash fingerprinting."""

from typing import Literal

import xxhash


def xxh3_hash(data: bytes, seed: int = 0, bits: int | Literal[32, 64, 128] = 32) -> int:
    """Compute an xxHash3 hash of the given data.

    Parameters
    ----------
    data : bytes
        The data to hash.
    seed : int
        The seed for the hash function.
    bits : int
        The number of bits in the output hash (32, 64, or 128).

    Returns
    -------
    int
        The hash value as an integer.

    Examples
    --------
    >>> xxh3_hash(b"hello world", seed=0, bits=64)  # doctest: +SKIP
    ...
    """
    match bits:
        case 32:
            return xxhash.xxh3_64_intdigest(data, seed) & 0xFFFFFFFF
        case 64:
            return xxhash.xxh3_64_intdigest(data, seed)
        case 128:
            return xxhash.xxh3_128_intdigest(data, seed)
        case _:
            return int.from_bytes(xxhash.xxh3_128_digest(data)[: bits // 8], byteorder="big")
