"""Core SimHash computation - converts documents into fixed-length bit signatures.

SimHash works by:
1. Tokenizing the document into n-grams
2. Hashing each n-gram to a bit vector
3. Accumulating weighted votes: +1 for each 1-bit, -1 for each 0-bit
4. Taking the sign of each dimension to produce the final binary fingerprint

Documents with similar content produce fingerprints with small Hamming distance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from bitarray import bitarray


def unsigned_hash(obj: bytes, hash_func: Callable[[bytes], int], length: int) -> bitarray:
    """Hash an object to a bitarray of the specified byte length.

    Parameters
    ----------
    obj : bytes
        The object to hash.
    hash_func : Callable[[bytes], int]
        The hash function returning an integer.
    length : int
        The length in bytes of the output hash.

    Returns
    -------
    bitarray
        The hash as a bitarray.

    Examples
    --------
    >>> from src.utils.hashfunc import xxh3_hash
    >>> from functools import partial
    >>> hf = partial(xxh3_hash, seed=0, bits=64)
    >>> result = unsigned_hash(b"hello", hf, length=8)
    >>> len(result)
    64
    """
    result = bitarray(0)
    result.frombytes(hash_func(obj).to_bytes(length=length))
    return result


def compute(hashes: list[bitarray]) -> bitarray:
    """Compute the SimHash signature from a list of token hashes.

    Each hash contributes +1 for each 1-bit and -1 for each 0-bit.
    The final signature has a 1 where the sum is positive, 0 otherwise.

    Parameters
    ----------
    hashes : list[bitarray]
        The list of token hash bitarrays (all same length).

    Returns
    -------
    bitarray
        The SimHash fingerprint.

    Raises
    ------
    ValueError
        If the hash list is empty.

    Examples
    --------
    >>> from bitarray.util import int2ba, ba2int
    >>> sig = compute([int2ba(13352372148217134600, length=64), int2ba(5020219685658847592, length=64)])
    >>> ba2int(sig)
    74633958390507528
    """
    if not hashes:
        raise ValueError("Cannot compute SimHash from empty hash list")

    sigs = np.asarray([h.tolist() for h in hashes], dtype=int)
    sig = np.where(np.sum(2 * sigs - 1, axis=0) > 0, True, False)
    res = bitarray()
    res.extend(sig.tolist())
    return res
