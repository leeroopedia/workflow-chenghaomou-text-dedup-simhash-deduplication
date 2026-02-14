"""Bit permutation structures for SimHash bucketing.

SimHash uses bit permutations to create multiple "views" of each fingerprint,
enabling efficient candidate pair generation. Each permutation rearranges the
bits so that a prefix comparison can catch documents differing in up to k bits.

Reference: https://github.com/seomoz/simhash-py#architecture
"""

from __future__ import annotations

from typing import NamedTuple

from bitarray import bitarray, frozenbitarray


class Mask(NamedTuple):
    """A bit mask representing a contiguous block within a fingerprint.

    Attributes
    ----------
    val : bitarray
        The bit mask (1s in the block region, 0s elsewhere).
    width : int
        The number of bits in the block.
    start : int
        The start bit position (inclusive).
    end : int
        The end bit position (exclusive).
    """

    val: bitarray
    width: int
    start: int
    end: int

    def permute(self, x: bitarray, offset: int) -> bitarray:
        """Apply this mask to extract and shift bits from x."""
        if offset > 0:
            return (x & self.val) << offset
        return (x & self.val) >> -offset

    def reverse(self, x: bitarray, offset: int) -> bitarray:
        """Reverse the permutation to restore original bit positions."""
        if offset > 0:
            return (x & self.val) >> offset
        return (x & self.val) << -offset

    def reversed(self, offset: int) -> Mask:
        """Create a reversed mask for the inverse permutation."""
        if offset > 0:
            return Mask(val=self.val << offset, width=self.width, start=self.start, end=self.end)
        return Mask(val=self.val >> -offset, width=self.width, start=self.start, end=self.end)


class Permutation:
    """A bit permutation that rearranges fingerprint blocks for bucket key generation.

    The permutation moves selected "fixed" blocks to the prefix of the fingerprint.
    Documents sharing the same prefix (after permutation) land in the same bucket,
    enabling efficient Hamming distance comparison within buckets.

    Parameters
    ----------
    f : int
        The fingerprint bit length.
    k : int
        The bit difference allowed.
    b : int
        The number of blocks.
    masks : list[Mask]
        The ordered block masks defining this permutation.
    """

    def __init__(self, f: int, k: int, b: int, masks: list[Mask]) -> None:
        self.f = f
        self.k = k
        self.b = b

        width: int = 0
        self.widths: list[int] = []
        self.offsets: list[int] = []
        self.reverse_masks: list[Mask] = []
        self.masks: list[Mask] = []

        for mask in masks:
            offset = mask.start - width
            width += mask.width

            self.widths.append(mask.width)
            self.offsets.append(offset)
            self.masks.append(mask)
            self.reverse_masks.append(mask.reversed(offset))

        if sum(self.widths) != f:
            raise ValueError(
                f"Block widths sum {sum(self.widths)} != fingerprint size {f}"
            )

        prefix_width = sum(self.widths[: b - k])
        self.search_mask: frozenbitarray = frozenbitarray(self._make_prefix_mask(f, prefix_width))

    @staticmethod
    def _make_prefix_mask(f: int, prefix_width: int) -> bitarray:
        mask = bitarray(f)
        mask.setall(0)
        mask[:prefix_width] = 1
        return mask

    def permute(self, x: bitarray) -> bitarray:
        """Permute the fingerprint by rearranging blocks.

        Parameters
        ----------
        x : bitarray
            The fingerprint to permute.

        Returns
        -------
        bitarray
            The permuted fingerprint.
        """
        result = bitarray(self.f)
        result.setall(0)
        for mask, offset in zip(self.masks, self.offsets, strict=True):
            result |= mask.permute(x, offset)
        return result

    def reverse(self, x: bitarray) -> bitarray:
        """Reverse the permutation to recover the original fingerprint.

        Parameters
        ----------
        x : bitarray
            The permuted fingerprint.

        Returns
        -------
        bitarray
            The original fingerprint.
        """
        result = bitarray(self.f)
        result.setall(0)
        for mask, offset in zip(self.reverse_masks, self.offsets, strict=True):
            result |= mask.reverse(x, offset)
        return result
