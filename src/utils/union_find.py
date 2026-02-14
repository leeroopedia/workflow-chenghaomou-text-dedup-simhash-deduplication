"""Union-Find (Disjoint Set Union) data structure for efficient clustering."""

from __future__ import annotations


class UnionFind:
    """A Union-Find data structure with path compression and union by rank.

    Used to efficiently track transitive duplicate relationships between documents.
    When document A is similar to B, and B is similar to C, all three are merged
    into the same cluster.

    Examples
    --------
    >>> uf = UnionFind()
    >>> uf.union(1, 2)
    >>> uf.union(2, 3)
    >>> uf.find(3) == uf.find(1)
    True
    """

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.rank: dict[int, int] = {}

    def find(self, x: int) -> int:
        """Find the root representative of the set containing x.

        Uses path compression for amortized near-constant time lookups.

        Parameters
        ----------
        x : int
            The element to find.

        Returns
        -------
        int
            The root representative of the set.
        """
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
            return x

        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        """Merge the sets containing x and y.

        Uses union by rank to keep the tree balanced.

        Parameters
        ----------
        x : int
            First element.
        y : int
            Second element.
        """
        root_x = self.find(x)
        root_y = self.find(y)

        if root_x == root_y:
            return

        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1

    def reset(self) -> None:
        """Reset the Union-Find structure, clearing all elements."""
        self.parent.clear()
        self.rank.clear()

    def get_clusters(self) -> dict[int, int]:
        """Get the cluster assignment for all tracked elements.

        Returns
        -------
        dict[int, int]
            A mapping from each element to its cluster root representative.
        """
        return {x: self.find(x) for x in self.parent}
