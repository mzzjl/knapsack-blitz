"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Input format (stdin): first integer T, then T cases. Each case starts
with "N W" (item count, capacity) followed by N lines "weight value".
For every case print the maximum total value that fits in capacity W.

Strategy, chosen per case by size, every path exact:
  * capacity DP when N * W is small,
  * value DP when N * total_value is small,
  * meet-in-the-middle when N is small but W is huge,
  * branch-and-bound in efficiency order with a fractional-knapsack
    upper bound for everything else.
Duplicate (weight, value) items are compressed by binary splitting
before any of the above runs.
"""

import sys
from bisect import bisect_right

sys.setrecursionlimit(1000000)


def compress(items):
    """Merge identical items into O(log count) bundles."""
    counts = {}
    for w, v in items:
        counts[(w, v)] = counts.get((w, v), 0) + 1
    out = []
    for (w, v), c in counts.items():
        k = 1
        while c:
            take = min(k, c)
            out.append((w * take, v * take))
            c -= take
            k *= 2
    return out


def dp_capacity(items, cap):
    dp = [0] * (cap + 1)
    for w, v in items:
        for c in range(cap, w - 1, -1):
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    return dp[cap]


def dp_value(items, cap):
    total = sum(v for _, v in items)
    inf = float("inf")
    dp = [inf] * (total + 1)
    dp[0] = 0
    for w, v in items:
        for val in range(total, v - 1, -1):
            cand = dp[val - v] + w
            if cand < dp[val]:
                dp[val] = cand
    best = 0
    for val in range(total + 1):
        if dp[val] <= cap and val > best:
            best = val
    return best


def meet_in_middle(items, cap):
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(sw + w, sv + v) for sw, sv in res if sw + w <= cap]
        return res

    right_subs = subsets(right)
    right_subs.sort()
    # Keep only Pareto-optimal (weight, value) pairs, value increasing.
    frontier_w, frontier_v = [], []
    best_v = -1
    for w, v in right_subs:
        if v > best_v:
            frontier_w.append(w)
            frontier_v.append(v)
            best_v = v
    best = 0
    for w, v in subsets(left):
        idx = bisect_right(frontier_w, cap - w) - 1
        cand = v + (frontier_v[idx] if idx >= 0 else 0)
        if cand > best:
            best = cand
    return best


def branch_and_bound(items, cap):
    # Sort by value density, densest first; prefix sums give the
    # fractional (LP) upper bound for any suffix in O(log N).
    items = sorted(items, key=lambda it: it[1] / it[0], reverse=True)
    n = len(items)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i, (w, v) in enumerate(items):
        pref_w[i + 1] = pref_w[i] + w
        pref_v[i + 1] = pref_v[i] + v

    def bound(i, room):
        # Fractional fill of `room` from items[i:].
        lo, hi = i, n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if pref_w[mid] - pref_w[i] <= room:
                lo = mid
            else:
                hi = mid - 1
        gained = pref_v[lo] - pref_v[i]
        room -= pref_w[lo] - pref_w[i]
        if lo < n and room > 0:
            w, v = items[lo]
            gained += v * room / w
        return gained

    # Seed the incumbent with a greedy density fill so the bound
    # prunes from the very first node.
    room, best = cap, 0
    for w, v in items:
        if w <= room:
            room -= w
            best += v
    # Iterative DFS; stack entries are (index, room, value).
    stack = [(0, cap, 0)]
    while stack:
        i, room, val = stack.pop()
        if val > best:
            best = val
        if i >= n:
            continue
        if val + bound(i, room) <= best:
            continue
        w, v = items[i]
        stack.append((i + 1, room, val))          # skip item i
        if w <= room:
            stack.append((i + 1, room - w, val + v))  # take item i
    return best


def solve_case(items, cap):
    items = [(w, v) for w, v in items if 0 < w <= cap and v > 0]
    if not items or cap <= 0:
        return 0
    items = compress(items)
    items = [(w, v) for w, v in items if w <= cap]
    n = len(items)
    total_v = sum(v for _, v in items)
    if n * (cap + 1) <= 4_000_000:
        return dp_capacity(items, cap)
    if n * (total_v + 1) <= 4_000_000:
        return dp_value(items, cap)
    if n <= 36:
        return meet_in_middle(items, cap)
    return branch_and_bound(items, cap)


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    pos = 1
    out = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        n, cap = data[pos], data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            if pos + 1 >= len(data):
                break
            items.append((data[pos], data[pos + 1]))
            pos += 2
        out.append(str(solve_case(items, cap)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
