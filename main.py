"""0/1 Knapsack Blitz - exact solver, stdlib only.

Input:  T, then per case: N W, then N lines "weight value".
Output: one line per case, the maximum total value within capacity W.

Strategy is chosen per case by size, every path is exact:
  * meet-in-the-middle for small N with huge capacity,
  * capacity / value DP when that table is small,
  * branch-and-bound (efficiency order, fractional bound via prefix
    sums + bisect) for large cases, with a node budget,
  * sparse Pareto-frontier DP as the always-terminating fallback.
"""
import sys
from bisect import bisect_right


def solve_capacity(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        if w > W:
            continue
        prev = dp[:W + 1 - w]
        cand = [x + v for x in prev]
        dp[w:] = list(map(max, dp[w:], cand))
    return dp[W]


def solve_value(items, W, total_v):
    INF = W + 1
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    cur_max = 0
    for w, v in items:
        hi = cur_max
        src = dp[:hi + 1]
        cand = [x + w for x in src]
        dp[v:v + hi + 1] = list(map(min, dp[v:v + hi + 1], cand))
        cur_max += v
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def solve_mitm(items, W):
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        out = [(0, 0)]
        for w, v in part:
            out += [(sw + w, sv + v) for sw, sv in out if sw + w <= W]
        return out

    r = subsets(right)
    r.sort()
    # keep Pareto-optimal: weight ascending, value strictly increasing
    frontier = []
    best_v = -1
    for w, v in r:
        if v > best_v:
            frontier.append((w, v))
            best_v = v
    fw = [w for w, _ in frontier]
    fv = [v for _, v in frontier]
    best = 0
    for w, v in subsets(left):
        i = bisect_right(fw, W - w) - 1
        total = v + (fv[i] if i >= 0 else 0)
        if total > best:
            best = total
    return best


def solve_sparse(items, W, state_cap=None):
    """Pareto frontier DP. Returns None if frontier exceeds state_cap."""
    # frontier: parallel lists, weight asc, value strictly asc
    fw = [0]
    fv = [0]
    for w, v in items:
        if w > W:
            continue
        # shifted copy
        sw = []
        sv = []
        lim = W - w
        for i in range(len(fw)):
            if fw[i] > lim:
                break
            sw.append(fw[i] + w)
            sv.append(fv[i] + v)
        # merge fw/fv with sw/sv, pruning dominated states
        nw = []
        nv = []
        i = j = 0
        nf, ns = len(fw), len(sw)
        best_v = -1
        while i < nf or j < ns:
            if j >= ns or (i < nf and fw[i] < sw[j]):
                cw, cv = fw[i], fv[i]
                i += 1
            elif i >= nf or sw[j] < fw[i]:
                cw, cv = sw[j], sv[j]
                j += 1
            else:  # same weight: keep higher value only
                cw = fw[i]
                cv = fv[i] if fv[i] >= sv[j] else sv[j]
                i += 1
                j += 1
            if cv > best_v:
                nw.append(cw)
                nv.append(cv)
                best_v = cv
        fw, fv = nw, nv
        if state_cap is not None and len(fw) > state_cap:
            return None
    return fv[-1]


def solve_bb(items, W, node_cap):
    """Branch and bound. Returns None if node_cap exceeded."""
    # efficiency order, ties: heavier first (fewer fractional leftovers)
    items = sorted(items, key=lambda x: (-x[1] / x[0], -x[0]))
    n = len(items)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]

    # greedy lower bounds: efficiency order, and best single item
    best = 0
    cap, val = W, 0
    for w, v in items:
        if w <= cap:
            cap -= w
            val += v
    best = max(best, val, max(vs) if vs else 0)

    nodes = 0
    # stack entries: (index, cur_weight, cur_value)
    stack = [(0, 0, 0)]
    while stack:
        idx, cw, cv = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if cv > best:
            best = cv
        if idx >= n:
            continue
        # fractional bound from idx with remaining capacity
        rem = W - cw
        # furthest k with pw[k] - pw[idx] <= rem
        k = bisect_right(pw, pw[idx] + rem, idx, n + 1) - 1
        bound = cv + (pv[k] - pv[idx])
        if k < n:
            leftover = rem - (pw[k] - pw[idx])
            if leftover:
                bound += vs[k] * leftover // ws[k]
        if bound <= best:
            continue
        # exclude branch pushed first so include is explored first
        stack.append((idx + 1, cw, cv))
        w = ws[idx]
        if cw + w <= W:
            stack.append((idx + 1, cw + w, cv + vs[idx]))
    return best


def solve_case(items, W):
    base = 0
    clean = []
    for w, v in items:
        if v <= 0:
            continue
        if w <= 0:
            base += v
        elif w <= W:
            clean.append((w, v))
    items = clean
    if not items:
        return base
    total_w = sum(w for w, _ in items)
    total_v = sum(v for _, v in items)
    if total_w <= W:
        return base + total_v

    # compress many duplicate items by binary splitting (bounded knapsack)
    if len(items) >= 64:
        counts = {}
        for it in items:
            counts[it] = counts.get(it, 0) + 1
        if len(counts) * 2 < len(items):
            split = []
            for (w, v), c in counts.items():
                k = 1
                while c:
                    take = k if k < c else c
                    split.append((w * take, v * take))
                    c -= take
                    k <<= 1
            items = split

    n = len(items)
    cap_cost = n * (W + 1)
    val_cost = n * (total_v + 1)

    if cap_cost <= 1_500_000 and cap_cost <= val_cost:
        return base + solve_capacity(items, W)
    if val_cost <= 1_500_000:
        return base + solve_value(items, W, total_v)

    # Branch-and-bound first: on uncorrelated / mildly correlated data
    # it finishes in milliseconds even for thousands of items. The node
    # cap bounds the waste on hard (e.g. strongly correlated) cases.
    ans = solve_bb(items, W, node_cap=800_000)
    if ans is not None:
        return base + ans
    if n <= 40:
        return base + solve_mitm(items, W)
    # Hard case: DP table if it is at all affordable, else sparse
    # frontier with a cap, then whichever exact path remains.
    if min(cap_cost, val_cost) <= 25_000_000:
        if cap_cost <= val_cost:
            return base + solve_capacity(items, W)
        return base + solve_value(items, W, total_v)
    ans = solve_sparse(items, W, state_cap=40_000)
    if ans is not None:
        return base + ans
    if min(cap_cost, val_cost) <= 150_000_000:
        if cap_cost <= val_cost:
            return base + solve_capacity(items, W)
        return base + solve_value(items, W, total_v)
    return base + solve_sparse(items, W)


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 0
    t = data[pos]
    pos += 1
    out = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        n = data[pos]
        W = data[pos + 1]
        pos += 2
        items = []
        end = min(pos + 2 * n, len(data))
        seg = data[pos:end]
        pos = end
        items = list(zip(seg[0::2], seg[1::2]))
        out.append(str(solve_case(items, W)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
