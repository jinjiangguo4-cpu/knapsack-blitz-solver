# Exact 0/1 knapsack solver (Python 3.13, standard library only).
#
# Reads one batch of cases from /input/<id>.in (the only file in /input)
# and writes one maximum total value per case to /output/<id>.out.
# Standard input is closed and standard output is not read.
#
# Per case the cheapest exact method is chosen:
#   * all usable items fit -> their total value (O(n) sum);
#   * DP over capacities (n * W small);
#   * DP over values (n * total value small);
#   * meet in the middle (n <= 30, huge W and values);
#   * Pareto-frontier list as a fallback.
# No randomness, no clock reads, no network; output is deterministic.

import os
from bisect import bisect_right

INF = 10 ** 30
MAX_ARRAY = 2000000  # largest DP array we are willing to allocate


def solve_case(items, W, total_w, total_v):
    """items: usable items as (weight, value) with weight <= W, value > 0."""
    n = len(items)
    if n == 0:
        return 0
    if total_w <= W:
        return total_v
    cap_cost = n * (W + 1) if W <= MAX_ARRAY else INF
    val_cost = n * (total_v + 1) if total_v <= MAX_ARRAY else INF
    mitm_cost = (1 << (n // 2)) * 30 if n <= 34 else INF
    if cap_cost <= val_cost and cap_cost <= mitm_cost:
        return dp_capacity(items, W)
    if val_cost <= mitm_cost:
        return dp_value(items, W, total_v)
    if mitm_cost < INF:
        return meet_in_the_middle(items, W)
    return frontier(items, W)


def dp_capacity(items, W):
    # Within one weight group only the top W // w values can ever be
    # taken (at most that many fit), so lower-valued items of the same
    # weight are dropped before the DP runs.
    groups = {}
    for w, v in items:
        g = groups.get(w)
        if g is None:
            groups[w] = [v]
        else:
            g.append(v)
    kept = []
    append = kept.append
    for w, vals in groups.items():
        j = W // w
        if j >= len(vals):
            for v in vals:
                append((w, v))
        else:
            vals.sort(reverse=True)
            for v in vals[:j]:
                append((w, v))
    dp = [0] * (W + 1)
    for w, v in kept:
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def dp_value(items, W, total_v):
    # Within one value group an optimal solution takes a prefix of the
    # lightest items (same value, so swap a heavier taken item for a
    # lighter untaken one); keep only the prefix whose weight fits in W.
    groups = {}
    for w, v in items:
        g = groups.get(v)
        if g is None:
            groups[v] = [w]
        else:
            g.append(w)
    kept = []
    append = kept.append
    for v, ws in groups.items():
        ws.sort()
        s = 0
        for w in ws:
            s += w
            if s > W:
                break
            append((w, v))
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    vsf = 0
    for w, v in kept:
        # Values above the running total of values seen so far are
        # unreachable, so the inner loop only runs up to that total.
        vsf += v
        for c in range(vsf, v - 1, -1):
            nw = dp[c - v] + w
            if nw < dp[c]:
                dp[c] = nw
    for c in range(total_v, -1, -1):
        if dp[c] <= W:
            return c
    return 0


def _subsets(half, W):
    subs = [(0, 0)]
    for w, v in half:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    return subs


def meet_in_the_middle(items, W):
    n = len(items)
    half = n // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort()
    rw = [0]
    rv = [0]
    best = 0
    for w, v in right:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        tot = v + rv[i]
        if tot > ans:
            ans = tot
    return ans


def frontier(items, W):
    pairs = [(0, 0)]
    for w, v in items:
        new = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        merged = pairs + new
        merged.sort()
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                pruned.append((pw, pv))
                best = pv
        pairs = pruned
    return pairs[-1][1] if pairs else 0


def main():
    # The harness passes the mounts as env vars (MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR); in the server sandbox they hold /input and
    # /output, on the grade-local process driver they hold host dirs.
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = os.listdir(input_dir)
    name = None
    for cand in names:
        if cand.endswith(".in"):
            name = cand
            break
    if name is None:
        name = names[0]
    with open(os.path.join(input_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    out = []
    if nums:
        t = nums[0]
        i = 1
        for _ in range(t):
            n_in = nums[i]
            W = nums[i + 1]
            i += 2
            items = []
            append = items.append
            total_w = 0
            total_v = 0
            for _ in range(n_in):
                w = nums[i]
                v = nums[i + 1]
                i += 2
                if w <= W and v > 0:
                    append((w, v))
                    total_w += w
                    total_v += v
            out.append(str(solve_case(items, W, total_w, total_v)))
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, stem + ".out"), "wb") as f:
        f.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
