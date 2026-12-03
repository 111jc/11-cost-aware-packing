"""Deterministic window-local packers. Indices are occurrence IDs within a window."""
import heapq
import math
from collections import Counter

METHODS = ("bucket", "ffd", "nemo", "dynapipe", "odc", "linear", "dual")

def first_fit(order, lengths, cap, best=False):
    bags, used = [], []
    for i in order:
        fits = [j for j, s in enumerate(used) if s + lengths[i] <= cap]
        if fits:
            j = max(fits, key=used.__getitem__) if best else fits[0]
            bags[j].append(i)
            used[j] += lengths[i]
        else:
            bags.append([i])
            used.append(lengths[i])
    return bags

def bucket(order, lengths, cap):
    bags = []
    for i in order:
        if not bags or (len(bags[-1]) + 1) * lengths[bags[-1][0]] > cap:
            bags.append([])
        bags[-1].append(i)
    return bags

def kk(indices, weights, k):
    if k == 1:
        return [list(indices)]
    # Largest differencing: merge the two widest states in opposite load order.
    heap, serial = [], 0
    def push(groups):
        nonlocal serial
        groups.sort(key=lambda x: (x[0], len(x[1]), x[1]), reverse=True)
        heapq.heappush(heap, (groups[-1][0] - groups[0][0], -groups[0][0], serial, groups))
        serial += 1
    for i in sorted(indices, key=lambda i: (weights[i], i)):
        push([(weights[i], [i])] + [(0, []) for _ in range(k-1)])
    if not heap:
        return [[] for _ in range(k)]
    while len(heap) > 1:
        a, b = heapq.heappop(heap)[-1], heapq.heappop(heap)[-1]
        push([(u+v, x+y) for (u, x), (v, y) in zip(a, reversed(b))])
    return [sorted(group) for _, group in heap[0][-1]]

def schedule(method, lengths, cap, ranks, coefficients):
    if cap < 1 or ranks < 1 or any(n < 1 or n > cap for n in lengths):
        raise ValueError("Every indivisible sequence must fit the positive slot budget.")
    ids = list(range(len(lengths)))
    order = sorted(ids, key=lambda i: (-lengths[i], i))
    a, b, g = coefficients
    costs = [a*n + b*n*n + g for n in lengths]
    def size(group):
        return sum(lengths[i] for i in group)
    plans = [[] for _ in range(ranks)]
    if method in ("bucket", "ffd", "nemo", "dynapipe"):
        if method == "bucket":
            bags = bucket(order, lengths, cap)
        elif method == "nemo":
            bags = first_fit(order, lengths, cap, best=True)
        else:
            bags = first_fit(order, lengths, cap)
        if method in ("bucket", "ffd"):
            for j, bag in enumerate(bags):
                plans[j % ranks].append(bag)
        else:
            # Density-based bin balancing versus profiled bin-level critical work.
            weight = size if method == "nemo" else lambda bag: sum(costs[i] for i in bag)
            loads = [0.] * ranks
            for bag in sorted(bags, key=weight, reverse=True):
                j = min(range(ranks), key=loads.__getitem__)
                plans[j].append(bag)
                loads[j] += weight(bag)
    elif method == "odc":
        # LB-Mini scheduling adaptation: use the veRL FLOP proxy and increase
        # local KK bin count until every bin fits the same token-slot cap.
        weights = [24576*n+n*n for n in lengths]
        for j, subset in enumerate(kk(ids, weights, ranks)):
            if not subset:
                continue
            k = max(1, math.ceil(size(subset)/cap))
            while True:
                bags = kk(subset, weights, k)
                if all(size(bag) <= cap for bag in bags):
                    plans[j] = [bag for bag in bags if bag]
                    break
                k += 1
    elif method in ("dual", "linear"):
        cost = costs if method == "dual" else lengths
        groups, loads = [[] for _ in range(ranks)], [0.] * ranks
        for i in sorted(ids, key=lambda i: (-cost[i], -lengths[i], i)):
            j = min(range(ranks), key=loads.__getitem__)
            groups[j].append(i)
            loads[j] += cost[i]
        for j, group in enumerate(groups):
            plans[j] = first_fit(group, lengths, cap)
    else:
        raise ValueError(method)
    flat = [i for rank in plans for bag in rank for i in bag]
    if Counter(flat) != Counter(ids):
        raise AssertionError("Occurrence conservation failed")
    for rank in plans:
        for bag in rank:
            slots = len(bag)*max(lengths[i] for i in bag) if method == "bucket" else size(bag)
            if not bag or slots > cap:
                raise AssertionError("Pack over budget")
    return plans
