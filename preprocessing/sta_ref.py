#!/usr/bin/env python3
"""CPU reference static timing analysis over an SDF-annotated pin graph.

This is the levelized forward propagation that the GPU kernel replaces: one
pass over the pin DAG in topological order, relaxing arrival times along net
arcs and cell arcs.  Because the SDF already holds *final annotated* delays,
propagating them reproduces the arrival times OpenSTA computed, for the
combinational cone between sequential boundaries.

Every 4-vector in this project is ordered

    0: E_rise   1: E_fall   2: L_rise   3: L_fall

where E is the early/fast (ff, -min) corner and L is the late/slow (ss, -max)
corner.  E arrivals combine with min, L arrivals with max.

Known limitations (documented rather than hidden):
  * Arrival times are measured from each cone's start: primary inputs and
    sequential outputs all begin at 0.  Clock-network latency, launch/capture
    edge selection and the SDC input delays are not applied, so these are
    cone-relative arrivals, not slacks.
  * Slews are not recoverable from SDF (it carries no transition times) and
    are returned as zeros.  The Liberty rise/fall_transition tables needed to
    compute them are already in the liberty cache if you want to add it.
"""
E_RISE, E_FALL, L_RISE, L_FALL = 0, 1, 2, 3
NEG_INF = float('-inf')
POS_INF = float('inf')


def levelize(n, edges):
    """Kahn topological order over a list of (u, v, ...) edges."""
    indeg = [0] * n
    head = [-1] * n            # CSR-ish singly linked adjacency, cheap on RAM
    nxt = [-1] * len(edges)
    for i, e in enumerate(edges):
        u, v = e[0], e[1]
        indeg[v] += 1
        nxt[i] = head[u]
        head[u] = i
    order = [i for i in range(n) if indeg[i] == 0]
    out = list(order)
    qi = 0
    while qi < len(out):
        u = out[qi]
        qi += 1
        i = head[u]
        while i != -1:
            v = edges[i][1]
            indeg[v] -= 1
            if indeg[v] == 0:
                out.append(v)
            i = nxt[i]
    return out, head, nxt


def propagate(n, net_edges, cell_edges, cell_senses):
    """Return (ats, slews, stats).

    net_edges  : [(driver_pin, sink_pin, quad)]
    cell_edges : [(in_pin, out_pin, quad)]
    cell_senses: sense string per cell edge, same order as cell_edges
    """
    edges = list(net_edges) + list(cell_edges)
    n_net = len(net_edges)
    order, head, nxt = levelize(n, edges)

    # sources keep 0; everything else starts unreachable
    at = [[POS_INF, POS_INF, NEG_INF, NEG_INF] for _ in range(n)]
    indeg_zero = [True] * n
    for e in edges:
        indeg_zero[e[1]] = False
    for i in range(n):
        if indeg_zero[i]:
            at[i] = [0.0, 0.0, 0.0, 0.0]

    for u in order:
        au = at[u]
        if au[L_RISE] == NEG_INF and au[E_RISE] == POS_INF:
            continue                       # unreachable, nothing to push
        i = head[u]
        while i != -1:
            e = edges[i]
            v, q = e[1], e[2]
            av = at[v]
            d0 = q[0] or 0.0
            d1 = q[1] or 0.0
            d2 = q[2] or 0.0
            d3 = q[3] or 0.0
            if i < n_net:
                sr_e, sf_e, sr_l, sf_l = au[0], au[1], au[2], au[3]
            else:
                sense = cell_senses[i - n_net]
                if sense == 'negative_unate':
                    # a rising output is caused by a falling input
                    sr_e, sf_e, sr_l, sf_l = au[1], au[0], au[3], au[2]
                elif sense == 'positive_unate':
                    sr_e, sf_e, sr_l, sf_l = au[0], au[1], au[2], au[3]
                else:                       # non_unate: either input edge
                    sr_e = sf_e = au[0] if au[0] < au[1] else au[1]
                    sr_l = sf_l = au[2] if au[2] > au[3] else au[3]
            x = sr_e + d0
            if x < av[E_RISE]:
                av[E_RISE] = x
            x = sf_e + d1
            if x < av[E_FALL]:
                av[E_FALL] = x
            x = sr_l + d2
            if x > av[L_RISE]:
                av[L_RISE] = x
            x = sf_l + d3
            if x > av[L_FALL]:
                av[L_FALL] = x
            i = nxt[i]

    # pins no path ever reached: the authors leave such strays at a sentinel
    # that models/data_graph.py masks out via abs(n_ats) > 1e20
    SENTINEL = 1e30
    stray = 0
    for a in at:
        if a[L_RISE] == NEG_INF or a[E_RISE] == POS_INF:
            stray += 1
            for k in range(4):
                a[k] = SENTINEL
    stats = {'levels': 0, 'stray_pins': stray,
             'reached': n - stray,
             'max_at': max((a[L_RISE] for a in at if a[L_RISE] < SENTINEL),
                           default=0.0),
             'max_at_early': max((a[E_RISE] for a in at if a[E_RISE] < SENTINEL),
                                 default=0.0)}
    slews = [[0.0, 0.0, 0.0, 0.0] for _ in range(n)]
    return at, slews, stats
