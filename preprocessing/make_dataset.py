#!/usr/bin/env python3
"""Assemble TimingPredict-compatible DGL graphs from raw sky130 designs.

Every location comes from paths.py: the 21 benchmarks are read from
paths.NETLISTS_DIR/<design>/, the hardened GPU blocks from
paths.HARDENED_DIR/<design>/ (written by harden_all.sh on Linux), the LEF and
both Liberty corners from paths.TECHLIB_DIR (same PDK for all), and the graphs
are written to paths.GRAPH_DIR/<design>.graph.bin.

Run with the project venv (DGL needs python <= 3.12):

    ../.venv312/Scripts/python.exe -m preprocessing.make_dataset --all
    ../.venv312/Scripts/python.exe -m preprocessing.make_dataset --benchmarks
    ../.venv312/Scripts/python.exe -m preprocessing.make_dataset --gpus
    ../.venv312/Scripts/python.exe -m preprocessing.make_dataset spm tinygpu_top
    ../.venv312/Scripts/python.exe -m preprocessing.make_dataset --dir some/other/hardened_dir

A graph newer than all of its design's source files is skipped unless --force.

Feature layout (see the Dataset repo's `8_rat` docs and `models/timing_gcn.py`):

  ndata
    nf                 10  [is_primary_IO, is_fanout,
                            dist to die top/left/right/bottom,
                            pin capacitance E_rise E_fall L_rise L_fall]
    n_net_delays        4   net arc delay, on the fanin (sink) pin
    n_ats               4   arrival time          (sta_ref)
    n_slews             4   slew                  (sta_ref; zeros, see its docstring)
    n_is_timing_endpt   1
  edata
    net_out / net_in   ef    2    (dx, dy) driver -> sink, microns (negated on net_in)
    cell_out           ef  512    120 axes + 392 table values
    cell_out  e_cell_delays  4    cell arc delay

Every 4-vector is ordered [E_rise, E_fall, L_rise, L_fall]; E is the ff/-min
corner, L the ss/-max corner.  The SDF triple order is (rise min::max)
(fall min::max), so it is permuted on the way in -- see `canon`.

The 512-wide cell feature nests as
    for corner in (E, L): for kind in (cell_rise, cell_fall,
                                       rise_transition, fall_transition)
which is what `models/timing_gcn.py` reshapes to (n_edges, 2*4, 49).
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import dgl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths
from preprocessing import build_graph as bg
from preprocessing import sta_ref
from preprocessing.liberty_lut import build_cache, LUT_SZ

CORNERS = ('E', 'L')
KINDS = ('cell_rise', 'cell_fall', 'rise_transition', 'fall_transition')
N_LUT = len(CORNERS) * len(KINDS)                 # 8
AXES_LEN = N_LUT * (1 + 2 * LUT_SZ)               # 120
VALS_LEN = N_LUT * LUT_SZ * LUT_SZ                # 392
CELL_EF = AXES_LEN + VALS_LEN                     # 512


def canon(q):
    """SDF [r_min, r_max, f_min, f_max] -> [E_rise, E_fall, L_rise, L_fall]."""
    return (q[0] or 0.0, q[2] or 0.0, q[1] or 0.0, q[3] or 0.0)


def arc_feature_table(keys, lib):
    """One 512-wide row per distinct (master, from_pin, to_pin) arc."""
    tab = np.zeros((len(keys), CELL_EF), dtype=np.float32)
    for r, key in enumerate(keys):
        for c, corner in enumerate(CORNERS):
            arc = lib[corner]['arcs'].get(key) or {}
            for k, kind in enumerate(KINDS):
                slot = c * len(KINDS) + k
                t = arc.get(kind)
                a = slot * (1 + 2 * LUT_SZ)
                v = AXES_LEN + slot * LUT_SZ * LUT_SZ
                if t is None:
                    continue                       # is_valid stays 0
                tab[r, a] = 1.0
                tab[r, a + 1:a + 1 + LUT_SZ] = t[0]
                tab[r, a + 1 + LUT_SZ:a + 1 + 2 * LUT_SZ] = t[1]
                tab[r, v:v + LUT_SZ * LUT_SZ] = t[2]
    return tab


def build_one(root, design, lib, pindir, out_dir, verbose=True, design_dir=None):
    t0 = time.time()
    dd = Path(design_dir) if design_dir else Path(root) / design
    files = bg.find_files(dd, design)
    if 'def' not in files:
        raise SystemExit('{}: no DEF in {} (pin coordinates come from it)'
                         .format(design, dd))
    g = bg.build(dd.parent, design, pindir, files=files)
    n = len(g.pins)
    die, inst_xy, port_xy = bg.parse_def_placement(files['def'])
    x0, y0, x1, y1 = die

    # ---------- pin coordinates ----------
    xy = np.zeros((n, 2), dtype=np.float32)
    no_pos = 0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i in range(n):
        inst = g.pin_inst[i]
        p = inst_xy.get(inst) if inst is not None else port_xy.get(g.pins[i])
        if p is None:
            p = (cx, cy)
            no_pos += 1
        xy[i] = p

    # ---------- nf ----------
    nf = np.zeros((n, 10), dtype=np.float32)
    nf[:, 0] = g.is_primary
    nf[:, 1] = g.is_driver
    nf[:, 2] = y1 - xy[:, 1]        # to die top
    nf[:, 3] = xy[:, 0] - x0        # to die left
    nf[:, 4] = x1 - xy[:, 0]        # to die right
    nf[:, 5] = xy[:, 1] - y0        # to die bottom
    no_cap = 0
    for i in range(n):
        if g.is_driver[i]:
            continue                 # only fanin pins carry a load capacitance
        cell, pin = g.pin_cell[i], g.pin_name[i]
        if cell is None:
            continue                 # primary output: load is off-chip
        ce = lib['E']['caps'].get((cell, pin))
        cl = lib['L']['caps'].get((cell, pin))
        if ce is None or cl is None:
            no_cap += 1
            continue
        nf[i, 6], nf[i, 7] = ce
        nf[i, 8], nf[i, 9] = cl

    # ---------- edges ----------
    nsrc = np.fromiter((e[0] for e in g.net_edges), dtype=np.int64,
                       count=len(g.net_edges))
    ndst = np.fromiter((e[1] for e in g.net_edges), dtype=np.int64,
                       count=len(g.net_edges))
    csrc = np.fromiter((e[0] for e in g.cell_edges), dtype=np.int64,
                       count=len(g.cell_edges))
    cdst = np.fromiter((e[1] for e in g.cell_edges), dtype=np.int64,
                       count=len(g.cell_edges))

    net_ef = (xy[ndst] - xy[nsrc]).astype(np.float32)

    # net delay belongs to the fanin pin the arc lands on
    n_net_delays = np.zeros((n, 4), dtype=np.float32)
    nd = np.array([canon(e[2]) for e in g.net_edges], dtype=np.float32)
    n_net_delays[ndst] = nd

    e_cell_delays = np.array([canon(e[2]) for e in g.cell_edges],
                             dtype=np.float32).reshape(-1, 4)

    # the 512-wide feature depends only on the arc type, so build one row per
    # distinct arc and index it out -- a per-edge python loop would be 100x the work
    uniq = {}
    type_id = np.empty(len(g.cell_edges), dtype=np.int64)
    for i, key in enumerate(g.cell_arc_key):
        j = uniq.get(key)
        if j is None:
            j = uniq[key] = len(uniq)
        type_id[i] = j
    keys = list(uniq)
    cell_ef = arc_feature_table(keys, lib)[type_id]
    n_arc_types = len(keys)
    missing_arc = sum(1 for k in keys if k not in lib['L']['arcs'])

    # ---------- labels ----------
    senses = [lib['L']['senses'].get(k, 'non_unate') for k in g.cell_arc_key]
    ats, slews, stats = sta_ref.propagate(
        n, [(e[0], e[1], canon(e[2])) for e in g.net_edges],
        [(e[0], e[1], canon(e[2])) for e in g.cell_edges], senses)
    n_ats = np.array(ats, dtype=np.float32)
    n_slews = np.array(slews, dtype=np.float32)

    endpt = np.zeros((n, 1), dtype=np.float32)
    endpt[np.array(g.endpoints, dtype=np.int64)] = 1.0

    # ---------- emit ----------
    graph = dgl.heterograph({
        ('_N', 'net_out', '_N'): (nsrc, ndst),
        ('_N', 'net_in', '_N'): (ndst, nsrc),
        ('_N', 'cell_out', '_N'): (csrc, cdst),
    }, num_nodes_dict={'_N': n})
    graph.ndata['nf'] = torch.from_numpy(nf)
    graph.ndata['n_net_delays'] = torch.from_numpy(n_net_delays)
    graph.ndata['n_ats'] = torch.from_numpy(n_ats)
    graph.ndata['n_slews'] = torch.from_numpy(n_slews)
    graph.ndata['n_is_timing_endpt'] = torch.from_numpy(endpt)
    graph.edges['net_out'].data['ef'] = torch.from_numpy(net_ef)
    graph.edges['net_in'].data['ef'] = torch.from_numpy(-net_ef)
    graph.edges['cell_out'].data['ef'] = torch.from_numpy(cell_ef)
    graph.edges['cell_out'].data['e_cell_delays'] = torch.from_numpy(e_cell_delays)

    out_dir.mkdir(parents=True, exist_ok=True)
    dgl.save_graphs(str(out_dir / '{}.graph.bin'.format(design)), [graph])

    # the model asserts an even number of alternating net/cell levels
    topo = dgl.topological_nodes_generator(dgl.graph(
        (np.concatenate([nsrc, csrc]), np.concatenate([ndst, cdst])),
        num_nodes=n))
    info = {
        'design': design, 'nodes': n, 'net_edges': len(nsrc),
        'cell_edges': len(csrc), 'endpoints': len(g.endpoints),
        'levels': len(topo), 'levels_even': len(topo) % 2 == 0,
        'arc_types': n_arc_types, 'arc_types_missing_lut': missing_arc,
        'pins_without_position': no_pos, 'fanin_pins_without_cap': no_cap,
        'stray_pins': stats['stray_pins'], 'max_late_at_ns': stats['max_at'],
        'seconds': time.time() - t0,
    }
    if verbose:
        print('{:15} n {:>7} net {:>7} cell {:>7} lvl {:>4}{} arcs {:>5} '
              'stray {:>6} maxAT {:>8.3f}ns  {:.1f}s'.format(
                  design, n, len(nsrc), len(csrc), len(topo),
                  ' ' if info['levels_even'] else '!', n_arc_types,
                  stats['stray_pins'], stats['max_at'], info['seconds']))
        if no_pos or no_cap or missing_arc:
            print('{:15} gaps: no_position {} no_cap {} arc_types_missing_lut {}'
                  .format('', no_pos, no_cap, missing_arc))
    return info


def up_to_date(design_dir, graph):
    """The graph exists and is newer than every source file of its design."""
    if not graph.exists():
        return False
    t = graph.stat().st_mtime
    return all(f.stat().st_mtime <= t for f in Path(design_dir).iterdir() if f.is_file())


def main():
    ap = argparse.ArgumentParser(description='build <design>.graph.bin files (paths from paths.py)')
    ap.add_argument('designs', nargs='*', help='design names (benchmarks or GPU blocks)')
    ap.add_argument('--all', action='store_true', help='21 benchmarks + every hardened GPU block')
    ap.add_argument('--benchmarks', action='store_true', help='the 21 benchmarks')
    ap.add_argument('--gpus', action='store_true', help='every GPU block found in paths.HARDENED_DIR')
    ap.add_argument('--dir', action='append', default=[], metavar='DIR',
                    help='a hardened design directory anywhere; the graph is named after it')
    ap.add_argument('--out', default=str(paths.GRAPH_DIR), help='output dir (default paths.GRAPH_DIR)')
    ap.add_argument('--force', action='store_true', help='rebuild even if the graph is up to date')
    args = ap.parse_args()

    out_dir = Path(args.out)
    cache = paths.LIBERTY_CACHE
    if cache.exists():
        lib = pickle.loads(cache.read_bytes())
    else:
        cache.parent.mkdir(parents=True, exist_ok=True)
        lib = build_cache(paths.NETLISTS_DIR, cache)      # reads NETLISTS_DIR/techlib/*.lib

    _, pindir = bg.parse_lef(paths.LEF_FILE)
    jobs = []                                              # (design name, its directory)
    if args.all or args.benchmarks:
        jobs += [(d, paths.NETLISTS_DIR / d) for d in paths.BENCHMARKS]
    if args.all or args.gpus:
        for d in paths.ALL_GPU_DESIGNS:
            dd = paths.HARDENED_DIR / d
            if dd.is_dir() and any(dd.glob('*.def')):
                jobs.append((d, dd))
            else:
                print('{:24} not hardened yet (no {}), skipped'.format(d, dd))
    jobs += [(d, paths.design_source_dir(d)) for d in args.designs]
    jobs += [(Path(d).resolve().name, Path(d).resolve()) for d in args.dir]
    if not jobs:
        ap.error('nothing to build: name designs or pass --all / --benchmarks / --gpus / --dir')

    infos, failed = [], []
    for d, dd in jobs:
        graph = out_dir / '{}.graph.bin'.format(d)
        if not args.force and up_to_date(dd, graph):
            print('{:24} up to date'.format(d))
            continue
        try:
            infos.append(build_one(dd.parent, d, lib, pindir, out_dir, design_dir=dd))
        except (SystemExit, Exception) as e:          # one bad design must not stop the rest
            print('{:24} FAILED: {}'.format(d, e))
            failed.append(d)
    bad = [i['design'] for i in infos if not i['levels_even']]
    print('\n{} graphs written to {}'.format(len(infos), out_dir))
    if infos:
        log = out_dir / 'build_log.jsonl'
        with log.open('a') as f:
            for i in infos:
                f.write(json.dumps(i, default=float) + '\n')
    if bad:
        print('WARNING odd level count (models/timing_gcn.py asserts even):', bad)
    if failed:
        print('FAILED:', failed)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
