#!/usr/bin/env python3
"""Parse the two sky130 Liberty corners into the per-arc LUT cache that the
TimingPredict cell-arc feature needs.

The cell_out edge feature is 512 wide:
    2 x 4 x (1 + 7 + 7) = 120   axes:   [E/L] x {cell_rise, cell_fall,
                                         rise_transition, fall_transition}
                                        x (is_valid, index_1[7], index_2[7])
    2 x 4 x 49          = 392   values: the same 8 tables, flattened 7x7
E = the ff (fast, -min) corner, L = the ss (slow, -max) corner.

sky130's delay tables use the `del_1_7_7` template and are natively 7x7 with
index_1 = input_net_transition and index_2 = total_output_net_capacitance, so
no resampling is required.

Usage:  python -I preprocessing/liberty_lut.py <dataset_root> [<cache.pkl>]
"""
import pickle
import re
from collections import Counter
import sys
import time
from pathlib import Path

LIB_MIN = 'sky130_fd_sc_hd__ff_n40C_1v95.lib'    # fast  -> read_liberty -min (E)
LIB_MAX = 'sky130_fd_sc_hd__ss_100C_1v60.lib'    # slow  -> read_liberty -max (L)

TABLE_KINDS = ('cell_rise', 'cell_fall', 'rise_transition', 'fall_transition')
CHECK_TYPES = ('setup', 'hold', 'recovery', 'removal', 'min_pulse_width',
               'non_seq_setup', 'non_seq_hold')
LUT_SZ = 7

# Any group opener: `name ("arg") {`, `name () {`, `name (arg) {`, `name {`,
# and multi-argument forms such as `ff ("IQ","IQ_N") {` or
# `statetable ("CLK GATE","M0") {`.  Matching these matters even for groups we
# ignore: a missed opener desynchronises the brace depth for the rest of the cell.
OPEN_RE = re.compile(r'^([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?\s*\{\s*$')

# groups whose contents must not be mistaken for the cell's real pins
SKIP_GROUPS = ('test_cell',)
ATTR_RE = re.compile(r'^([A-Za-z_]\w*)\s*:\s*"?([^";]*)"?\s*;\s*$')
NUM_RE = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')


def _nums(text):
    return [float(x) for x in NUM_RE.findall(text)]


def _fit(vals, n):
    """Pad with the last value / truncate so a table axis is exactly n long."""
    if len(vals) == n:
        return vals
    if not vals:
        return [0.0] * n
    if len(vals) > n:
        return vals[:n]
    return vals + [vals[-1]] * (n - len(vals))


def _merge_max(a, b):
    return [x if x >= y else y for x, y in zip(a, b)]


def parse_liberty(path):
    """Return (pin_caps, arcs, checks).

    pin_caps[(cell, pin)] = (rise_cap, fall_cap)
    arcs[(cell, related_pin, out_pin)][kind] = (index_1[7], index_2[7], values[49])
    checks[(cell, pin)]   = set of constraint timing_types seen on that pin
    senses[(cell, related_pin, out_pin)] = positive_unate | negative_unate | non_unate
    """
    pin_caps, arcs, checks, senses = {}, {}, {}, {}
    malformed = Counter()

    depth = 0
    cell = pin = None
    cell_d = pin_d = timing_d = table_d = -1
    timing = None       # {'related':…, 'type':…}
    table = None        # (kind, {'index_1':…, 'index_2':…, 'values':…})
    collecting = None   # attribute name whose parenthesised list spans lines
    buf = []
    skip_d = None       # depth of a test_cell group being ignored

    with path.open('r', errors='replace') as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue

            # ---- continuation of a multi-line index_N(...) / values(...) ----
            # continuation lines end with a backslash; the last one ends with ';'
            if collecting is not None:
                buf.append(s)
                if s.endswith(';'):
                    if table is not None:
                        table[1][collecting] = _nums(' '.join(buf))
                    collecting = None
                    buf = []
                continue

            # ---- scope openers ----
            m = OPEN_RE.match(s)
            if m:
                kind = m.group(1)
                arg = (m.group(2) or '').replace('"', '').split(',')[0].strip()
                depth += 1
                if skip_d is not None:
                    continue
                if kind in SKIP_GROUPS:
                    skip_d = depth
                elif kind == 'cell':
                    cell, cell_d, pin = arg, depth, None
                elif kind == 'pin' and cell is not None:
                    pin, pin_d = arg, depth
                elif kind == 'timing' and cell is not None:
                    timing = {'related': None, 'type': None, 'sense': None,
                              'tables': {}}
                    timing_d = depth
                elif kind in TABLE_KINDS and timing is not None:
                    table, table_d = (kind, {}), depth
                continue

            # ---- scope closers ----
            if s.startswith('}'):
                if skip_d is not None:
                    if depth == skip_d:
                        skip_d = None
                    depth -= 1
                    continue
                if table is not None and depth == table_d:
                    kind, t = table
                    i1, i2 = t.get('index_1', []), t.get('index_2', [])
                    vv = t.get('values', [])
                    if len(i1) != LUT_SZ or len(i2) != LUT_SZ                             or len(vv) != LUT_SZ * LUT_SZ:
                        malformed[(kind, len(i1), len(i2), len(vv))] += 1
                    timing['tables'][kind] = (_fit(i1, LUT_SZ), _fit(i2, LUT_SZ),
                                              _fit(vv, LUT_SZ * LUT_SZ))
                    table = None
                elif timing is not None and depth == timing_d:
                    # store on close: related_pin may appear after the tables
                    tt = timing['type'] or ''
                    rel = timing['related']
                    if pin and any(c in tt for c in CHECK_TYPES):
                        checks.setdefault((cell, pin), set()).add(tt)
                    if rel and pin and timing['tables']:
                        if timing['sense']:
                            senses[(cell, rel, pin)] = timing['sense']
                        slot = arcs.setdefault((cell, rel, pin), {})
                        for kind, tab in timing['tables'].items():
                            if kind in slot:
                                # several `when`-conditioned groups for one
                                # pin pair: keep the worst case
                                o1, o2, ov = slot[kind]
                                slot[kind] = (o1, o2, _merge_max(ov, tab[2]))
                            else:
                                slot[kind] = tab
                    timing = None
                elif pin is not None and depth == pin_d:
                    pin = None
                elif cell is not None and depth == cell_d:
                    cell = None
                depth -= 1
                continue

            # ---- attributes ----
            a = ATTR_RE.match(s)
            if a:
                name, val = a.group(1), a.group(2).strip()
                if timing is not None:
                    if name == 'related_pin':
                        timing['related'] = val
                    elif name == 'timing_type':
                        timing['type'] = val
                    elif name == 'timing_sense':
                        timing['sense'] = val
                elif pin is not None and cell is not None:
                    if name in ('capacitance', 'rise_capacitance', 'fall_capacitance'):
                        try:
                            v = float(val)
                        except ValueError:
                            continue
                        r, fl = pin_caps.get((cell, pin), (None, None))
                        if name == 'rise_capacitance':
                            r = v
                        elif name == 'fall_capacitance':
                            fl = v
                        else:
                            r = v if r is None else r
                            fl = v if fl is None else fl
                        pin_caps[(cell, pin)] = (r, fl)
                continue

            # ---- parenthesised lists, possibly spanning lines ----
            if table is not None:
                for nm in ('index_1', 'index_2', 'values'):
                    if s.startswith(nm + '('):
                        payload = s[len(nm) + 1:]
                        if s.endswith(';'):
                            table[1][nm] = _nums(payload)
                        else:
                            collecting, buf = nm, [payload]
                        break

    if malformed:
        print('  malformed tables (kind, n_idx1, n_idx2, n_values):',
              dict(malformed))
    return pin_caps, arcs, checks, senses


def build_cache(root, out=None):
    root = Path(root)
    cache = {}
    for corner, fn in (('E', LIB_MIN), ('L', LIB_MAX)):
        t = time.time()
        caps, arcs, checks, senses = parse_liberty(root / 'techlib' / fn)
        cache[corner] = {'caps': caps, 'arcs': arcs, 'checks': checks,
                         'senses': senses}
        full = sum(1 for a in arcs.values() if len(a) == 4)
        print('{}  {:38} {:6.1f}s  pins {:5}  arcs {:5} ({} with all 4 tables)  '
              'check pins {}  senses {}'.format(corner, fn, time.time() - t,
                                               len(caps), len(arcs), full,
                                               len(checks), len(senses)))
    if out:
        Path(out).write_bytes(pickle.dumps(cache, protocol=4))
        print('wrote', out)
    return cache


if __name__ == '__main__':
    build_cache(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
