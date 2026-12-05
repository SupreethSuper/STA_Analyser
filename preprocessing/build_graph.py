#!/usr/bin/env python3
"""Build TimingPredict-style timing graphs from the raw sky130 / OpenLane dataset.

Phase 1: structure only (stdlib, no torch/dgl).  Nodes are pins; edges are net
arcs (driver pin -> sink pin) and cell arcs (cell input pin -> cell output pin).

Usage:  python -I preprocessing/build_graph.py <dataset_root> <design> [<design> ...]
        python -I preprocessing/build_graph.py <dataset_root> --all
        python -I preprocessing/build_graph.py --dir <hardened_design_dir> [--lef <path>]

(The LEF defaults to paths.LEF_FILE; the full dataset build is preprocessing/make_dataset.py.)

The --dir form ingests any freshly hardened design -- the files are located by
extension rather than by the dataset's own naming, so an OpenLane run of, say,
a GPU drops straight in.

The LEF and netlist parsers follow GPU_DATASET_SKILL/scripts/analyze_dataset.py.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

PHYS_RE = re.compile(r'__(fill|decap|tap|tapvpwrvgnd)')  # diode has a real signal pin
SEQ_RE = re.compile(r'sky130_fd_sc_hd__(df|edf|sdf|sdl|dl)[a-z]*_\d')
KEYWORDS = {'module', 'input', 'output', 'inout', 'wire', 'reg', 'assign', 'tri',
            'supply0', 'supply1'}
OUT_FALLBACK = {'X', 'Y', 'Q', 'Q_N', 'SUM', 'COUT', 'HI', 'LO', 'Z'}
POWER_PINS = {'VGND', 'VPWR', 'VNB', 'VPB'}
CLOCK_PINS = {'CLK', 'CLK_N', 'GATE', 'GCLK'}

INST_RE = re.compile(r'^\s*(\w+)\s+(\\?\S+)\s*\(', re.M)
PIN_RE = re.compile(r'\.(\w+)\s*\(\s*([^()]*?)\s*\)')
DECL_RE = re.compile(r'^\s*(input|output|inout|wire)\s+(\[(\d+):(\d+)\]\s*)?([^;]+);', re.M)
ASSIGN_RE = re.compile(r'^\s*assign\s+(.+?)\s*=\s*(.+?)\s*;', re.M)

# (IOPATH A Y (r_min::r_max) (f_min::f_max))  -- either triple may be empty: ()
IOPATH_RE = re.compile(r'^\s*\(IOPATH\s+(\S+)\s+(\S+)\s+(.*)\)\s*$')
INTERCONNECT_RE = re.compile(r'^\s*\(INTERCONNECT\s+(\S+)\s+(\S+)\s+(.*)\)\s*$')
TRIPLE_RE = re.compile(r'\(([^()]*)\)')
INSTANCE_RE = re.compile(r'^\s*\(INSTANCE\s*(\S*)\s*\)')


def norm(name):
    """Normalise a verilog identifier: drop the escape backslash and trailing space."""
    name = name.strip()
    if name.startswith('\\'):
        name = name[1:].strip()
    return name


def parse_lef(path):
    """Macro sizes (um) and pin directions from the merged LEF."""
    size, pindir = {}, {}
    macro = pin = None
    for line in path.read_text(errors='replace').splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == 'MACRO':
            macro, pin = p[1], None
            pindir[macro] = {}
        elif macro is None:
            continue
        elif p[0] == 'SIZE':
            size[macro] = (float(p[1]), float(p[3]))
        elif p[0] == 'PIN':
            pin = p[1]
        elif p[0] == 'DIRECTION' and pin:
            pindir[macro][pin] = p[1].rstrip(';')
        elif p[0] == 'END' and len(p) > 1:
            if p[1] == pin:
                pin = None
            elif p[1] == macro:
                macro = None
    return size, pindir


def parse_netlist(path):
    """Return (instances, port_bits).

    instances: list of (master, instance, [(pin, net), ...]) for *logic* cells only.
    port_bits: {net_name: 'input'|'output'} for signal ports, one entry per bit.
    """
    text = path.read_text(errors='replace')

    port_bits = {}
    for kind, _, hi, lo, names in DECL_RE.findall(text):
        if kind not in ('input', 'output'):
            continue
        for nm in (x.strip() for x in names.split(',')):
            if not nm:
                continue
            nm = norm(nm)
            if nm in POWER_PINS:
                continue
            if hi:
                a, b = int(hi), int(lo)
                for i in range(min(a, b), max(a, b) + 1):
                    port_bits['{}[{}]'.format(nm, i)] = kind
            else:
                port_bits[nm] = kind

    alias = {}
    for lhs, rhs in ASSIGN_RE.findall(text):
        alias[norm(lhs)] = norm(rhs)

    def resolve(n):
        for _ in range(100):
            if n not in alias:
                break
            n = alias[n]
        return n

    instances = []
    for m in INST_RE.finditer(text):
        master = m.group(1)
        if master in KEYWORDS:
            continue
        if PHYS_RE.search(master):
            continue          # decap / fill / tap / diode carry no signal pins
        inst = norm(m.group(2))
        end = text.find(');', m.end())
        body = text[m.end():end]
        pins = [(p, resolve(norm(n))) for p, n in PIN_RE.findall(body)
                if n and p not in POWER_PINS]
        instances.append((master, inst, pins))
    return instances, port_bits


def _quad(tail):
    """'(a::b) (c::d)' -> [a, b, c, d]; an empty '()' triple yields None, None."""
    out = []
    for body in TRIPLE_RE.findall(tail)[:2]:
        body = body.strip()
        if not body:
            out += [None, None]
            continue
        try:
            vals = [float(x) for x in body.split('::')]
        except ValueError:
            out += [None, None]
            continue
        out += [vals[0], vals[-1]]
    while len(out) < 4:
        out += [None, None]
    return out[:4]


def _merge_worst(a, b):
    """Worst-case envelope of two delay quadruples: min of mins, max of maxes."""
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x is None or y is None:
            out.append(x if y is None else y)
        else:
            out.append(min(x, y) if i % 2 == 0 else max(x, y))
    return out


def parse_sdf_pair(min_path, max_path):
    """Combine two single-corner SDFs into dataset-shaped quadruples.

    The dataset's SDF was written by an OpenSTA run holding both liberty
    corners at once, so every triple is a genuine `ff::ss` pair.  A modern
    LibreLane run instead writes one SDF per corner, in which min == max.
    Take the rise/fall minima from the fast corner and the maxima from the
    slow one, which reconstructs the same quadruple.
    """
    def fuse(lo, hi):
        # quads are [rise_min, rise_max, fall_min, fall_max]
        if lo is None:
            return hi
        return [lo[0], hi[1], lo[2], hi[3]]

    lo_cell, lo_net = parse_sdf(min_path)
    hi_cell, hi_net = parse_sdf(max_path)

    # write_sdf emits every arc in netlist order regardless of corner, so the
    # two files normally line up one-to-one.  Pair positionally when they do --
    # it survives the repeated (instance, from, to) keys that conditioned
    # IOPATH records produce -- and fall back to a keyed join when they differ.
    if len(lo_cell) == len(hi_cell):
        cell_arcs = [(h[0], h[1], h[2], fuse(l[3], h[3]))
                     for l, h in zip(lo_cell, hi_cell)]
    else:
        keyed = {(c[0], c[1], c[2]): c[3] for c in lo_cell}
        cell_arcs = [(h[0], h[1], h[2], fuse(keyed.get((h[0], h[1], h[2])), h[3]))
                     for h in hi_cell]
    if len(lo_net) == len(hi_net):
        net_arcs = [(h[0], h[1], fuse(l[2], h[2]))
                    for l, h in zip(lo_net, hi_net)]
    else:
        keyed = {(a[0], a[1]): a[2] for a in lo_net}
        net_arcs = [(h[0], h[1], fuse(keyed.get((h[0], h[1])), h[2]))
                    for h in hi_net]
    return cell_arcs, net_arcs


def parse_sdf(path):
    """Cell arcs and net arcs with their EL/RF delay quadruples.

    cell_arcs: (instance, from_pin, to_pin, [rise_min, rise_max, fall_min, fall_max])
    net_arcs:  (src_pin_path, dst_pin_path, [same 4])
    """
    cell_arcs, net_arcs = [], []
    inst = ''
    with path.open('r', errors='replace') as f:
        for line in f:
            s = line.lstrip()
            if not s.startswith('('):
                continue
            if s.startswith('(INSTANCE'):
                m = INSTANCE_RE.match(line)
                if m:
                    inst = norm(m.group(1))
            elif s.startswith('(IOPATH'):
                m = IOPATH_RE.match(line)
                if m:
                    cell_arcs.append((inst, m.group(1), m.group(2), _quad(m.group(3))))
            elif s.startswith('(INTERCONNECT'):
                m = INTERCONNECT_RE.match(line)
                if m:
                    net_arcs.append((m.group(1), m.group(2), _quad(m.group(3))))
    return cell_arcs, net_arcs


class Graph:
    def __init__(self, name):
        self.name = name
        self.pins = []
        self.pid = {}
        self.is_primary = []
        self.is_driver = []
        self.pin_cell = []      # library master, or None for a primary I/O
        self.pin_name = []      # library pin name, or the port name
        self.pin_inst = []      # instance name, or None for a primary I/O
        self.cell_arc_key = []  # (master, from_pin, to_pin) per cell edge
        self.net_edges = []     # (driver_pid, sink_pid, quad)
        self.cell_edges = []    # (in_pid, out_pid, quad)
        self.endpoints = []
        self.missing = {}

    def add_pin(self, name, primary, driver, cell=None, pin=None, inst=None):
        if name in self.pid:
            return self.pid[name]
        i = len(self.pins)
        self.pid[name] = i
        self.pins.append(name)
        self.is_primary.append(1 if primary else 0)
        self.is_driver.append(1 if driver else 0)
        self.pin_cell.append(cell)
        self.pin_name.append(pin if pin is not None else name)
        self.pin_inst.append(inst)
        return i


# The 21 dataset designs carry OpenLane's intermediate file names
# (`<d>.synthesis_preroute.v`, `20-<d>.def`, `<d>.cts_1.sdc`).  A fresh OpenLane
# run names its outputs after its own stages instead, so nothing may be
# hardcoded if a newly hardened design -- a GPU, say -- is to be ingested.  Pick
# each file by extension, most specific pattern first, and prefer the largest
# match within a pattern (the routed DEF is bigger than the floorplan one, the
# powered netlist bigger than the bare one).
FILE_PATTERNS = {
    'netlist': ('*.synthesis_preroute.v', '*.pnl.v', '*.nl.v', '*.v'),
    'sdf': ('*.at.sdf', '*.sdf'),
    # LibreLane's STAPostPNR writes one SDF per corner, each with min == max,
    # instead of the dataset's single file carrying true ff::ss triples
    'sdf_min': ('*ff_n40C_1v95*.sdf',),
    'sdf_max': ('*ss_100C_1v60*.sdf',),
    'def': ('20-*.def', '*.def'),
    'sdc': ('*.cts_1.sdc', '*.sdc'),
    'spef': ('20-*.spef', '*.spef'),
}


def find_files(dd, design=None):
    """Locate a design's netlist / SDF / DEF / SDC / SPEF in one directory."""
    dd = Path(dd)
    found = {}
    for kind, patterns in FILE_PATTERNS.items():
        for pat in patterns:
            hits = [h for h in sorted(dd.glob(pat)) if h.is_file()]
            if design is not None:
                named = [h for h in hits if h.name.startswith(design)]
                hits = named or hits
            if hits:
                found[kind] = max(hits, key=lambda h: h.stat().st_size)
                break
    return found


def build(root, design, pindir=None, files=None, lef=None):
    if files is None:
        files = find_files(Path(root) / design, design)
    paired = 'sdf_min' in files and 'sdf_max' in files
    absent = [k for k in ('netlist', 'sdf') if k not in files and not paired]
    if absent:
        raise SystemExit('{}: no {} found'.format(design, ' or '.join(absent)))
    if pindir is None:
        _, pindir = parse_lef(Path(lef) if lef else
                              Path(root) / 'techlib' / 'merged_unpadded.lef')
    instances, port_bits = parse_netlist(files['netlist'])
    if paired:
        cell_arcs, net_arcs = parse_sdf_pair(files['sdf_min'], files['sdf_max'])
    else:
        cell_arcs, net_arcs = parse_sdf(files['sdf'])

    g = Graph(design)

    # --- nodes: primary I/O port bits, then every signal pin of every logic cell ---
    for net, kind in sorted(port_bits.items()):
        # an input port drives the design; an output port is driven by it
        g.add_pin(net, primary=True, driver=(kind == 'input'), pin=net)

    seq_inputs = []     # sequential data/control inputs -> timing endpoints
    for master, inst, pins in instances:
        d = pindir.get(master)
        is_seq = bool(SEQ_RE.match(master))
        for pin, _net in pins:
            direction = (('OUTPUT' if pin in OUT_FALLBACK else 'INPUT')
                         if d is None else d.get(pin, 'INPUT'))
            name = '{}/{}'.format(inst, pin)
            g.add_pin(name, primary=False, driver=(direction == 'OUTPUT'),
                      cell=master, pin=pin, inst=inst)
            if is_seq and direction == 'INPUT' and pin not in CLOCK_PINS:
                seq_inputs.append(name)

    # --- edges ---
    missing = defaultdict(int)
    for src, dst, quad in net_arcs:
        si = g.pid.get(norm(src))
        ti = g.pid.get(norm(dst))
        if si is None or ti is None:
            missing['net'] += 1
            continue
        g.net_edges.append((si, ti, quad))

    # one graph edge per (instance, from_pin, to_pin): a cell with conditioned
    # arcs emits several IOPATH records for the same pin pair, which collapse
    # into a single arc carrying the worst-case envelope.
    arcs = {}
    for inst, fp, tp, quad in cell_arcs:
        if not inst:
            missing['cell_toplevel'] += 1
            continue
        si = g.pid.get('{}/{}'.format(inst, fp))
        ti = g.pid.get('{}/{}'.format(inst, tp))
        if si is None or ti is None:
            missing['cell'] += 1
            continue
        prev = arcs.get((si, ti))
        key = (g.pin_cell[si], fp, tp)
        arcs[(si, ti)] = (quad if prev is None else _merge_worst(prev[0], quad),
                          key)
    g.cell_edges = [(s, t, q) for (s, t), (q, _k) in arcs.items()]
    g.cell_arc_key = [k for (_q, k) in arcs.values()]

    # --- timing endpoints: constrained sequential inputs + primary outputs ---
    g.endpoints = [g.pid[p] for p in seq_inputs]
    g.endpoints += [g.pid[n] for n, k in port_bits.items() if k == 'output']

    g.missing = dict(missing)
    g.raw_iopath = len(cell_arcs)
    g.raw_interconnect = len(net_arcs)
    return g


PERIOD_RE = re.compile(r'create_clock.*?-period\s+([\d.]+)')
CLKPORT_RE = re.compile(r'create_clock.*?-name\s+(\S+)')


def parse_sdc(path):
    """Clock period (ns) and clock name from the CTS constraints."""
    text = path.read_text(errors='replace')
    m = PERIOD_RE.search(text)
    c = CLKPORT_RE.search(text)
    return {'clock_period_ns': float(m.group(1)) if m else None,
            'clock_name': c.group(1) if c else None}


DIEAREA_RE = re.compile(r'DIEAREA\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)')
UNITS_RE = re.compile(r'UNITS DISTANCE MICRONS (\d+)')
COMP_RE = re.compile(r'^\s*-\s+(\S+)\s+(\S+)\s.*?\(\s*(-?\d+)\s+(-?\d+)\s*\)')
PLACE_RE = re.compile(r'\+\s*(?:PLACED|FIXED|COVER)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)')


def parse_def_placement(path):
    """Return (die, inst_xy, port_xy) with every coordinate in microns.

    die is (x0, y0, x1, y1); inst_xy maps instance -> (x, y) cell origin;
    port_xy maps a primary I/O port name -> (x, y).
    """
    units, die = 1000.0, (0.0, 0.0, 0.0, 0.0)
    inst_xy, port_xy = {}, {}
    section = None
    pin_name, pin_xy = None, None
    with path.open('r', errors='replace') as f:
        for raw in f:
            s = raw.strip()
            if section is None:
                m = UNITS_RE.search(s)
                if m:
                    units = float(m.group(1))
                    continue
                m = DIEAREA_RE.search(s)
                if m:
                    v = [int(x) / units for x in m.groups()]
                    die = (min(v[0], v[2]), min(v[1], v[3]),
                           max(v[0], v[2]), max(v[1], v[3]))
                    continue
            if s.startswith('COMPONENTS '):
                section = 'comp'
            elif s.startswith('END COMPONENTS'):
                section = None
            elif s.startswith('PINS '):
                section = 'pins'
            elif s.startswith('END PINS'):
                section = None
            elif section == 'comp':
                m = COMP_RE.match(raw)
                if m:
                    inst_xy[norm(m.group(1))] = (int(m.group(3)) / units,
                                                 int(m.group(4)) / units)
            elif section == 'pins':
                # a PINS entry spans several lines and ends with ';'
                if s.startswith('-'):
                    p = s.split()
                    pin_name, pin_xy = norm(p[1]), None
                m = PLACE_RE.search(s)
                if m:
                    pin_xy = (int(m.group(1)) / units, int(m.group(2)) / units)
                if s.endswith(';') and pin_name:
                    if pin_xy:
                        port_xy[pin_name] = pin_xy
                    pin_name, pin_xy = None, None
    return die, inst_xy, port_xy


# published counts from the TimingPredict Dataset README
REF = {
    'blabla': (55568, 39853, 35689, 1614), 'usb_cdc_core': (7406, 5200, 4869, 630),
    'BM64': (38458, 27843, 25334, 1800), 'salsa20': (78486, 57737, 52895, 3710),
    'aes128': (211045, 148997, 138457, 5696), 'wbqspiflash': (9672, 6798, 6454, 323),
    'cic_decimator': (3131, 2232, 2102, 130), 'aes256': (290955, 207414, 189262, 11200),
    'des': (60541, 44478, 41845, 2048), 'aes_cipher': (59777, 42671, 41411, 660),
    'picorv32a': (58676, 43047, 40208, 1920), 'zipdiv': (4398, 3102, 2913, 181),
    'genericfir': (38827, 28845, 25013, 3811), 'usb': (3361, 2406, 2189, 344),
    'jpeg_encoder': (238216, 176737, 167960, 4422), 'usbf_device': (66345, 46241, 42226, 4404),
    'aes192': (234211, 165350, 152910, 8096), 'xtea': (10213, 7151, 6882, 423),
    'spm': (1121, 765, 700, 129), 'y_huff': (48216, 33689, 30612, 2391),
    'synth_ram': (25910, 19024, 16782, 2112),
}


def default_lef(near):
    """Find the sky130 LEF: the dataset ships it, a fresh OpenLane run does not.
    The location comes from paths.py (netlists/techlib); same PDK for every design."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # works under python -I too
    import paths
    near = Path(near)
    for f in (paths.LEF_FILE, near / 'techlib' / 'merged_unpadded.lef',
              near.parent / 'techlib' / 'merged_unpadded.lef'):
        if f.is_file():
            return f
    raise SystemExit('no merged_unpadded.lef found ({} or near {}); pass --lef'.format(paths.LEF_FILE, near))


def main():
    args = sys.argv[1:]
    lef = None
    if '--lef' in args:
        i = args.index('--lef')
        lef, args = args[i + 1], args[:i] + args[i + 2:]

    # --dir mode: each argument is one directory holding one hardened design's
    # files, under whatever names its flow produced.  Otherwise the first
    # argument is the dataset root and the rest are design names under it.
    if args and args[0] == '--dir':
        jobs = [(Path(d).resolve(), Path(d).resolve().name) for d in args[1:]]
    else:
        root = Path(args[0])
        designs = sorted(REF) if args[1:] == ['--all'] else args[1:]
        jobs = [(root / d, d) for d in designs]
    if not jobs:
        raise SystemExit(__doc__)

    _, pindir = parse_lef(Path(lef) if lef else default_lef(jobs[0][0]))
    print('{:15} {:>8} {:>8} {:>8} {:>8}   {}'.format(
        'design', 'nodes', 'net_e', 'cell_e', 'endpts', 'vs reference'))
    for dd, d in jobs:
        files = find_files(dd, d)
        g = build(dd.parent, d, pindir, files=files)
        got = (len(g.pins), len(g.net_edges), len(g.cell_edges), len(g.endpoints))
        ref = REF.get(d)
        if ref:
            diff = ['ok' if a == b else '{:+d}'.format(a - b) for a, b in zip(got, ref)]
            tag = 'EXACT' if all(x == 'ok' for x in diff) else ' '.join(diff)
        else:
            tag = '(no reference)'
        print('{:15} {:>8} {:>8} {:>8} {:>8}   {}'.format(d, *got, tag))
        if g.missing:
            print('{:15} unmapped {}  raw iopath {} interconnect {}'.format(
                '', g.missing, g.raw_iopath, g.raw_interconnect))


if __name__ == '__main__':
    main()
