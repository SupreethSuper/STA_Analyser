#!/usr/bin/env python3
"""Prepare one GPU block for LibreLane: copy its RTL, preprocess it, and write
the run config.  Called by harden_all.sh; never modifies the GPU repositories.

    python3 prep_block.py <design> [--period-scale X] [--util-scale X]
    python3 prep_block.py <design> --util-scale 0.6 --prev-run <failed run dir>
    python3 prep_block.py <design> --check-only      # only resolve the RTL files

--prev-run (the retry in harden_all.sh) sizes an absolute die from the failed
run's synthesized netlist: big enough for its cell area at the scaled
utilisation AND for its IO pin count.  Blocks with very wide ports (Nyuzi
16-lane buses, miaow 2048-bit VGPR buses) otherwise fail IO placement on a die
sized from cell area alone.

Output, all under paths.HARDEN_BUILD_DIR/<design>/:
    src/            copies of every RTL file (+ veriperl / fix_sv results)
    gen/<top>.v     sv2v output (Verilog-2005, only the top's hierarchy)
    config.json     the LibreLane config (VERILOG_FILES relative via dir::, so it
                    also works under `librelane --dockerized`)
    prep.json       what was done, read later by collect_block.py
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
import blocks  # noqa: E402
import fix_sv  # noqa: E402


def tool(name, env_var):
    """A tool from $<env_var>, paths.HARDEN_TOOLS_DIR, or PATH."""
    cand = os.environ.get(env_var)
    if cand:
        return cand
    local = paths.HARDEN_TOOLS_DIR / name
    if local.exists():
        return str(local)
    return shutil.which(name)


def run(cmd, cwd=None):
    print('  $ ' + ' '.join(str(c) for c in cmd[:6]) + (' ... ({} args)'.format(len(cmd)) if len(cmd) > 6 else ''),
          flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-4000:] + r.stderr[-4000:])
        raise SystemExit('command failed ({}): {}'.format(r.returncode, cmd[0]))
    return r


PIN_PITCH_UM = 2.0      # IO pin spacing assumed per pin (met2 / met3 tracks, conservatively)
PIN_MARGIN = 1.25
CORE_MARGIN_UM = 20.0
_CELL_RE = re.compile(r'^\s*(sky130_fd_sc_hd__\w+)\s+\S+\s*\(', re.M)
_PORT_RE = re.compile(r'^\s*(input|output|inout)\s+(?:wire\s+|reg\s+)?(?:signed\s+)?(?:\[(\d+):(\d+)\]\s*)?([^;]+);', re.M)


def lib_cell_areas():
    """{cell name: area um^2} from the techlib liberty (any corner; areas are equal)."""
    for lib in sorted(paths.TECHLIB_DIR.glob('sky130_fd_sc_hd__*.lib')):
        areas, cell = {}, None
        with open(lib, errors='replace') as f:
            for line in f:
                m = re.match(r'\s*cell\s*\(\s*"?([\w]+)"?\s*\)', line)
                if m:
                    cell = m.group(1)
                    continue
                m = re.match(r'\s*area\s*:\s*([\d.]+)', line)
                if m and cell and cell not in areas:
                    areas[cell] = float(m.group(1))
        if areas:
            return areas
    return {}


def prev_run_stats(run_dir):
    """(cell area um^2, IO pin bits) from the synthesis netlist of an earlier run, or None."""
    from collect_block import step_no
    run_dir = Path(run_dir)
    nls = [n for n in run_dir.rglob('*.nl.v') if n.is_file()]
    if not nls:
        return None
    nl = min(nls, key=lambda n: step_no(n, run_dir))       # earliest = synthesis output
    text = nl.read_text(errors='replace')
    areas = lib_cell_areas()
    cells = _CELL_RE.findall(text)
    area = sum(areas.get(c, 0.0) for c in cells)
    head = text[:text.find(');') + 2] if ');' in text else ''
    body = text[len(head):]
    bits = 0
    for m in _PORT_RE.finditer(body):
        if m.group(2) is not None:
            w = abs(int(m.group(2)) - int(m.group(3))) + 1
        else:
            w = 1
        bits += w * len([x for x in m.group(4).split(',') if x.strip()])
    return dict(netlist=str(nl), cells=len(cells), cell_area_um2=round(area, 1), io_bits=bits)


def absolute_die(stats, util_pct):
    """Square die side (um) that fits the cells at util_pct and the IO pins on its perimeter."""
    side_area = math.sqrt(stats['cell_area_um2'] / (util_pct / 100.0)) + 2 * CORE_MARGIN_UM
    side_pins = stats['io_bits'] * PIN_PITCH_UM * PIN_MARGIN / 4.0 + 2 * CORE_MARGIN_UM
    return int(math.ceil(max(side_area, side_pins, 100.0))), round(side_area), round(side_pins)


def prepare(design, period_scale=1.0, util_scale=1.0, prev_run=None):
    spec = blocks.BLOCKS[design]
    files = blocks.source_files(design)
    build = paths.HARDEN_BUILD_DIR / design
    src, gen = build / 'src', build / 'gen'
    if src.exists():
        shutil.rmtree(src)
    if gen.exists():
        shutil.rmtree(gen)
    src.mkdir(parents=True)
    gen.mkdir(parents=True)

    # ---- copy (flat; a clashing file name gets its folder as prefix)
    local = []
    for f in files:
        dst = src / f.name
        if dst.exists():
            dst = src / '{}__{}'.format(f.parent.name, f.name)
        shutil.copy2(f, dst)
        local.append(dst)
    prep = spec.get('prep', [])

    # ---- miaow: expand embedded-perl .vp files
    if 'veriperl' in prep:
        perl = tool('perl', 'PERL') or sys.exit('perl not found (needed for miaow .vp files)')
        script = paths.MIAOW_DIR / 'scripts' / 'veriperl.pl'
        expanded = []
        for f in local:
            if f.suffix == '.vp':
                out = f.with_suffix('.v')
                run([perl, script, '-i', f.name, '-o', out.name], cwd=src)
                expanded.append(out)
            else:
                expanded.append(f)
        local = expanded

    # ---- tiny-gpu: trailing commas in parameter lists
    if 'fix_sv' in prep:
        fix_sv.main([str(f) for f in local if f.suffix in ('.sv', '.v')])

    top = spec.get('top')
    titan_cfg = {}
    if 'titan_config' in spec:
        titan_cfg = json.loads((blocks.repo(design) / spec['titan_config']).read_text())
        top = titan_cfg['DESIGN_NAME']

    # ---- sv2v: one Verilog-2005 file holding only the top's hierarchy
    rtl_inputs = [f for f in local if f.suffix in ('.sv', '.v')]
    if 'sv2v' in prep:
        sv2v = tool('sv2v', 'SV2V') or sys.exit(
            'sv2v not found: put it on PATH, in {}, or set $SV2V'.format(paths.HARDEN_TOOLS_DIR))
        out = gen / '{}.v'.format(top)
        cmd = [sv2v, '--top={}'.format(top), '--incdir={}'.format(src)]
        cmd += ['--define={}'.format(d) for d in spec.get('defines', [])]
        cmd += [str(f) for f in rtl_inputs] + ['--write={}'.format(out)]
        run(cmd, cwd=build)
        if not out.exists() or out.stat().st_size == 0:
            raise SystemExit('sv2v wrote nothing for {}'.format(design))
        verilog = ['dir::gen/{}'.format(out.name)]
    else:
        verilog = ['dir::src/{}'.format(f.name) for f in rtl_inputs]

    # ---- LibreLane config
    cfg = dict(blocks.COMMON_CONFIG)
    cfg.update({k: v for k, v in titan_cfg.items() if not k.startswith('_')})
    cfg.update(spec.get('config', {}))
    cfg['DESIGN_NAME'] = top
    cfg['VERILOG_FILES'] = verilog
    period = float(spec.get('period', cfg.get('CLOCK_PERIOD', 20))) * period_scale
    cfg['CLOCK_PERIOD'] = round(period, 3)
    if 'util' in spec:
        cfg['FP_CORE_UTIL'] = spec['util']
    cfg['FP_CORE_UTIL'] = max(5, int(round(cfg['FP_CORE_UTIL'] * util_scale)))
    cfg['PL_TARGET_DENSITY_PCT'] = min(cfg.get('PL_TARGET_DENSITY_PCT', 45), cfg['FP_CORE_UTIL'] + 10)
    sizing = None
    if prev_run:
        stats = prev_run_stats(prev_run)
        if stats and stats['cell_area_um2'] > 0:
            side, side_area, side_pins = absolute_die(stats, cfg['FP_CORE_UTIL'])
            cfg['FP_SIZING'] = 'absolute'
            cfg['DIE_AREA'] = [0, 0, side, side]
            sizing = dict(stats, die_side_um=side, side_for_area_um=side_area, side_for_pins_um=side_pins)
            print('  absolute die {0} x {0} um (cells {1} / {2} um^2 -> {3} um, {4} IO bits -> {5} um)'.format(
                side, stats['cells'], stats['cell_area_um2'], side_area, stats['io_bits'], side_pins))
        else:
            print('  --prev-run: no synthesized netlist in {}; keeping relative sizing'.format(prev_run))
    (build / 'config.json').write_text(json.dumps(cfg, indent=2))
    info = dict(design=design, gpu=spec['gpu'], top=top, clock_period=cfg['CLOCK_PERIOD'],
                fp_core_util=cfg['FP_CORE_UTIL'], prep=prep, n_sources=len(files),
                sources=[str(f) for f in files], verilog=verilog, sizing=sizing)
    (build / 'prep.json').write_text(json.dumps(info, indent=2))
    print('  {} prepared: top {} period {} ns util {}% -> {}'.format(
        design, top, cfg['CLOCK_PERIOD'], cfg['FP_CORE_UTIL'], build / 'config.json'))
    return build


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('design', choices=sorted(blocks.BLOCKS))
    ap.add_argument('--period-scale', type=float, default=1.0, help='multiply the clock period')
    ap.add_argument('--util-scale', type=float, default=1.0, help='multiply FP_CORE_UTIL (retry with a bigger die)')
    ap.add_argument('--prev-run', help='failed run dir: size an absolute die from its synthesized netlist')
    ap.add_argument('--check-only', action='store_true', help='only resolve the RTL files')
    a = ap.parse_args(argv)
    if a.check_only:
        fs = blocks.source_files(a.design)
        print('{}: {} files OK'.format(a.design, len(fs)))
        return 0
    prepare(a.design, a.period_scale, a.util_scale, a.prev_run)
    return 0


if __name__ == '__main__':
    sys.exit(main())
