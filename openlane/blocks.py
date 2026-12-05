#!/usr/bin/env python3
"""RTL recipe for every GPU block that harden_all.sh takes through LibreLane.

One entry per design name in paths.GPU_BLOCKS.  File paths are relative to the
GPU's repository (paths.GPU_REPOS[gpu]) -- no absolute path appears here; the
repository locations live in paths.py only.

Keys
  gpu        key into paths.GPU_REPOS
  top        top module
  files      ordered RTL files (globs allowed), relative to the repo
  dirs       directories whose *.v / *.vp files are all read (miaow); a
             *definitions*.v file is read first, X.vp is expanded with
             veriperl unless X.v already exists
  kit_files  files from STA_Analyser/openlane/ (wrappers)
  prep       preprocessing steps: 'fix_sv' (strip illegal trailing commas),
             'veriperl' (expand miaow .vp), 'sv2v' (lower to Verilog-2005,
             keeping only the top's hierarchy)
  defines    preprocessor defines for sv2v
  titan_config  an existing LibreLane config in the Titan repo to start from
  period     CLOCK_PERIOD in ns (the 21 benchmarks use 10..65 ns)
  util       FP_CORE_UTIL %, density PL_TARGET_DENSITY_PCT %
  config     extra LibreLane variables

    python3 blocks.py --list          # every design name
    python3 blocks.py --check         # every RTL file resolves (no tools needed)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402

SV2V = ['sv2v']

# VeriGPU: the file list of its own test/timing/delay_prop_gpu_die.sh; sv2v
# --top keeps only the chosen top's hierarchy, so every block can share it.
_VERIGPU_FILES = [
    'src/const.sv', 'src/op_const.sv', 'src/assert_ignore.sv',
    'src/float/float_params.sv', 'src/float/float_add_pipeline.sv',
    'src/int/chunked_add_task.sv', 'src/int/chunked_sub_task.sv',
    'src/generated/mul_pipeline_cycle_24bit_2bpc.sv', 'src/float/float_mul_pipeline.sv',
    'src/generated/mul_pipeline_cycle_32bit_2bpc.sv', 'src/int/mul_pipeline_32bit.sv',
    'src/int/int_div_regfile.sv', 'src/core.sv', 'src/mem_small.sv',
    'src/global_mem_controller.sv', 'src/gpu_controller.sv', 'src/gpu_die.sv',
]


def _verigpu(top, period):
    return dict(gpu='verigpu', top=top, files=_VERIGPU_FILES, prep=SV2V, period=period)


_MIAOW = 'src/verilog/rtl/'


def _miaow(block, extra=(), period=25):
    return dict(gpu='miaow', top=block,
                dirs=[_MIAOW + 'common'] + [_MIAOW + e for e in extra] + [_MIAOW + block],
                prep=['veriperl', 'sv2v'], period=period)


_NYUZI = 'hardware/core/'
_NYUZI_HDR = [_NYUZI + 'defines.svh', _NYUZI + 'config.svh']


def _nyuzi(top, files, period=25, util=30):
    return dict(gpu='nyuzi', top=top, files=_NYUZI_HDR + [_NYUZI + f for f in files],
                prep=SV2V, period=period, util=util)


BLOCKS = {
    # ---------------------------------------------------------------- tiny-gpu
    # the whole GPU (NUM_CORES=2, THREADS_PER_BLOCK=4, ~13k cells), behind a
    # wrapper that packs gpu's unpacked-array memory ports into flat buses
    'tinygpu_top': dict(gpu='tiny_gpu', top='tiny_gpu_top', files=['src/*.sv'],
                        kit_files=['wrappers/tiny_gpu_top.sv'], prep=['fix_sv', 'sv2v'], period=20),

    # ----------------------------------------------------------------- VeriGPU
    'verigpu_gpu_die':   _verigpu('gpu_die', 20),       # whole die: core + controllers + 16-word memory
    'verigpu_core':      _verigpu('core', 20),
    'verigpu_float_add': _verigpu('float_add_pipeline', 15),
    'verigpu_float_mul': _verigpu('float_mul_pipeline', 15),
    'verigpu_mul32':     _verigpu('mul_pipeline_32bit', 15),
    'verigpu_int_div':   _verigpu('int_div_regfile', 15),

    # ------------------------------------------------------------------- miaow
    # compute-unit sub-blocks; the VGPR/SGPR register files are left out (far
    # too large as flop arrays for a standard-cell flow)
    # alu/ is shared: alu #(MODULE) picks simd_alu or simf_alu in a generate
    # block, so both units' ALU definitions are supplied to both blocks
    'miaow_simd':   _miaow('simd', extra=['alu', 'simf']),
    'miaow_simf':   _miaow('simf', extra=['alu', 'simd']),
    'miaow_decode': _miaow('decode'),
    'miaow_lsu':    _miaow('lsu'),
    'miaow_fetch':  _miaow('fetch'),
    'miaow_salu':   _miaow('salu'),
    'miaow_issue':  _miaow('issue'),

    # ------------------------------------------------------------------- Titan
    # the repo's own LibreLane configs (fp32_fma and tensor_core_array were
    # already hardened by its authors); gpu_top is left out -- its config
    # points at missing files and a 0.66 ns clock
    'titan_fp32_fma':          dict(gpu='titan', titan_config='openlane/titan_x5_fp32_fma/config.json'),
    'titan_rt_core':           dict(gpu='titan', titan_config='openlane/titan_x5_rt_core/config.json'),
    'titan_rasterizer':        dict(gpu='titan', titan_config='openlane/titan_x5_rasterizer/config.json'),
    'titan_tensor_core_array': dict(gpu='titan', titan_config='openlane/titan_x6_tensor_core_array/config.json'),

    # ------------------------------------------------------------------- Nyuzi
    # pipeline stages without SRAM/cache arrays (1 core, 4 threads, 16 lanes)
    'nyuzi_fp_stage1':     _nyuzi('fp_execute_stage1', ['fp_execute_stage1.sv']),
    'nyuzi_fp_stage2':     _nyuzi('fp_execute_stage2', ['fp_execute_stage2.sv']),
    'nyuzi_fp_stage3':     _nyuzi('fp_execute_stage3', ['fp_execute_stage3.sv']),
    'nyuzi_fp_stage4':     _nyuzi('fp_execute_stage4', ['fp_execute_stage4.sv']),
    'nyuzi_fp_stage5':     _nyuzi('fp_execute_stage5', ['fp_execute_stage5.sv']),
    'nyuzi_int_execute':   _nyuzi('int_execute_stage', ['int_execute_stage.sv', 'reciprocal_rom.sv']),
    'nyuzi_decode':        _nyuzi('instruction_decode_stage', ['instruction_decode_stage.sv'], period=20),
    'nyuzi_writeback':     _nyuzi('writeback_stage', ['writeback_stage.sv', 'idx_to_oh.sv'], period=20),
    'nyuzi_thread_select': _nyuzi('thread_select_stage',
                                  ['thread_select_stage.sv', 'scoreboard.sv', 'rr_arbiter.sv',
                                   'oh_to_idx.sv', 'idx_to_oh.sv', 'sync_fifo.sv'], period=20),
}

# Applied to every block unless the block sets them.  The flow must reach
# routing + parasitic extraction + post-PnR STA; signoff DRC/LVS/XOR are not
# needed for timing data and are switched off to save hours.
COMMON_CONFIG = {
    'CLOCK_PORT': 'clk',
    'FP_SIZING': 'relative',
    'FP_CORE_UTIL': 35,
    'PL_TARGET_DENSITY_PCT': 45,
    'RUN_LINTER': False,
    'RUN_MAGIC_DRC': False,
    'RUN_KLAYOUT_DRC': False,
    'RUN_KLAYOUT_XOR': False,
    'RUN_LVS': False,
    'RUN_IRDROP_REPORT': False,
    'ERROR_ON_LINTER_ERRORS': False,
    'ERROR_ON_SYNTH_CHECKS': False,
    'pdk::sky130A': {'STD_CELL_LIBRARY': 'sky130_fd_sc_hd'},
}


def _check_names():
    named = set(paths.ALL_GPU_DESIGNS)
    have = set(BLOCKS)
    if named != have:
        raise SystemExit('blocks.py and paths.GPU_BLOCKS disagree: only in paths {} / only in blocks {}'.format(
            sorted(named - have), sorted(have - named)))
    for d, spec in BLOCKS.items():
        if d not in paths.GPU_BLOCKS[spec['gpu']]:
            raise SystemExit('{}: listed under another GPU in paths.GPU_BLOCKS'.format(d))


_check_names()


def repo(design):
    return paths.GPU_REPOS[BLOCKS[design]['gpu']]


def source_files(design):
    """Every RTL source of a block, absolute, in read order; raises on a missing file."""
    spec, root = BLOCKS[design], repo(design)
    out = []
    for pat in spec.get('files', []):
        hits = sorted(root.glob(pat)) if any(c in pat for c in '*?[') else [root / pat]
        if not hits or not all(h.is_file() for h in hits):
            raise FileNotFoundError('{}: {} not found under {}'.format(design, pat, root))
        out += hits
    # macro files (*definitions*.v) of every directory go first: sv2v applies
    # `define in file order and the RTL has no `include lines
    defs, rest = [], []
    for d in spec.get('dirs', []):
        dd = root / d
        if not dd.is_dir():
            raise FileNotFoundError('{}: directory {} not found'.format(design, dd))
        vs = sorted(dd.glob('*.v'))
        vps = [f for f in sorted(dd.glob('*.vp')) if not (dd / (f.stem + '.v')).exists()]
        defs += [f for f in vs if 'definitions' in f.name]
        rest += [f for f in vs if 'definitions' not in f.name] + vps
    out += defs + rest
    for k in spec.get('kit_files', []):
        f = paths.OPENLANE_KIT_DIR / k
        if not f.is_file():
            raise FileNotFoundError('{}: kit file {} not found'.format(design, f))
        out.append(f)
    if 'titan_config' in spec:
        import json
        cfg_path = root / spec['titan_config']
        cfg = json.loads(cfg_path.read_text())
        for v in cfg['VERILOG_FILES']:
            f = (cfg_path.parent / v.replace('dir::', '')).resolve()
            if not f.is_file():
                raise FileNotFoundError('{}: {} (from {}) not found'.format(design, f, cfg_path))
            out.append(f)
    return out


def main(argv):
    if argv[:1] == ['--list']:
        for gpu, designs in paths.GPU_BLOCKS.items():
            for d in designs:
                print(d)
        return 0
    if argv[:1] == ['--check']:
        bad = 0
        for d in BLOCKS:
            try:
                fs = source_files(d)
                print('[OK]      {:24} {:3} files  top {}'.format(
                    d, len(fs), BLOCKS[d].get('top', '(titan config)')))
            except FileNotFoundError as e:
                bad += 1
                print('[MISSING] {}'.format(e))
        return 1 if bad else 0
    print(__doc__)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
