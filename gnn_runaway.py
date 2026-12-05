"""Test the best saved TimingGCN model without training any further.

Picks up where train_gnn.py left off: loads checkpoints/best.pth (the epoch
with the lowest validation propagated n_atslew loss so far: cone-relative
arrival plus transformed slew), evaluates it
on the train / val / test designs of the active split, and writes the results.
Safe to run while train_gnn.py is still training: the checkpoint is read into
memory in one go, and every output gets a `runaway_` prefix so nothing that
train_gnn.py writes (stdout.log, history.csv, summary.json, per_design.csv)
is overwritten.

All locations come from paths.py (paths.gnn_results_dir / paths.gnn_checkpoint).
Outputs, in results/gnn_approach<N>/:
    runaway_per_design.csv   R2 + MSE per design and split
    runaway_summary.json     checkpoint, best epoch, mean train/val/test R2
    runaway_loss_curves.png  train vs validation loss up to now (from history.csv)
    runaway_stdout.log

    ../.venv312/Scripts/python.exe gnn_runaway.py                 # best.pth of paths.APPROACH
    ../.venv312/Scripts/python.exe gnn_runaway.py --which last    # the latest epoch instead
    ../.venv312/Scripts/python.exe gnn_runaway.py --ckpt some/other.pth
"""
import argparse
import csv
import io
import json
import time
from pathlib import Path

import paths
paths.ensure_venv('dgl')        # `python gnn_runaway.py` with the system Python -> re-run in ../.venv312

import torch

import tee
import train_gnn as tg          # per_design, mean_by_split, write_csv, plot_history, log
from data_graph import load_split
from device import DEV
from model import TimingGCN


def get_parser():
    p = argparse.ArgumentParser(description='Evaluate the saved TimingGCN checkpoint (no training)')
    p.add_argument('--approach', help='split from paths.SPLITS (default: paths.APPROACH / $STA_APPROACH)')
    p.add_argument('--which', choices=('best', 'last'), default='best',
                   help='which checkpoint in the results folder (default: best)')
    p.add_argument('--ckpt', help='explicit checkpoint file (overrides --which)')
    p.add_argument('--out', help='results dir (default: paths.gnn_results_dir)')
    p.add_argument('--resident', type=int, default=None,
                   help='keep at most N graphs in RAM (default: all); others reload from disk')
    return p


def read_history(path):
    """history.csv rows as float dicts ([] when absent)."""
    if not path.exists():
        return []
    with open(path, newline='') as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def load_checkpoint(path, tries=5):
    """Read the whole file first, then deserialize, retrying in case
    train_gnn.py was half-way through rewriting it."""
    for i in range(tries):
        try:
            return torch.load(io.BytesIO(path.read_bytes()), map_location=DEV)
        except Exception as e:          # partial write -> wait and retry
            if i == tries - 1:
                raise
            tg.log('  checkpoint not readable yet ({}); retrying'.format(type(e).__name__))
            time.sleep(3)


def main(argv=None):
    args = get_parser().parse_args(argv)
    approach = paths.active_approach(args.approach)
    out = Path(args.out) if args.out else paths.gnn_results_dir(approach)
    ckpt = Path(args.ckpt) if args.ckpt else paths.gnn_checkpoint(approach, args.which)
    if not ckpt.exists():
        raise SystemExit('no checkpoint at {}; train first with {}'.format(ckpt, paths.GNN_TRAIN_SCRIPT.name))
    out.mkdir(parents=True, exist_ok=True)

    with tee.StdoutTee(str(out / 'runaway_stdout.log'), mode='w'):
        log = tg.log
        log('TimingGCN test-only | approach {} | device {} | checkpoint {}'.format(approach, DEV, ckpt))
        t0 = time.time()

        # where training stood when this checkpoint was taken
        hist = read_history(out / 'history.csv')
        best_row = min(hist, key=lambda r: r['val_at_prop']) if hist else None
        ckpt_epoch = None
        if hist:
            ckpt_epoch = int(best_row['epoch']) if args.which == 'best' and not args.ckpt \
                else (int(hist[-1]['epoch']) if not args.ckpt else None)
            log('history: {} evaluations, last epoch {} ({:.1f} min); best val epoch {} (val AT prop MSE {:.4f})'
                .format(len(hist), int(hist[-1]['epoch']), hist[-1]['elapsed_min'],
                        int(best_row['epoch']), best_row['val_at_prop']))
            tg.plot_history(hist, out / 'runaway_loss_curves.png', int(best_row['epoch']))

        model = TimingGCN().to(DEV)
        model.load_state_dict(load_checkpoint(ckpt))
        ckpt_mtime = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ckpt.stat().st_mtime))

        stores = load_split(approach, max_resident=args.resident, log=log)
        for k, s in stores.items():
            log('{:5}: {}'.format(k, ' '.join(s.keys())))

        log('evaluating {} (epoch {}) on train / val / test'.format(ckpt.name, ckpt_epoch))
        rows = tg.per_design(model, stores)
        tg.write_csv(out / 'runaway_per_design.csv', rows)

        summary = dict(mode='test_only (gnn_runaway)', approach=approach, device=str(DEV),
                       checkpoint=str(ckpt), checkpoint_saved=ckpt_mtime, checkpoint_epoch=ckpt_epoch,
                       train_designs=stores['train'].keys(), val_designs=stores['val'].keys(),
                       test_designs=stores['test'].keys(),
                       training_progress=dict(evaluations=len(hist),
                                              last_epoch=int(hist[-1]['epoch']) if hist else None,
                                              train_minutes=hist[-1]['elapsed_min'] if hist else None,
                                              best_epoch=int(best_row['epoch']) if hist else None,
                                              best_val_at_prop_mse=best_row['val_at_prop'] if hist else None),
                       metrics=tg.mean_by_split(rows))
        summary['minutes'] = (time.time() - t0) / 60
        (out / 'runaway_summary.json').write_text(json.dumps(summary, indent=1, default=str))

        m = summary['metrics']
        log('mean R2  train: AT {:.4f} net {:.4f} cell {:.4f}'.format(
            m['train_at_r2'], m['train_net_r2'], m['train_cell_r2']))
        log('mean R2  val  : AT {:.4f} net {:.4f} cell {:.4f}'.format(
            m['val_at_r2'], m['val_net_r2'], m['val_cell_r2']))
        log('mean R2  test : AT {:.4f} net {:.4f} cell {:.4f}   (paper order: AT {:.4f} net {:.4f})'.format(
            m['test_at_r2'], m['test_net_r2'], m['test_cell_r2'], m['test_at_r2_paper'], m['test_net_r2_paper']))
        log('done in {:.1f} min; results in {}'.format(summary['minutes'], out))
    return summary


if __name__ == '__main__':
    main()
