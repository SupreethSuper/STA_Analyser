"""Train / evaluate the TimingPredict GNN (TimingGCN, DAC 2022) on a
train / validation / test split from paths.py.

The arrival-time target is cone-relative: primary inputs and sequential
outputs start at zero, without clock latency, SDC input delays, or required
times. Reported AT R2/MSE use only the four arrival-time channels, not the
transformed slew channels, and are not absolute-arrival or slack metrics.

Copied from TimingPredict/train_gnn.py.  The model, loss and optimiser are
unchanged (Adam lr 5e-4, 7 designs per step, MSE on net delay + cell delay +
cone-relative arrival time + transformed slew). What changed:

  * the split is paths.get_split(--approach): train / val / test design lists
    (GPU blocks included) instead of the fixed 14/7 benchmark split;
  * the validation designs pick the epoch: every --eval-every epochs the
    propagated n_atslew loss (four cone-relative arrival channels and four
    transformed slew channels) is measured on the validation designs, the
    best model is kept as best.pth, and --patience evaluations without
    improvement stop training early.  The reported best_epoch is the "optimum
    epoch" for a long run;
  * the final test uses best.pth, never the last epoch;
  * CPU or GPU via models/device.py; outputs to results/gnn_approach<N>/ (paths.py):
        history.csv      losses per evaluation (train / val)
        per_design.csv   R2 + MSE per design and split (arrival time, net, cell delay)
        summary.json     split, best_epoch, mean test/val R2, timings
        loss_curves.png  train vs validation loss
        checkpoints/best.pth, checkpoints/last.pth, stdout.log
  * upstream bugs fixed: random.sample over dict items (Python >= 3.11),
    torch.load without map_location, os.makedirs failing on an existing dir.

R2 is reported both ways: `r2` = r2_score(truth, pred) (correct), and
`r2_paper` = r2_score(pred, truth), the argument order the paper used (see
TimingPredict issue #7), for comparison with published numbers.

    ../.venv312/Scripts/python.exe -m models.train_timing_gcn --epochs 3 --eval-every 1
    ../.venv312/Scripts/python.exe -m models.train_timing_gcn --epochs 100000 --patience 50
    ../.venv312/Scripts/python.exe -m models.train_timing_gcn --test-only results/gnn_approach1/checkpoints/best.pth
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import paths
paths.ensure_venv('dgl')        # module invocation is repeated in ../.venv312 if needed

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score

from . import tee
from .data_graph import load_split
from .device import DEV, sync
from .timing_gcn import TimingGCN


def get_parser():
    p = argparse.ArgumentParser(description='TimingGCN on a paths.py train/val/test split')
    p.add_argument('--approach', help='split from paths.SPLITS (default: paths.APPROACH / $STA_APPROACH)')
    p.add_argument('--epochs', type=int, default=100000, help='maximum epochs (upstream: 100000)')
    p.add_argument('--eval-every', type=int, default=20, help='evaluate on validation every N epochs (upstream: 20)')
    p.add_argument('--patience', type=int, default=0,
                   help='stop after N evaluations without validation improvement (0 = never)')
    p.add_argument('--batch', type=int, default=7, help='training designs per step (upstream: 7)')
    p.add_argument('--lr', type=float, default=0.0005)
    p.add_argument('--seed', type=int, default=8026728)
    p.add_argument('--resident', type=int, default=None,
                   help='keep at most N graphs in RAM (default: all); others reload from disk')
    p.add_argument('--out', help='results dir (default results/gnn_approach<N>)')
    p.add_argument('--test-only', metavar='CKPT', help='evaluate a saved model instead of training')
    p.set_defaults(netdelay=True, celldelay=True, groundtruth=True)
    p.add_argument('--no_netdelay', dest='netdelay', action='store_false',
                   help='Disable the net delay training supervision (default enabled)')
    p.add_argument('--no_celldelay', dest='celldelay', action='store_false',
                   help='Disable the cell delay training supervision (default enabled)')
    p.add_argument('--no_groundtruth', dest='groundtruth', action='store_false',
                   help='Disable ground-truth breakdown in training (default enabled)')
    return p


def log(*a):
    print(*a, flush=True)


def _r2(truth, pred):
    t, p = truth.reshape(-1), pred.reshape(-1)
    if len(t) < 2 or np.allclose(t, t[0]):
        return float('nan')
    return float(r2_score(t, p))


def _r2_paper(truth, pred):
    t, p = truth.reshape(-1), pred.reshape(-1)
    if len(p) < 2 or np.allclose(p, p[0]):
        return float('nan')
    return float(r2_score(p, t))


# ------------------------------------------------------------ evaluation
def split_losses(model, store, args):
    """Mean per-design losses on one split (upstream's test-loss block)."""
    tot = dict(net=0.0, cell=0.0, at=0.0, at_prop=0.0)
    with torch.no_grad():
        model.eval()
        for k, (g, ts) in store.items():
            pred_net, pred_cell, pred_at = model(g, ts, groundtruth=True)
            _, _, pred_at_prop = model(g, ts, groundtruth=False)
            if args.netdelay:
                tot['net'] += F.mse_loss(pred_net, g.ndata['n_net_delays_log']).item()
            if args.celldelay:
                tot['cell'] += F.mse_loss(pred_cell, g.edges['cell_out'].data['e_cell_delays']).item()
            tot['at'] += F.mse_loss(pred_at, g.ndata['n_atslew']).item()
            tot['at_prop'] += F.mse_loss(pred_at_prop, g.ndata['n_atslew']).item()
    return {k: v / max(len(store), 1) for k, v in tot.items()}


def per_design(model, stores):
    """R2 / MSE per design, in full-propagation mode (as upstream test())."""
    rows = []
    model.eval()
    with torch.no_grad():
        for split, store in stores.items():
            for k, (g, ts) in store.items():
                sync()
                t0 = time.time()
                pred_net, pred_cell, pred_at = model(g, ts, groundtruth=False)
                sync()
                infer_s = time.time() - t0
                at_t = g.ndata['n_atslew'][:, :4].cpu().numpy()
                at_p = pred_at[:, :4].cpu().numpy()
                nd_t = g.ndata['n_net_delays_log'].cpu().numpy()
                nd_p = pred_net.cpu().numpy()
                cd_t = g.edges['cell_out'].data['e_cell_delays'].cpu().numpy()
                cd_p = pred_cell.cpu().numpy()
                rows.append(dict(
                    split=split, design=k, nodes=g.num_nodes(), levels=len(ts['topo']),
                    at_r2=_r2(at_t, at_p), at_r2_paper=_r2_paper(at_t, at_p),
                    at_mse=float(((at_t - at_p) ** 2).mean()),
                    net_r2=_r2(nd_t, nd_p), net_r2_paper=_r2_paper(nd_t, nd_p),
                    net_mse=float(((nd_t - nd_p) ** 2).mean()),
                    cell_r2=_r2(cd_t, cd_p), cell_mse=float(((cd_t - cd_p) ** 2).mean()),
                    infer_s=infer_s, topo_s=ts['topo_time']))
                r = rows[-1]
                log('  {:5} {:24} AT r2 {:8.4f} (paper {:8.4f})  net r2 {:8.4f}  cell r2 {:8.4f}  {:.2f}s'.format(
                    split, k, r['at_r2'], r['at_r2_paper'], r['net_r2'], r['cell_r2'], infer_s))
    return rows


def mean_by_split(rows):
    out = {}
    for split in ('train', 'val', 'test'):
        rs = [r for r in rows if r['split'] == split]
        for m in ('at_r2', 'at_r2_paper', 'net_r2', 'net_r2_paper', 'cell_r2', 'at_mse', 'net_mse', 'cell_mse'):
            v = [r[m] for r in rs if np.isfinite(r[m])]
            out['{}_{}'.format(split, m)] = float(np.mean(v)) if v else float('nan')
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plot_history(hist, path, best_epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not hist:
        return
    ep = [h['epoch'] for h in hist]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, key, title in ((axs[0], 'net', 'net delay (log space)'), (axs[1], 'cell', 'cell delay (ns)'),
                           (axs[2], 'at', 'cone-relative AT + transformed slew')):
        ax.plot(ep, [h['train_' + key] for h in hist], 'o-', ms=3, label='train (ground-truth mode)')
        ax.plot(ep, [h['val_' + key] for h in hist], 'o-', ms=3, label='val (ground-truth mode)')
        if key == 'at':
            ax.plot(ep, [h['val_at_prop'] for h in hist], 'o-', ms=3, label='val (propagated)')
        ax.axvline(best_epoch, color='grey', lw=0.8, ls='--')
        ax.set(title=title, xlabel='epoch', ylabel='MSE')
        ax.set_yscale('log')
        ax.legend(fontsize=7)
    fig.suptitle('TimingGCN training (best epoch {}, selected on validation)'.format(best_epoch), x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# -------------------------------------------------------------- training
def train(model, stores, args, out):
    ckpt_dir = out / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    data_train, data_val = stores['train'], stores['val']
    batch_size = min(args.batch, len(data_train))
    hist, best, best_epoch, since_best = [], float('inf'), -1, 0
    t_start = time.time()
    last_e = args.epochs - 1

    for e in range(args.epochs):
        t_ep = time.time()
        model.train()
        tr = dict(net=0.0, cell=0.0, at=0.0)
        optimizer.zero_grad()

        for k, (g, ts) in data_train.sample(batch_size):
            pred_net_delays, pred_cell_delays, pred_atslew = model(g, ts, groundtruth=args.groundtruth)
            loss_net_delays, loss_cell_delays = 0, 0

            if args.netdelay:
                loss_net_delays = F.mse_loss(pred_net_delays, g.ndata['n_net_delays_log'])
                tr['net'] += loss_net_delays.item()

            if args.celldelay:
                loss_cell_delays = F.mse_loss(pred_cell_delays, g.edges['cell_out'].data['e_cell_delays'])
                tr['cell'] += loss_cell_delays.item()
            else:
                # upstream workaround for a dgl bug: keep the cell-delay fork in
                # the backward graph with zero weight
                loss_cell_delays = torch.sum(pred_cell_delays) * 0.0

            loss_ats = F.mse_loss(pred_atslew, g.ndata['n_atslew'])
            tr['at'] += loss_ats.item()

            (loss_net_delays + loss_cell_delays + loss_ats).backward()

        optimizer.step()
        train_s = time.time() - t_ep

        if e == 0 or (e + 1) % args.eval_every == 0 or e == last_e:
            va = split_losses(model, data_val, args)
            row = dict(epoch=e, train_net=tr['net'] / batch_size, train_cell=tr['cell'] / batch_size,
                       train_at=tr['at'] / batch_size, val_net=va['net'], val_cell=va['cell'],
                       val_at=va['at'], val_at_prop=va['at_prop'], train_step_s=train_s,
                       elapsed_min=(time.time() - t_start) / 60)
            hist.append(row)
            # Select on propagated n_atslew loss: cone-relative arrivals plus transformed slews.
            score = va['at_prop']
            improved = score < best
            if improved:
                best, best_epoch, since_best = score, e, 0
                torch.save(model.state_dict(), ckpt_dir / 'best.pth')
            else:
                since_best += 1
            torch.save(model.state_dict(), ckpt_dir / 'last.pth')
            write_csv(out / 'history.csv', hist)
            log('Epoch {}, net delay {:.6f}/{:.6f}, cell delay {:.6f}/{:.6f}, at+slew {:.6f}/({:.6f}, {:.6f})'
                '  [step {:.1f}s, {:.1f} min]{}'.format(
                    e, row['train_net'], row['val_net'], row['train_cell'], row['val_cell'],
                    row['train_at'], row['val_at'], row['val_at_prop'], train_s, row['elapsed_min'],
                    '  * best (saved)' if improved else ''))
            if args.patience and since_best >= args.patience:
                log('early stop: {} evaluations without validation improvement'.format(since_best))
                break
    return hist, best_epoch, best, e + 1


def main(argv=None):
    args = get_parser().parse_args(argv)
    approach = paths.active_approach(args.approach)
    out = Path(args.out) if args.out else paths.gnn_results_dir(approach)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    with tee.StdoutTee(str(out / 'stdout.log'), mode='w'), tee.StderrTee(str(out / 'stderr.log'), mode='w'):
        log('TimingGCN | approach {} | device {} | results {}'.format(approach, DEV, out))
        t0 = time.time()
        stores = load_split(approach, max_resident=args.resident, log=log)
        load_s = time.time() - t0
        for k, s in stores.items():
            log('{:5}: {}'.format(k, ' '.join(s.keys())))
        model = TimingGCN().to(DEV)

        summary = dict(approach=approach, device=str(DEV), args=vars(args),
                       train_designs=stores['train'].keys(), val_designs=stores['val'].keys(),
                       test_designs=stores['test'].keys(), load_s=load_s)
        if args.test_only:
            model.load_state_dict(torch.load(args.test_only, map_location=DEV))
            summary.update(mode='test_only', checkpoint=str(args.test_only))
        else:
            t1 = time.time()
            hist, best_epoch, best_val, epochs_run = train(model, stores, args, out)
            summary.update(mode='train', epochs_run=epochs_run, best_epoch=best_epoch,
                           best_val_at_prop_mse=best_val, train_minutes=(time.time() - t1) / 60,
                           selection_rule='lowest validation propagated arrival-time MSE')
            plot_history(hist, out / 'loss_curves.png', best_epoch)
            best_ckpt = out / 'checkpoints' / 'best.pth'
            model.load_state_dict(torch.load(best_ckpt, map_location=DEV))
            summary['checkpoint'] = str(best_ckpt)
            log('evaluating best.pth (epoch {}) on train / val / test'.format(best_epoch))

        rows = per_design(model, stores)
        write_csv(out / 'per_design.csv', rows)
        summary['metrics'] = mean_by_split(rows)
        summary['minutes'] = (time.time() - t0) / 60
        (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
        m = summary['metrics']
        log('mean R2  val: AT {:.4f} net {:.4f} cell {:.4f} | test: AT {:.4f} net {:.4f} cell {:.4f}'.format(
            m['val_at_r2'], m['val_net_r2'], m['val_cell_r2'], m['test_at_r2'], m['test_net_r2'], m['test_cell_r2']))
        log('done in {:.1f} min; results in {}'.format(summary['minutes'], out))
    return summary


if __name__ == '__main__':
    main()
