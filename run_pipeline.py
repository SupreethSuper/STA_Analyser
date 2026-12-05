"""Run every model on one train / val / test split and check what they wrote.

    ../.venv312/Scripts/python.exe run_pipeline.py --epochs 3            # the 2-5 epoch readiness run
    ../.venv312/Scripts/python.exe run_pipeline.py --approach bench --epochs 3
    ../.venv312/Scripts/python.exe run_pipeline.py --models gnn,dt

Models (each runs in its own process, with this interpreter):
  gnn          train_gnn.py           --epochs N --eval-every 1 (or --gnn-* options)
  kmeans_net   k_means_net_delay.py   --max-iter N  (N = --epochs; omit --epochs to run to convergence)
  kmeans_cell  k_means_Cell_delay.py  --max-iter N
  dt           decision_tree.py       (no epochs: always a full fit)
  rf           random_forest_baseline.py (no epochs: --rf-seeds / --rf-trees)
  odhd         slack_hd.py            (multi-class hyperdimensional; fixed epochs)

Everything goes to results/pipeline_approach<A>[_ep<N>]/<model>/ (paths.RESULTS_DIR),
plus pipeline_summary.json / .csv with the headline validation and test
metrics of each model, and a check that every expected output file exists.
For the HD classifier (legacy pipeline key `odhd`), non_c1 metrics are
delay-class C1-vs-rest scores, not slack-derived timing-violation scores.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import paths

HERE = Path(__file__).resolve().parent
MODELS = ('gnn', 'kmeans_net', 'kmeans_cell', 'dt', 'rf', 'odhd')

EXPECTED = {
    'gnn': ['history.csv', 'per_design.csv', 'summary.json', 'loss_curves.png', 'checkpoints/best.pth',
            'checkpoints/last.pth', 'stdout.log'],
    'kmeans_net': ['summary.json', 'variants.csv', 'per_design.csv', 'history.csv', 'classes.csv',
                   'confusion_matrix.csv', 'clusters.csv', 'error_vs_iteration.png', 'error_vs_k.png',
                   'confusion_matrix.png', 'pred_vs_true.png', 'variants_val_vs_test.png', 'stdout.log'],
    'dt': ['split.json'] + ['{}/{}'.format(t, f) for t in ('net_delay', 'cell_delay')
                            for f in ('metrics.csv', 'val_metrics.csv', 'tuning.csv', 'pooled_predictions.csv',
                                      'decision_tree.png', 'confusion_matrix.png', 'design_macro_f1.png',
                                      'feature_importance.png')],
    'rf': ['summary.csv'] + ['{}/{}'.format(t, f) for t in ('net_delay', 'cell_delay')
                             for f in ('metrics.csv', 'val_metrics.csv', 'summary.csv', 'val_summary.csv',
                                       'validation_tuning.csv', 'confusion_matrix.csv', 'metadata.json',
                                       'seed_scores.png', 'confusion_matrix.png', 'feature_importance.png')],
}
EXPECTED['odhd'] = ['split.json'] + ['{}/{}'.format(t, f) for t in ('net_delay', 'cell_delay')
                                     for f in ('metrics.csv', 'val_metrics.csv', 'tuning.csv', 'pooled_predictions.csv',
                                               'metadata.json', 'confusion_matrix.png', 'design_macro_f1.png',
                                               'similarity_by_class.png')]
EXPECTED['kmeans_cell'] = EXPECTED['kmeans_net']


def command(model, approach, out, a):
    py = [sys.executable, '-W', 'ignore']
    if model == 'gnn':
        cmd = py + [str(HERE / 'train_gnn.py'), '--approach', approach, '--out', str(out)]
        epochs = a.gnn_epochs if a.gnn_epochs is not None else a.epochs
        cmd += ['--epochs', str(epochs if epochs is not None else 100000)]
        eval_every = a.gnn_eval_every or (1 if (epochs or 0) <= 20 else 20)
        cmd += ['--eval-every', str(eval_every), '--patience', str(a.gnn_patience)]
        if a.gnn_resident is not None:
            cmd += ['--resident', str(a.gnn_resident)]
        return cmd
    if model in ('kmeans_net', 'kmeans_cell'):
        script = 'k_means_net_delay.py' if model == 'kmeans_net' else 'k_means_Cell_delay.py'
        cmd = py + [str(HERE / script), '--approach', approach, '--out', str(out)]
        it = a.kmeans_max_iter if a.kmeans_max_iter is not None else a.epochs
        if it is not None:
            cmd += ['--max-iter', str(it)]
        return cmd
    if model == 'dt':
        return py + [str(HERE / 'decision_tree.py'), '--approach', approach, '--out', str(out)]
    if model == 'rf':
        cmd = py + [str(HERE / 'random_forest_baseline.py'), '--approach', approach, '--out', str(out)]
        if a.rf_seeds:
            cmd += ['--seeds'] + [str(s) for s in a.rf_seeds]
        if a.rf_trees:
            cmd += ['--n-estimators', str(a.rf_trees)]
        return cmd
    if model == 'odhd':
        return py + [str(HERE / 'slack_hd.py'), '--approach', approach, '--out', str(out)]
    raise ValueError(model)


# ---------------------------------------------------------- read results
def _csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _mean_design_f1(path):
    rows = [r for r in _csv(path) if r['design'] != 'POOLED']
    if 'seed' in (rows[0] if rows else {}):
        # random forest: mean over seeds of the per-design mean
        by_seed = {}
        for r in rows:
            by_seed.setdefault(r['seed'], []).append(float(r['macro_f1']))
        return sum(sum(v) / len(v) for v in by_seed.values()) / len(by_seed)
    return sum(float(r['macro_f1']) for r in rows) / len(rows) if rows else float('nan')


def _pooled_f1(path):
    return _pooled_metric(path, 'macro_f1')


def _pooled_metric(path, metric):
    rows = [float(r[metric]) for r in _csv(path) if r['design'] == 'POOLED']
    return sum(rows) / len(rows) if rows else float('nan')


def headline(model, out):
    """{metric: value} for one finished model: validation and test scores."""
    m = {}
    if model == 'gnn':
        s = json.loads((out / 'summary.json').read_text())
        for k in ('val_at_r2', 'test_at_r2', 'val_net_r2', 'test_net_r2', 'val_cell_r2', 'test_cell_r2',
                  'test_at_r2_paper', 'test_net_r2_paper'):
            m[k] = s['metrics'][k]
        m['best_epoch'] = s.get('best_epoch')
        m['epochs_run'] = s.get('epochs_run')
    elif model in ('kmeans_net', 'kmeans_cell'):
        s = json.loads((out / 'summary.json').read_text())
        sel = s['selected']
        m.update(val_r2=sel['val_r2'], test_r2=sel['test_r2'], test_r2_paper=sel.get('test_r2_paper'),
                 val_macro_f1=sel.get('val_f1_macro'), test_macro_f1=sel.get('test_f1_macro'),
                 head=sel['head'], k=sel.get('k'), n_iter=sel.get('n_iter'))
    elif model in ('dt', 'rf', 'odhd'):
        for task in ('net_delay', 'cell_delay'):
            m['{}_val_macro_f1'.format(task)] = _mean_design_f1(out / task / 'val_metrics.csv')
            m['{}_test_macro_f1'.format(task)] = _mean_design_f1(out / task / 'metrics.csv')
            m['{}_test_pooled_macro_f1'.format(task)] = _pooled_f1(out / task / 'metrics.csv')
            if model == 'odhd':
                for split, filename in (('val', 'val_metrics.csv'), ('test', 'metrics.csv')):
                    metric_path = out / task / filename
                    for metric in ('non_c1_accuracy', 'non_c1_f1'):
                        m['{}_{}_{}'.format(task, split, metric)] = _pooled_metric(metric_path, metric)
    return m


def run(approach, a, out_root=None, models=MODELS, log=print):
    approach = paths.active_approach(approach)
    if out_root is None:
        out_root = paths.RESULTS_DIR / ('pipeline_approach{}'.format(approach)
                                        + ('' if a.epochs is None else '_ep{}'.format(a.epochs)))
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    train, val, test = paths.get_split(approach)
    log('approach {} | {} train / {} val / {} test designs | results {}'.format(
        approach, len(train), len(val), len(test), out_root))
    summary = dict(approach=approach, epochs=a.epochs, train=train, val=val, test=test, models={})
    prev_file = out_root / 'pipeline_summary.json'
    if prev_file.exists():
        # keep finished models that this call does not rerun (resume with --models a,b)
        try:
            prev = json.loads(prev_file.read_text())
            if prev.get('approach') == approach and prev.get('epochs') == a.epochs:
                summary['models'] = {m: e for m, e in prev.get('models', {}).items() if m not in models}
        except (OSError, ValueError):
            pass
    for model in models:
        out = out_root / model
        cmd = command(model, approach, out, a)
        log('\n=== {} ===\n$ {}'.format(model, ' '.join(cmd)))
        t0 = time.time()
        with open(out_root / '{}.log'.format(model), 'w', encoding='utf-8') as lf:
            p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace')
            for line in p.stdout:
                lf.write(line)
                if not a.quiet:
                    sys.stdout.write('  ' + line)
            rc = p.wait()
        minutes = (time.time() - t0) / 60
        missing = [f for f in EXPECTED[model] if not (out / f).exists()]
        entry = dict(returncode=rc, minutes=round(minutes, 2), out=str(out), missing_outputs=missing)
        if rc == 0:
            try:
                entry['metrics'] = headline(model, out)
            except (OSError, KeyError, ValueError) as e:
                entry['metrics_error'] = repr(e)
        entry['ok'] = rc == 0 and not missing and 'metrics' in entry
        summary['models'][model] = entry
        log('{} {} in {:.1f} min{}'.format(model, 'OK' if entry['ok'] else 'FAILED', minutes,
                                           '' if not missing else '; missing: ' + ', '.join(missing)))
        (out_root / 'pipeline_summary.json').write_text(json.dumps(summary, indent=1, default=str))
    rows = []
    for model, e in summary['models'].items():
        for k, v in (e.get('metrics') or {}).items():
            rows.append(dict(approach=approach, model=model, metric=k, value=v))
    if rows:
        with open(out_root / 'pipeline_summary.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['approach', 'model', 'metric', 'value'])
            w.writeheader()
            w.writerows(rows)
    summary['all_ok'] = all(e['ok'] for e in summary['models'].values())
    (out_root / 'pipeline_summary.json').write_text(json.dumps(summary, indent=1, default=str))
    return summary, out_root


def print_table(summary, log=print):
    log('\n{:12} {:>6} {:>8}  headline metrics'.format('model', 'ok', 'minutes'))
    for model, e in summary['models'].items():
        ms = e.get('metrics') or {}
        txt = '  '.join('{}={:.4f}'.format(k, v) if isinstance(v, float) else '{}={}'.format(k, v)
                        for k, v in ms.items())
        log('{:12} {:>6} {:>8.1f}  {}'.format(model, 'yes' if e['ok'] else 'NO', e['minutes'], txt))


def add_model_args(ap):
    """Options shared with compare_approaches.py."""
    ap.add_argument('--epochs', type=int, help='GNN epochs and k-means iteration cap (e.g. 3); omit for full runs')
    ap.add_argument('--models', default=','.join(MODELS), help='comma list from ' + ','.join(MODELS))
    ap.add_argument('--gnn-epochs', type=int, help='override the GNN epoch count')
    ap.add_argument('--gnn-eval-every', type=int)
    ap.add_argument('--gnn-patience', type=int, default=0)
    ap.add_argument('--gnn-resident', type=int, help='max graphs kept in RAM by the GNN')
    ap.add_argument('--kmeans-max-iter', type=int, help='override the k-means iteration cap')
    ap.add_argument('--rf-seeds', type=int, nargs='+')
    ap.add_argument('--rf-trees', type=int)
    ap.add_argument('--quiet', action='store_true', help="don't echo the models' output")
    return ap


def parse_models(text):
    models = [m.strip() for m in text.split(',') if m.strip()]
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise SystemExit('unknown model(s): {}'.format(bad))
    return models


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--approach', help='split from paths.SPLITS (default paths.APPROACH / $STA_APPROACH)')
    ap.add_argument('--out', help='results root (default results/pipeline_approach<A>[_ep<N>])')
    return add_model_args(ap)


def main(argv=None):
    a = parser().parse_args(argv)
    models = parse_models(a.models)
    summary, out_root = run(a.approach, a, a.out, models)
    print_table(summary)
    print('\n{}  ->  {}'.format('ALL MODELS OK' if summary['all_ok'] else 'SOME MODELS FAILED',
                                out_root / 'pipeline_summary.json'))
    return 0 if summary['all_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
