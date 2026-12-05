"""Decide between split approach 1 and 2 (paths.SPLITS) by running every model on both.

    ../.venv312/Scripts/python.exe compare_approaches.py                  # run both, then vote
    ../.venv312/Scripts/python.exe compare_approaches.py --apply          # ...and write the winner to paths.APPROACH
    ../.venv312/Scripts/python.exe compare_approaches.py --verdict-only   # re-vote on finished runs

Each approach runs through run_pipeline.run() into
results/approach_comparison/approach<A>/.  The classical models run in full;
the GNN gets --gnn-epochs (default 200) with validation every
--gnn-eval-every (default 10) epochs and keeps its best-validation checkpoint.

Verdict: one vote per test metric below for the approach that scores higher
(an exact tie or a metric missing from either approach gives no vote).  Most
votes wins; a tie goes to the higher GNN cone-relative arrival-time R^2.

    gnn          test_at_r2, test_net_r2
    kmeans_net   test_r2          kmeans_cell  test_r2
    dt           net_delay_test_macro_f1, cell_delay_test_macro_f1
    rf           net_delay_test_macro_f1, cell_delay_test_macro_f1
    odhd         net_delay_test_macro_f1, cell_delay_test_macro_f1

Caveat (printed with the verdict): the approaches hold out different GPUs, so
their test sets differ.  The vote says which arrangement of the same designs
gives models that generalise better to the GPUs left out, not that one test
set is easier.

Outputs: results/approach_comparison/comparison.csv (every val/test metric,
including the HD classifier's non-C1 delay-class metrics, side by side) and
verdict.json.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import paths
import run_pipeline as rp

VOTE_METRICS = [
    ('gnn', 'test_at_r2'),
    ('gnn', 'test_net_r2'),
    ('kmeans_net', 'test_r2'),
    ('kmeans_cell', 'test_r2'),
    ('dt', 'net_delay_test_macro_f1'),
    ('dt', 'cell_delay_test_macro_f1'),
    ('rf', 'net_delay_test_macro_f1'),
    ('rf', 'cell_delay_test_macro_f1'),
    ('odhd', 'net_delay_test_macro_f1'),
    ('odhd', 'cell_delay_test_macro_f1'),
]
TIEBREAK = ('gnn', 'test_at_r2')
CAVEAT = ('The approaches hold out different GPUs (approach 1 tests on Titan + Nyuzi, approach 2 on '
          'miaow), so the test sets differ; the verdict compares how well each arrangement generalises '
          'to the GPUs it leaves out.')


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v


def vote(summaries):
    """summaries: {approach: pipeline summary}. Returns the verdict dict."""
    approaches = list(summaries)

    def metric(a, model, key):
        e = summaries[a].get('models', {}).get(model) or {}
        v = (e.get('metrics') or {}).get(key)
        return v if (e.get('ok') and _num(v)) else None

    votes = {a: 0 for a in approaches}
    table = []
    for model, key in VOTE_METRICS:
        vals = {a: metric(a, model, key) for a in approaches}
        have = {a: v for a, v in vals.items() if v is not None}
        winner = None
        if len(have) == len(approaches):
            best = max(have.values())
            top = [a for a, v in have.items() if v == best]
            if len(top) == 1:
                winner = top[0]
                votes[winner] += 1
        table.append(dict(model=model, metric=key, values=vals, vote=winner))

    ranked = sorted(approaches, key=lambda a: -votes[a])
    leaders = [a for a in approaches if votes[a] == votes[ranked[0]]]
    rule = 'most votes'
    if len(leaders) > 1:
        tb = {a: metric(a, *TIEBREAK) for a in leaders}
        if all(v is not None for v in tb.values()) and len(set(tb.values())) > 1:
            winner = max(leaders, key=lambda a: tb[a])
            rule = 'tie on votes, broken by {} {}'.format(*TIEBREAK)
        else:
            winner = leaders[0]
            rule = 'tie on votes and on the tie-break; kept the first approach listed'
    else:
        winner = leaders[0]
    return dict(winner=winner, rule=rule, votes=votes, n_metrics=len(VOTE_METRICS),
                metrics=table, caveat=CAVEAT)


def write_comparison(summaries, out):
    rows = {}
    for a, s in summaries.items():
        for model, e in s.get('models', {}).items():
            for k, v in (e.get('metrics') or {}).items():
                rows.setdefault((model, k), {})[a] = v
    approaches = list(summaries)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'metric'] + ['approach_{}'.format(a) for a in approaches] + ['voted'])
        voted = {(m, k) for m, k in VOTE_METRICS}
        for (model, k), vals in rows.items():
            w.writerow([model, k] + [vals.get(a, '') for a in approaches] + ['yes' if (model, k) in voted else ''])


def apply_winner(approach):
    """Rewrite the APPROACH line of paths.py -- the only code change the decision needs."""
    pf = Path(paths.__file__)
    text = pf.read_text(encoding='utf-8')
    new, n = re.subn(r'^APPROACH\s*=\s*.*$', 'APPROACH = "{}"'.format(approach), text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit('could not find the APPROACH = ... line in {}'.format(pf))
    pf.write_text(new, encoding='utf-8')
    return pf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--approaches', nargs='+', default=['1', '2'], help='approaches to compare (paths.SPLITS keys)')
    ap.add_argument('--out', help='default results/approach_comparison')
    ap.add_argument('--verdict-only', action='store_true', help="don't run, re-vote on the finished runs in --out")
    ap.add_argument('--apply', action='store_true', help='write the winner to APPROACH in paths.py')
    rp.add_model_args(ap)
    ap.set_defaults(gnn_epochs=200, gnn_eval_every=10)
    a = ap.parse_args(argv)
    models = rp.parse_models(a.models)
    root = Path(a.out) if a.out else paths.RESULTS_DIR / 'approach_comparison'
    root.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for appr in a.approaches:
        out = root / 'approach{}'.format(appr)
        if a.verdict_only:
            sf = out / 'pipeline_summary.json'
            if not sf.exists():
                raise SystemExit('{} missing -- run without --verdict-only first'.format(sf))
            summaries[appr] = json.loads(sf.read_text())
            continue
        print('\n##### approach {} #####'.format(appr), flush=True)
        summaries[appr], _ = rp.run(appr, a, out, models)
        rp.print_table(summaries[appr])

    verdict = vote(summaries)
    verdict['approaches'] = {appr: dict(train=s.get('train'), val=s.get('val'), test=s.get('test'),
                                        all_models_ok=s.get('all_ok'))
                             for appr, s in summaries.items()}
    verdict['gnn_epochs'] = a.gnn_epochs
    write_comparison(summaries, root / 'comparison.csv')

    print('\n{:12} {:26} '.format('model', 'test metric') + ' '.join('{:>12}'.format('appr ' + x)
                                                                  for x in a.approaches) + '   vote')
    for r in verdict['metrics']:
        vals = ' '.join('{:>12}'.format('-' if r['values'][x] is None else '{:.4f}'.format(r['values'][x]))
                        for x in a.approaches)
        print('{:12} {:26} {}   {}'.format(r['model'], r['metric'], vals, r['vote'] or '-'))
    print('\nvotes: ' + ', '.join('approach {} = {}'.format(x, v) for x, v in verdict['votes'].items()))
    print('WINNER: approach {} ({})'.format(verdict['winner'], verdict['rule']))
    print('note: ' + CAVEAT)
    if a.apply:
        pf = apply_winner(verdict['winner'])
        verdict['applied_to'] = str(pf)
        print('paths.APPROACH set to "{}" in {}'.format(verdict['winner'], pf))
    else:
        print('to make it the default:  set APPROACH = "{}" in paths.py  (or rerun with --apply)'.format(
            verdict['winner']))
    (root / 'verdict.json').write_text(json.dumps(verdict, indent=1, default=str))
    print('results: {}  and  {}'.format(root / 'comparison.csv', root / 'verdict.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
