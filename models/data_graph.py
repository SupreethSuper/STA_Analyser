"""Graph loading for the TimingPredict GNN (from TimingPredict/data_graph.py).

Changes vs. upstream:
  * graph location and the train/val/test split come from paths.py
    (paths.GRAPH_DIR, paths.get_split) instead of a hardcoded 14/7 split;
  * the device comes from models/device.py (CPU when DGL has no CUDA build);
  * nothing is loaded at import time -- call load_split();
  * a GraphStore can keep only N graphs resident (--resident) and reload the
    rest from disk on use, for machines without RAM for every graph at once.
    The per-graph topological levels are computed once and always kept.

The per-graph preprocessing (log net delays, zeroing uninitialised arrival
times, n_atslew, the index sets in `ts`) is unchanged.
"""
import random
import time
from collections import OrderedDict

import torch
import dgl

import paths
from .device import DEV, sync


def gen_topo(g_hetero):
    sync()
    time_s = time.time()
    na, nb = g_hetero.edges(etype='net_out', form='uv')
    ca, cb = g_hetero.edges(etype='cell_out', form='uv')
    g = dgl.graph((torch.cat([na, ca]).cpu(), torch.cat([nb, cb]).cpu()),
                  num_nodes=g_hetero.num_nodes())
    topo = dgl.topological_nodes_generator(g)
    ret = [t.to(DEV) for t in topo]
    sync()
    return ret, time.time() - time_s


def _read_graph(design):
    g = dgl.load_graphs(str(paths.graph_file(design)))[0][0].to(DEV)
    g.ndata['n_net_delays_log'] = torch.log(0.0001 + g.ndata['n_net_delays']) + 7.6
    invalid_nodes = torch.abs(g.ndata['n_ats']) > 1e20   # ignore all uninitialized stray pins
    g.ndata['n_ats'][invalid_nodes] = 0
    g.ndata['n_slews'][invalid_nodes] = 0
    g.ndata['n_atslew'] = torch.cat([
        g.ndata['n_ats'],
        torch.log(0.0001 + g.ndata['n_slews']) + 3
    ], dim=1)
    g.edges['cell_out'].data['ef'] = g.edges['cell_out'].data['ef'].type(torch.float32)
    g.edges['cell_out'].data['e_cell_delays'] = g.edges['cell_out'].data['e_cell_delays'].type(torch.float32)
    return g


def _index_sets(g, topo, topo_time):
    # DGL wants node ids in the graph's own idtype: the authors' graphs are
    # int32, the ones preprocessing/make_dataset.py writes are int64.
    topo = [t.type(g.idtype) for t in topo]
    return {'input_nodes': (g.ndata['nf'][:, 1] < 0.5).nonzero().flatten().type(g.idtype),
            'output_nodes': (g.ndata['nf'][:, 1] > 0.5).nonzero().flatten().type(g.idtype),
            'output_nodes_nonpi': torch.logical_and(g.ndata['nf'][:, 1] > 0.5, g.ndata['nf'][:, 0] < 0.5).nonzero().flatten().type(g.idtype),
            'pi_nodes': torch.logical_and(g.ndata['nf'][:, 1] > 0.5, g.ndata['nf'][:, 0] > 0.5).nonzero().flatten().type(g.idtype),
            'po_nodes': torch.logical_and(g.ndata['nf'][:, 1] < 0.5, g.ndata['nf'][:, 0] > 0.5).nonzero().flatten().type(g.idtype),
            'endpoints': (g.ndata['n_is_timing_endpt'] > 0.5).nonzero().flatten().type(torch.long),
            'topo': topo,
            'topo_time': topo_time}


class GraphStore:
    """{design: (g, ts)} for one split, loaded lazily.

    max_resident=None keeps every graph in memory once loaded (upstream
    behaviour); an integer keeps at most that many, least recently used first
    out.  `ts` (index sets + topological levels) is small and always kept."""

    def __init__(self, designs, max_resident=None):
        self.designs = list(designs)
        self.max_resident = max_resident
        self._g = OrderedDict()
        self._ts = {}

    def __len__(self):
        return len(self.designs)

    def __contains__(self, d):
        return d in self.designs

    def keys(self):
        return list(self.designs)

    def get(self, d):
        if d in self._g:
            self._g.move_to_end(d)
            return self._g[d], self._ts[d]
        g = _read_graph(d)
        if d not in self._ts:
            topo, topo_time = gen_topo(g)
            self._ts[d] = _index_sets(g, topo, topo_time)
        ts = self._ts[d]
        if self.max_resident is None or self.max_resident > 0:
            self._g[d] = g
            if self.max_resident is not None:
                while len(self._g) > self.max_resident:
                    self._g.popitem(last=False)
        return g, ts

    def items(self):
        for d in self.designs:
            yield d, self.get(d)

    def sample(self, k):
        for d in random.sample(self.designs, min(k, len(self.designs))):
            yield d, self.get(d)

    def preload(self, log=print):
        for d in self.designs:
            t = time.time()
            g, ts = self.get(d)
            log('  loaded {:24} nodes {:>7} net {:>7} cell {:>7} levels {:>4}  {:.1f}s'.format(
                d, g.num_nodes(), g.num_edges('net_out'), g.num_edges('cell_out'),
                len(ts['topo']), time.time() - t))


def load_split(approach=None, max_resident=None, preload=True, log=print):
    """The three GraphStores (train, val, test) of an approach from paths.py."""
    train, val, test = paths.get_split(approach)
    stores = {k: GraphStore(v, max_resident) for k, v in (('train', train), ('val', val), ('test', test))}
    if preload and max_resident is None:
        for k, s in stores.items():
            log('{} ({} designs)'.format(k, len(s)))
            s.preload(log)
    return stores


if __name__ == '__main__':
    import sys
    stores = load_split(sys.argv[1] if len(sys.argv) > 1 else None)
    for k, s in stores.items():
        for d, (g, ts) in s.items():
            print('{},{},{},{},{},{},{},{}'.format(k, d, g.num_nodes(), g.num_edges('net_out'),
                                                   g.num_edges('cell_out'), len(ts['topo']),
                                                   len(ts['po_nodes']), len(ts['endpoints'])))
