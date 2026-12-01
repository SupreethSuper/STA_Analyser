"""Single place that decides which device the model and graphs live on.

The upstream code hardcoded `.cuda()` everywhere.  DGL has no CUDA build for
every GPU (notably none for sm_120 / RTX 50-series), so on such machines the
graphs have to stay on the CPU -- but the code should still use a GPU when a
working CUDA DGL is present.  Override explicitly with

    TIMINGPREDICT_DEVICE=cpu   (or cuda)
"""
import os

import torch

_want = os.environ.get('TIMINGPREDICT_DEVICE')
if _want:
    DEV = torch.device(_want)
else:
    DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sync():
    """torch.cuda.synchronize(), but a no-op off the GPU (for honest timings)."""
    if DEV.type == 'cuda':
        torch.cuda.synchronize()
