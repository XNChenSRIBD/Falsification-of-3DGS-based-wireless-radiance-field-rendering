import json
from pathlib import Path

import torch

p = Path("/home/xnchen/projects/sionna_c1_tx2000_grid200_norm100_benchmark/results/wrfgsplus/k0200/chkpnt30000.pth")
obj = torch.load(p, map_location="cpu")
out = {"type": type(obj).__name__}
try:
    out["len"] = len(obj)
except TypeError:
    out["len"] = None
items = []
if isinstance(obj, tuple):
    for i, x in enumerate(obj):
        item = {"index": i, "type": type(x).__name__}
        if isinstance(x, (list, tuple)):
            item["len"] = len(x)
            item["subtypes"] = [type(y).__name__ for y in x[:10]]
        elif isinstance(x, dict):
            item["keys"] = list(x.keys())[:30]
        items.append(item)
out["items"] = items
print(json.dumps(out, indent=2))
