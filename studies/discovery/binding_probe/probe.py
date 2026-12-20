"""Interchange source name activations in frozen COGS models. Python 3.12, torch 2.6."""
from pathlib import Path
import sys
import io
import csv
import tarfile
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'fld_atg' / 'cogs1'
sys.path.insert(0, str(ROOT))
import model
model.DATA = ROOT / 'COGS-main' / 'data'
torch.set_num_threads(4)


def examples(split):
    result = []
    for x, y, group in model.rows(split):
        t = x.split()
        if len(t) != 4 or not (t[0].istitle() and t[2].istitle()) or t[0] == t[2]:
            continue
        if '. agent' not in y or '. theme' not in y:
            continue
        v = model.vocab()
        ys = model.target(y)
        assert ys[8] == t[0] and ys[19] == t[2] and len(ys) == 21
        result.append(([v[w] for w in t], [model.BOS]+[v.get(w,model.UNK) for w in ys[:19]]))
    return tuple(torch.tensor(a) for a in zip(*result))


def make_set():
    # Donors use the same verb, two different names, drawn from common training names.
    from collections import Counter
    names = examples('train')[0][:, [0, 2]].flatten().tolist()
    pool = [k for k, n in Counter(names).most_common(32)]
    rng = np.random.default_rng(700)
    sets = {}
    for split in ('test','gen'):
        x,y = examples(split)
        d = x.clone()
        for i, row in enumerate(x.tolist()):
            d[i,[0,2]] = torch.tensor(rng.choice([k for k in pool if k not in row],2,replace=False))
        sets[split] = (x,y,d)
    return sets


@torch.inference_mode()
def probe(net, x, y, d):
    # Both predictions are made with the ORIGINAL correct prefix, even after patching.
    # Only compute vocab logits at the two name positions.
    m, mask = net.encode(x)
    source, _ = net.encode(d)
    def read():
        h = net.embed(y)
        for layer in net.dec:
            h = layer(h, mask, m)
        logits = model.F.linear(net.dout(h[:,[8,19]]),net.emb.weight)
        return logits.argmax(-1)
    clean = read()
    target = x[:,[0,2]]
    assert torch.equal(clean, net(x,y)[:,[8,19]].argmax(-1))
    rows = []
    for j in (0,1):
        for mode, layers in [('k', (0,1)), ('v', (0,1)), ('v_cross', (0,1)),
                             ('v_first', (0,)), ('v_last', (1,)), ('kv', (0,1))]:
            src = 2*(1-j) if mode == 'v_cross' else 2*j
            handles = []
            for idx in layers:
                for kind in ('kv' if mode == 'kv' else mode[0]):
                    proj = getattr(net.dec[idx].mem, kind)
                    data = proj(source)[:,src]
                    def patch(_, args, out, data=data):
                        out[:,2*j] = data
                        return out
                    handles.append(proj.register_forward_hook(patch))
            try:
                pred = read()
            finally:
                for handle in handles:
                    handle.remove()
            hit = pred[:,j] == d[:,src]
            keep = pred[:,1-j] == target[:,1-j]
            rows.append(dict(role=('agent','theme')[j], mode=mode, n=len(x),
                             clean=int((clean[:,j]==target[:,j]).sum()),
                             clean_pair=int((clean==target).all(1).sum()),
                             original=int((pred[:,j]==target[:,j]).sum()),
                             donor=int(hit.sum()), other=int(keep.sum()), joint=int((hit & keep).sum())))
    return rows


def main():
    sets = make_set()
    net = model.Model().eval()
    results = []
    with tarfile.open(ROOT/'trajectory_weights.tar.gz','r|gz') as files:
        for entry in files:
            if not entry.name.endswith(('/step3000.pt','/step6000.pt')):
                continue
            seed = int(entry.name.split('/')[-2])
            step = int(entry.name[-7:-3])
            state = torch.load(io.BytesIO(files.extractfile(entry).read()),map_location='cpu',weights_only=True)
            net.load_state_dict(state)
            for split, data in sets.items():
                for row in probe(net,*data):
                    results.append(dict(seed=seed,step=step,split=split,**row))
            print(seed,step,flush=True)
    assert len(results)==16*2*2*2*6
    with (HERE/'probe.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()
