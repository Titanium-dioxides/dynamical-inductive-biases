"""Paired COGS benchmark. Original and replacement modules share identical parameters at init."""
from pathlib import Path
import csv
import sys
import time
import numpy as np
import torch
from block import AdaptiveTransformerBlock, UpdateController

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'gradient_org'))
from student import m, pack, ce, evaluate
torch.set_num_threads(3)
MODES = ['base', 'always', 'delayed', 'adaptive']


def convert(net):
    for decoder, layers in [(False, net.enc), (True, net.dec)]:
        for i, old in enumerate(layers):
            new = AdaptiveTransformerBlock(m.D, m.H, m.FF, decoder)
            new.load_state_dict(old.state_dict())
            layers[i] = new.train(old.training)
    return net


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=.0025, betas=(.9, .98),
                             weight_decay=.01, foreach=True)


def save(name, rows):
    if rows:
        with (ROOT / (name + '.csv')).open('w', newline='') as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def run(seed, mode, batches, dev, gen):
    torch.manual_seed(seed)
    net = m.Model().eval()
    probe = batches[0][:2]
    with torch.no_grad():
        before = net(*probe)
        if mode != 'base':
            convert(net)
        assert torch.equal(before, net(*probe))
    ctrl = None if mode == 'base' else UpdateController(net, mode)
    opt = optimizer(net)
    curve, gates = [], []
    elapsed = 0.
    for step in range(len(batches) + 1):
        if step:
            x, ins, y = batches[step - 1]
            t = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            ce(net(x, ins), y).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if ctrl is None:
                opt.step()
            else:
                ctrl.step(opt)
            elapsed += time.perf_counter() - t
            if ctrl is not None and step % 8 == 0 and step < len(batches):
                for bank in ctrl.banks:
                    gates.append(dict(seed=seed, mode=mode, start=step+1,
                        block='attention' if bank.edge.shape[1] == m.D else 'ff',
                        n=bank.edge.shape[0], active=int(bank.enabled.sum()),
                        score=float(bank.score.mean()),
                        fraction=float((bank.edge != torch.arange(bank.edge.size(1))).float().mean())))
        if step % 16 == 0:
            d, dt, de = evaluate(net, dev)
            g, gt, ge = evaluate(net, gen)
            curve.append(dict(seed=seed, mode=mode, step=step, dev=d, gen=g,
                              dev_tok=dt, gen_tok=gt, dev_exact=de, gen_exact=ge,
                              seconds=elapsed))
    return curve, gates


def main():
    rng = np.random.default_rng(632181)
    dev, gen = pack('dev', rng, 192), pack('gen', rng, 192)
    optimizer(m.Model())
    curves, gates = [], []
    for seed in range(6301, 6309):
        data = pack('train', np.random.default_rng(seed + 780), 3072)
        batches = list(zip(*(z.split(16) for z in data)))
        for mode in np.random.default_rng(seed+8822).permutation(MODES):
            c, g = run(seed, mode, batches, dev, gen)
            print(seed, mode, round(c[-1]['gen'], 5), round(c[-1]['seconds'], 2), flush=True)
            curves += c
            gates += g
            save('curves', curves)
            save('gates', gates)


if __name__ == '__main__':
    main()
