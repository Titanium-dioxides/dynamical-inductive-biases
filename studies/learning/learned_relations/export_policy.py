"""Export only relation parameters, without model weights, moments or history."""
import torch
from pathlib import Path
from transfer import Frozen
from run import m,convert
ROOT=Path(__file__).resolve().parent

if __name__=='__main__':
    donor=torch.load(ROOT/'example.pt',weights_only=True,map_location='cpu')['controller']['controller']
    coefficients={k:v.clone() for k,v in donor.items() if k.endswith(('.matrix','.offsets'))}
    assert sum(t.numel() for t in coefficients.values())==7808
    torch.save(coefficients,ROOT/'policy.pt')
    state=torch.load(ROOT/'policy.pt',weights_only=True,map_location='cpu')
    model=convert(m.Model().eval())
    restored=Frozen(model,state)
    assert set(state)==set(dict(restored.named_parameters()))
    assert all(torch.equal(p,donor[k]) for k,p in restored.named_parameters())
    assert all(b.count_nonzero()==0 for b in restored.buffers())
    print('PASS 7808 frozen coefficients, empty history, no transferred model weights.')
