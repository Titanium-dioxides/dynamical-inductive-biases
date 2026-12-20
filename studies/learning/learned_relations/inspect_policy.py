"""Inspect the donor policy. Responses multiply the four normalized history kernels."""
import torch
from run import ROOT,save,m,convert
from controller import LearnedRelations


def inspect_policy():
    ckpt=torch.load(ROOT/'example.pt',map_location='cpu',weights_only=True)
    net=convert(m.Model().eval())
    names={id(mod):name for name,mod in net.named_modules()}
    ctrl=LearnedRelations(net)
    ctrl.restore(ckpt['controller'])
    records=[]
    keys=['wide_positive','wide_negative','sharp_positive','sharp_negative']
    for bank in ctrl.banks:
        values=(bank.matrix+bank.offsets).tanh().detach().mean(dim=2).squeeze(-1)
        print('channels',bank.offsets.shape[2],'mean responses',values.mean(0).tolist())
        for p,x in zip(bank.layers,values):
            records.append(dict(module=names[id(p)],**dict(zip(keys,x.tolist()))))
    save('donor_coefficients',records)


if __name__=='__main__':
    inspect_policy()
