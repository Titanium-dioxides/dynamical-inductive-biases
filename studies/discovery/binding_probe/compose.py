"""Follow-up on new draws. Intervene only at two changed names and two changed values."""
import argparse
import csv
from pathlib import Path
import torch
from transformers import DynamicCache
from qwen import HERE, TASKS, dataset, load_network


@torch.inference_mode()
def run(net,tok,task,n,varied):
    prefix,query,p,y,sites,meta = dataset(tok,task,n,compose=True,varied=varied)
    cache = net.model(input_ids=prefix.flatten(0,1),use_cache=True).past_key_values
    original = torch.arange(3).expand(n,3)
    def find_words(words):
        matches = (prefix[:,0,None,:]==words[:,:,None])
        assert (matches.sum(-1)==1).all()
        return matches.int().argmax(-1)
    names0 = torch.tensor([[tok.encode(' '+s).ids[0] for s in item[1]] for item in meta])
    namepos = prefix[:,1].gather(1,find_words(names0))
    valpos = prefix[:,2].gather(1,find_words(y))
    name_swap = (namepos[:,:,None]==names0[:,None,:]).int().argmax(-1)
    val_swap = (valpos[:,:,None]==y[:,None,:]).int().argmax(-1)
    assert torch.equal(p,val_swap.gather(1,name_swap))
    reverse = name_swap.gather(1,val_swap)
    assert ((reverse!=p)&(reverse!=original)).all()
    for idx in (1,2):
        assert ((prefix[:,0]!=prefix[:,idx]).sum(1)==2).all()
    def edit(t,channel):
        z = t.unflatten(0,(n,4))
        if mode=='full':
            out = z[:,3]
        else:
            out = z[:,0].clone()
            for donor,gate in enumerate((name_gate,value_gate),1):
                if channel in gate and ('early' not in gate or layer<14) and ('late' not in gate or layer>=14):
                    row,pos = (prefix[:,0]!=prefix[:,donor]).nonzero(as_tuple=True)
                    out[row,:,pos,:] = z[row,donor,:,pos,:]
        return out.repeat_interleave(3,dim=0)
    results = []
    for mode,name_gate,value_gate in [
        ('base','',''),('full','',''),('name_k','k',''),('name_v','v',''),
        ('attr_v','','v'),('attr_k','','k'),('compose','k','v'),('inverted','v','k'),
        ('early_k_late_v','k_early','v_late'),('late_k_early_v','k_late','v_early'),
        ('late_both','k_late','v_late')]:
        state = DynamicCache()
        for layer,(k,v) in enumerate(cache):
            state.update(edit(k,'k'),edit(v,'v'),layer)
        logits = net(input_ids=query.flatten(0,1),past_key_values=state,use_cache=True,
                     logits_to_keep=1).logits[:,0].float().unflatten(0,(n,3))
        top = logits.argmax(-1)
        pred = logits.gather(-1,y[:,None,:].expand(n,3,3)).argmax(-1)
        desired = dict(base=original,name_k=name_swap,name_v=name_swap,
                       attr_v=val_swap,attr_k=val_swap).get(mode,p)
        print(task,mode,'target, all, full-vocab, cycle, reverse',
              int((pred==desired).sum()),int((pred==desired).all(1).sum()),
              int((top==y.gather(1,desired)).sum()),int((pred==p).sum()),int((pred==reverse).sum()),flush=True)
        for i in range(n):
            text,names,attrs=meta[i]
            for j in range(3):
                results.append(dict(task=task,mode=mode,world=i,prefix=text,query=names[j],
                  name_source=attrs[name_swap[i,j]],value_source=attrs[val_swap[i,j]],
                  original=attrs[j],desired=attrs[desired[i,j]],cycle=attrs[p[i,j]],
                  reverse=attrs[reverse[i,j]],choice=attrs[pred[i,j]],top_id=int(top[i,j]),
                  full_hit=int(top[i,j]==y[i,desired[i,j]])))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--path',type=Path,default=Path.home()/'.cache'/'binding_probe'/'Qwen3-0.6B')
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--varied',action='store_true')
    args=parser.parse_args()
    net,tok=load_network(args)
    for task in TASKS:
        rows=run(net,tok,task,36,args.varied)
        stem = 'varied' if args.varied else 'compose'
        with (HERE/f'{stem}_{task}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
