"""Apply a frozen writer to pairs of prompts in the saved evaluation data."""
import argparse
from learn import ROOT, load, prep, writer, predict, queries, render
import json
import torch

@torch.inference_mode()
def main(task,rep,index):
    net,t=load()
    torch.set_num_threads(4)
    g=torch.load(ROOT/'gates.pt',map_location='cpu',weights_only=True)
    data=json.loads((ROOT/f'{task}_{rep}.json').read_text())
    row=data[index]
    # Remove everything except the six examples before extraction.
    texts={k:row[k] for k in ('a','b')}
    a,b,sites,feat,_=prep(net,t,[texts],('Item','Case'))
    delta=writer(feat,g)
    assert torch.count_nonzero(writer(torch.zeros_like(feat),g))==0
    for key,tag in [('a','Item'),('b','Case')]:
        print(''.join(render(texts[key],tag)))
    for x,y,z in row['queries']:
        def run(tag,mem,edit=None):
            q=queries(t,[x],tag)
            v=predict(net,mem,sites,q,edit)
            if edit is None:
                pre=''.join(render(texts['a' if tag=='Item' else 'b'],tag))
                full=torch.cat([torch.tensor([t.encode(pre).ids]),q],1)
                direct=net(input_ids=full,logits_to_keep=1,use_cache=False).logits[:,0]
                print('max cache logit diff',float((direct.float()-v).abs().max()))
                assert direct.argmax(1).item()==v.argmax(1).item()
            return t.decode([int(v.argmax(1))]).strip()
        print('query',x,'source',run('Item',a),'recipient',run('Case',b),
              'edited',run('Case',b,delta),'target',y,'original',z)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',default='equalmin')
    p.add_argument('--rep',default=0,type=int)
    p.add_argument('--index',default=6,type=int)
    a=p.parse_args()
    main(a.task,a.rep,a.index)
