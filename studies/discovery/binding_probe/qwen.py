"""Frozen Qwen3-0.6B, pre-query causal interventions. Uses transformers 4.53.3."""
from pathlib import Path
import argparse
import csv
import hashlib
import random
import itertools
import time
import torch
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM, DynamicCache

HERE = Path(__file__).resolve().parent
FILES = {
    'config.json':'660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
    'tokenizer.json':'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'model.safetensors':'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b',
}
TASKS = {
    'city': ('lives in', 'Paris Rome London Tokyo Berlin Boston Moscow Madrid Chicago Seattle Sydney Beijing Miami Shanghai Denver Dallas'),
    'color': ('likes', 'red blue green yellow white black orange pink purple brown gray gold silver violet'),
}
NAMES = 'Alice Bob Tom Mary John David Anna James Jack Lucy Sam Peter Mike Sarah Jane Paul'.split()


def dataset(tok, task, n, compose=False, varied=False):
    rel, values = TASKS[task]
    rng = random.Random((90261 if varied else 73001 if compose else 4231) + list(TASKS).index(task))
    def ids(x):
        return tok.encode(x,add_special_tokens=False).ids
    def word(x):
        code, = ids(' '+x)
        return code
    prompts,queries,perm,labels,meta = [],[],[],[],[]
    for i in range(n):
        names = rng.sample(NAMES,3)
        attrs = rng.sample(values.split(),3)
        p = list(range(3))
        a,b = sorted({0,1,2}-{i%3})
        p[a],p[b] = b,a
        extra = list(itertools.permutations(['',' now',' at the moment']))[i//6%6] if varied else ['']*3
        def prefix(ns, vs):
            return 'Facts:'+''.join(f' {name}{mid} {rel} {v}.' for name,mid,v in zip(ns,extra,vs))+'\n'
        texts = [prefix(names,attrs),prefix([names[j] for j in p],attrs),
                 prefix(names,[attrs[j] for j in p])]
        if compose:
            u = list(range(3))
            c,e = sorted({0,1,2}-{(i+1+i//3%2)%3})
            u[c],u[e] = e,c
            texts[2] = prefix(names,[attrs[j] for j in u])
            texts.append(prefix([names[j] for j in p],[attrs[j] for j in u]))
            p = [u[j] for j in p]
            assert all(p[k]!=k for k in range(3))
        suffixes = [f'Therefore, {name} {rel}' for name in names]
        for text in texts:
            for q in suffixes:
                assert ids(text+q)==ids(text)+ids(q)
        prompts.append([ids(x) for x in texts])
        queries.append([ids(q) for q in suffixes])
        perm.append(p)
        labels.append(list(map(word,attrs)))
        meta.append((texts[0].strip(),names,attrs))
        loc = {k:[ids(texts[0]).index(word(x)) for x in xs] for k,xs in [('name',names),('attr',attrs)]}
        if i == 0:
            positions = loc
        if not varied:
            assert positions==loc
    positions['before'] = [i-1 for i in positions['attr']]
    return torch.tensor(prompts),torch.tensor(queries),torch.tensor(perm),torch.tensor(labels),positions,meta


def conditions():
    yield 'base',0,'','',range(0)
    for donor in (1,2):
        kind = ['','names','values'][donor]
        yield kind+'_full',donor,'all','kv',range(28)
        for site,channel in [('attr','k'), ('attr','v'), ('name','k'), ('before','k')]:
            yield kind+'_'+site+'_'+channel,donor,site,channel,range(28)
        for j in (0,14):
            channel = 'k' if donor==1 else 'v'
            yield kind+'_half'+str(j//14),donor,'attr',channel,range(j,j+14)


@torch.inference_mode()
def run(net,tok,task,n):
    prefix,query,p,y,sites,meta = dataset(tok,task,n)
    cache = net.model(input_ids=prefix.flatten(0,1),use_cache=True).past_key_values
    assert len(cache)==28
    # For each world, patch once, then duplicate its state for three different queries.
    def patch(t,channel):
        z = t.unflatten(0,(n,3))
        out = z[:,0].clone()
        if layer in layers and channel in channels:
            if site == 'all':
                out = z[:,donor]
            else:
                idx = sites[site]
                out[:,:,idx] = z[:,donor,:,idx,:]
        return out.repeat_interleave(3,dim=0)
    ar = torch.arange(n)[:,None]
    which = torch.arange(3)[None].expand(n,3)
    changed = which!=p
    rows = []
    for mode,donor,site,channels,layers in conditions():
        start = time.time()
        state = DynamicCache()
        for layer, (k,v) in enumerate(cache):
            state.update(patch(k,'k'),patch(v,'v'),layer)
        logits = net(input_ids=query.flatten(0,1),past_key_values=state,
                     use_cache=True,logits_to_keep=1).logits[:,0].float().unflatten(0,(n,3))
        del state
        if mode=='base':
            # Numerical check against uncached inference on one world.
            direct = net(input_ids=torch.cat([prefix[0,0].expand(3,-1),query[0]],1),
                         use_cache=False,logits_to_keep=1).logits[:,0].float()
            print('cache check (max logit error)',float((logits[0]-direct).abs().max()),flush=True)
            assert (logits[0].argmax(-1)==direct.argmax(-1)).all()
        candidates = logits.gather(-1,y[:,None,:].expand(n,3,3))
        choice = candidates.argmax(-1)
        top = logits.argmax(-1)
        margin = candidates[ar,which,p]-candidates[ar,which,which]
        print(task,mode,'swap, unchanged, full-vocab swap, margin, seconds',
              *[round(float(t),3) for t in [(choice[changed]==p[changed]).float().mean(),
              (choice[~changed]==p[~changed]).float().mean(),(top[changed]==y[ar,p][changed]).float().mean(),
              margin[changed].mean(),time.time()-start]],flush=True)
        for i in range(n):
            text,names,attrs=meta[i]
            for j in range(3):
                rows.append(dict(task=task,mode=mode,world=i,prefix=text,query=names[j],
                                 original=attrs[j],desired=attrs[p[i,j]],choice=attrs[choice[i,j]],
                                 top_id=int(top[i,j]),full_hit=int(top[i,j]==y[i,p[i,j]]),
                                 full_original=int(top[i,j]==y[i,j]),margin=float(margin[i,j])))
    return rows


def load_network(args):
    for name,h in FILES.items():
        with (args.path/name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==h,name
    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(str(args.path/'tokenizer.json'))
    net = Qwen3ForCausalLM.from_pretrained(args.path,torch_dtype=torch.bfloat16,
                  attn_implementation='sdpa',local_files_only=True).eval()
    return net,tok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path',type=Path,default=Path.home()/'.cache'/'binding_probe'/'Qwen3-0.6B')
    parser.add_argument('--n',type=int,default=24)
    parser.add_argument('--threads',type=int,default=6)
    args = parser.parse_args()
    net,tok = load_network(args)
    for task in TASKS:
        rows = run(net,tok,task,args.n)
        with (HERE/f'{task}_{args.n}.csv').open('w',newline='',encoding='utf8') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
