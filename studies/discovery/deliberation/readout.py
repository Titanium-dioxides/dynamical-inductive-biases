import os,sys,json,time,hashlib,math
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
from tasks import bank
M='./models/Qwen3-4B'
budgets=[0,32,64,128,256,384]
dev='cuda'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pos(mask,n):return (mask.cumsum(-1)-1).clamp_min(0)[:,-n:]
def load():
    tok=AutoTokenizer.from_pretrained(M,local_files_only=True,padding_side='left')
    m=AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').eval().cuda()
    return m,tok
@torch.inference_mode()
def batch(m,tok,rows):
    n=len(rows)
    text=[tok.apply_chat_template([dict(role='user',content=r['text'])],tokenize=False,add_generation_prompt=True)+'<think>\n' for r in rows]
    x=tok(text,padding=True,add_special_tokens=False,return_tensors='pt').to(dev)
    mask=x.attention_mask
    length=mask.sum(1)
    stop=torch.full_like(length,budgets[-1]+1)
    cache=DynamicCache(config=m.config)
    def forward(ids,mask,collect=False):
        return m.model(input_ids=ids,attention_mask=mask,position_ids=pos(mask,ids.shape[1]),past_key_values=cache,use_cache=True,output_hidden_states=collect)
    letters=torch.tensor([[32,33,34,35],[362,425,356,422]],device=dev)
    suffix=torch.tensor([[198,151668,271,16141,25]],device=dev).expand(n,-1)
    def answer():
        w=mask.shape[1]
        am=torch.cat([mask,torch.ones_like(suffix)],1)
        h=forward(suffix,am).last_hidden_state[:,-1]
        cache.crop(-suffix.shape[1])
        assert cache.get_seq_length()==w
        logits=m.lm_head(h).float()
        return torch.logsumexp(logits[:,letters],dim=1)-torch.logsumexp(logits,dim=-1,keepdim=True)
    result=[];states=[];records=[]
    ids=x.input_ids
    for t in range(budgets[-1]+1):
        o=forward(ids,mask,t in budgets)
        logits=m.lm_head(o.last_hidden_state[:,-1]).float()
        pred=logits.argmax(-1)
        lp=logits.log_softmax(-1)
        records.append(torch.stack([lp[:,151668],-(lp*lp.exp()).sum(-1),lp.max(-1).values],-1))
        if t in budgets:
            states.append(torch.stack([o.hidden_states[j][:,-1] for j in [9,18,27,36]],1).half())
            result.append(answer())
        del o
        if t==budgets[-1]:break
        closed=(pred==151668)|(pred==151645)|(pred==151643)
        stop=torch.where(closed & (stop>t),t,stop)
        live=(stop>t).long()[:,None]
        ids=pred[:,None]
        mask=torch.cat([mask,live],1)
    a=torch.stack(result,1)
    for j,t in enumerate(budgets[1:],1):
        a[:,j]=torch.where((stop<=budgets[j-1])[:,None],a[:,j-1],a[:,j])
    cpu=lambda x:x.float().cpu().numpy()
    return dict(logp=cpu(a),stop=stop.cpu().numpy(),features=cpu(torch.stack(records,1)),states=torch.stack(states,1).cpu().numpy(),length=length.cpu().numpy())
def main(split,n,bsize,worker,total):
    torch.manual_seed(61355)
    rows=bank(split,n)
    m,tok=load()
    print('ready',split,n,bsize,worker,flush=True)
    start=time.perf_counter()
    for j in range(worker,n//bsize,total):
        p=f'run_{split}_{j}.npz'
        if Path(p).exists():continue
        a=rows[j*bsize:(j+1)*bsize]
        z=batch(m,tok,a)
        np.savez_compressed(p,**z,rows=json.dumps(a),code=sha('readout.py'),tasks=sha('tasks.py'),budgets=budgets)
        print('saved',j,'seconds',round(time.perf_counter()-start,1),'GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
    print('complete',worker)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
