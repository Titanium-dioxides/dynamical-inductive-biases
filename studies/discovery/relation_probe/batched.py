"""Layer-wise batched evaluation without duplicating the 28-layer prefix for each query."""
from learn import DynamicCache
import torch

class LayerRead(DynamicCache):
    def __init__(self,cases,sites):
        super().__init__()
        self.cases=cases
        self.sites=sites
    def get_seq_length(self,layer_idx=0):
        return self.cases[0][0][0][0].size(2)
    def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
        keys,values=[],[]
        for mem,delta in self.cases:
            k,v=mem[layer_idx]
            if delta is not None:
                z=v.clone()
                z[:,:,self.sites]=(v[:,:,self.sites].float()+delta[:,layer_idx,:,None,:]).to(v.dtype)
                v=z
            keys.append(k)
            values.append(v)
        return (torch.cat([torch.cat(keys).repeat_interleave(2,0),key_states],2),
                torch.cat([torch.cat(values).repeat_interleave(2,0),value_states],2))

def run_batch(net,cases,sites):
    mem=LayerRead([(x[1],x[3]) for x in cases],sites)
    q=torch.cat([x[2] for x in cases])
    logits=net(input_ids=q,past_key_values=mem,use_cache=True,logits_to_keep=1).logits[:,0]
    return logits.chunk(len(cases))
