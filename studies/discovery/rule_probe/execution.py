"""Restore selected query activations to unmodified outputs during blind transfer."""
from blind import *

def hooks(net,data,record=False,kind='attn',layers=(),site=-1):
    def attach(handles):
        for i,block in enumerate(net.model.layers):
            if not record and i not in layers:continue
            for target,module in [('mlp',block.mlp),('attn',block.self_attn)]:
                if not record and target!=kind:continue
                def hook(_,args,out,key=(i,target)):
                    z=out[0] if isinstance(out,tuple) else out
                    if record:
                        data[key]=z.clone()
                        return
                    h=z.clone()
                    h[:,site]=data[key][:,site]
                    return (h,)+out[1:] if isinstance(out,tuple) else h
                handles.append(module.register_forward_hook(hook))
    return attach

@torch.inference_mode()
def main(net,t):
    p=torch.load(ROOT/'projector.pt',weights_only=True)
    res=[]
    for rev in (False,True):
        test,src,old=build(net,t,rev)
        d=1.5*transfer(src,old,p)
        clean={}
        test.run('base',attach=hooks(net,clean,record=True))
        test.run('blind',mutate=broadcast(d))
        def restore(label,kind,layers,site=-1):
            test.run(label,mutate=broadcast(d),attach=hooks(net,clean,kind=kind,layers=layers,site=site))
        restore('attn_mid_end','attn',range(16,20))
        restore('attn_mid_others','attn',range(16,20),slice(0,-1))
        restore('attn_mid_all','attn',range(16,20),slice(None))
        restore('attn_18','attn',[18])
        restore('mlp_mid_end','mlp',range(16,20))
        restore('attn_late_end','attn',range(20,28))
        restore('mlp_late_end','mlp',range(20,28))
        restore('mlp_late_others','mlp',range(20,28),slice(0,-1))
        # Restoring all attention updates should recover the clean result exactly.
        restore('attn_all','attn',range(28),slice(None))
        for row in test.rows:row['donor']='high' if rev else 'low'
        res.extend(test.rows)
        save('execution',res)

if __name__=='__main__':
    main(*load())
