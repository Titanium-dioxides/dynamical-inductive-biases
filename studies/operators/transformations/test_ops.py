"""Held-out scoring via per-event updates. No gradients and no supplied past answers."""
from ops import *
LENGTHS=(16,32,64,128,256,512,1024)
SAMPLES=384
device='cuda' if torch.cuda.is_available() else 'cpu'
def loadnet(age):
    p=initialize(device)
    initial=front(p,base_tokens(device))[-1].detach()
    if age:
        with np.load(root/f'net_{age}.npz') as f:
            for i,v in enumerate(p):v.copy_(torch.tensor(f[f'w{i}'],device=device))
            assert torch.equal(initial,torch.as_tensor(f['initial'],device=device))
    return p,initial
def scenes():
    data=[]
    for seed in SEEDS:
        gen=np.random.default_rng(193400+seed)
        first=gen.integers(0,3,(SAMPLES,max(LENGTHS)),dtype=np.int8)
        second=gen.integers(0,3,(SAMPLES,max(LENGTHS)),dtype=np.int8)
        second[:,:2]=[0,1]
        other=second.copy();other[:,:2]=[1,0]
        data.append(np.concatenate([first,second,other]))
    return np.stack(data)
def apply(A,b,z,xi):
    m=lookup(A,xi)
    return (m@z.unsqueeze(-1)).squeeze(-1)+lookup(b,xi)
def timeseries(A,b,x):
    z=init_state(A)[:,None].expand(M,x.size(1),-1,-1)
    for i in range(x.size(-1)):
        z=apply(A,b,z,x[:,:,i])
        if i+1 in LENGTHS:yield i+1,z
def checkpoint(p,ev,initial,x):
    # Check parallel forward at each of 32 prefixes by an independent online replay.
    h,a,v,g=front(p,ev)
    A,b=table(getg(g,initial))
    seq=x[:,:3,:N]
    score,ref,_=predict(p,ev,initial,seq)
    seqstate=init_state(A)[:,None].expand(M,3,-1,-1)
    cols=[]
    for t in range(N):
        seqstate=apply(A,b,seqstate,seq[:,:,t])
        cols.append(seqstate)
    online=torch.stack(cols,2).reshape_as(ref)
    err=float((online-ref).abs().max())
    assert err<2e-5
    assert torch.equal(online.view(M,3,N,P,2)[1::C],ref.view(M,3,N,P,2)[1::C])
    return err
@torch.no_grad()
def evaluate(age):
    p,initial=loadnet(age)
    ev=base_tokens(device)
    seq=scenes()
    x=torch.as_tensor(np.repeat(seq,C,0),device=device,dtype=torch.long)
    label=truths(seq)[:,:,[d-1 for d in LENGTHS]].transpose(0,2,1,3)
    assert (label[:,:,SAMPLES:2*SAMPLES,:3]==label[:,:,2*SAMPLES:,:3]).all()
    assert (label[:,:,SAMPLES:2*SAMPLES,3]!=label[:,:,2*SAMPLES:,3]).all()
    err=checkpoint(p,ev,initial,x)
    h,a,v,raw=front(p,ev)
    g=getg(raw,initial)
    out=dict(target=label.astype(np.int8),gates=g.cpu().numpy().astype(np.int8),initial=initial.cpu().numpy().astype(np.int8),
             lengths=LENGTHS,err=err)
    for mode in (['base','perp','rewind'] if age==STEPS else ['base']):
        A,b=table(initial if mode=='rewind' else g,perp=mode=='perp')
        A1=A[:,1]@A[:,0]
        A2=A[:,0]@A[:,1]
        out['noncommute_'+mode]=(A1!=A2).any((-1,-2)).float().mean(1).cpu().numpy()
        predictions=[];saturation=[];state_delta=[];amp=[]
        for d,z in timeseries(A,b,x):
            pred=decisions(read(p,h,a,v,z))
            assert torch.isfinite(z).all()
            delta=(z[:,SAMPLES:2*SAMPLES]-z[:,2*SAMPLES:]).abs().amax((1,2,3))
            if RULES[0]=='ema':assert not delta.view(-1,C)[:,1:4].any()
            else:assert not delta.view(-1,C)[:,1].any()
            if mode=='perp':assert not delta.view(-1,C)[:,1:].any()
            predictions.append(pred.cpu().numpy().astype(np.int8))
            state_delta.append(delta.cpu().numpy())
            saturation.append((z[:,:SAMPLES].abs()>1).float().mean((1,2,3)).cpu().numpy())
            amp.append(z[:,:SAMPLES].abs().amax((1,2,3)).cpu().numpy())
        out[mode]=np.stack(predictions,1)
        out['delta_'+mode]=np.stack(state_delta,1)
        out['sat_'+mode]=np.stack(saturation,1)
        out['max_'+mode]=np.stack(amp,1)
    if age==STEPS:
        assert np.array_equal(out['base'][5::C],out['rewind'][5::C])
        idx=3 if RULES[0]=='ema' else 1
        assert np.array_equal(out['base'][idx::C],out['perp'][idx::C])
    np.savez_compressed(root/f'eval_{age}.npz',**out)
    hit=(out['base']==label.repeat(C,axis=0)).reshape(len(SEEDS),C,len(LENGTHS),3,SAMPLES,4)
    print(age,err,'random256',hit[:,:,4,0].mean((0,2)).round(3),'joint order',hit[:,:,4,1:,:,-1].all(2).mean((0,2)).round(3),flush=True)
if __name__=='__main__':
    if 'mixed' in sys.argv:
        import mixed
        mixed.setup()
        root=mixed.ops.root
        RULES=mixed.MIX
        table=mixed.mixed_table
        STEPS=mixed.ops.STEPS
    for age in ([0,512,STEPS] if STEPS==1536 else [0,512,2048,STEPS]):
        while age and not (root/f'net_{age}.npz').exists():time.sleep(3)
        evaluate(age)
    print('complete',flush=True)
