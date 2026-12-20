from repeat import *
def measure(seed,tag):
    select(tag if tag!='plain' else 'zero')
    torch.manual_seed(seed)
    data=torch.tensor(reordered(seed,'local')[0],device='cuda',dtype=torch.long)
    m=Net().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,betas=(.9,.95),weight_decay=.01,capturable=True,fused=True)
    rule=None if tag=='plain' else train.PathInertia([(b.up.weight,b.down.weight) for b in m.blocks],tag,.35)
    b=data[0].clone();active=torch.ones((),device='cuda')
    g,_=capture(lambda:train.stepper(m,b,opt,rule,active))
    for i in range(64):
        b.copy_(data[i]);g.replay()
    tic=clock()
    for i in range(W,W+N):
        b.copy_(data[i]);g.replay()
    return clock()-tic
if __name__=='__main__':
    rows=[]
    for s in range(80501,80507):
        tags=['plain','multi','agree','velocity']
        random.Random(s+91).shuffle(tags)
        for t in tags:
            sec=measure(s,t)
            rows.append(dict(seed=s,tag=t,seconds=sec))
            print(s,t,sec,flush=True);clean()
    write('timing.json',rows)
