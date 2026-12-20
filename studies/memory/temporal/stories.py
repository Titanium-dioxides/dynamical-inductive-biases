"""One causal LM document is a short sequence of independent utterances."""
import numpy as np
names=['阿'+a for a in '禾月明清宁星晴舟飞然冬雨枫桐阳音']
things='青玉 红叶 金钟 银杏 白鹤 黑石 蓝鲸 竹笛 木剑 铜铃 纸鸢 紫藤 云雀 绿松 雪花 琥珀'.split()
forms=['只见','后来，','这时，','转身后，']
verbs=['拿着','手里是','带着','手上有']
words=['<始>']+forms+names+verbs+things+['。']
V=len(words)
FORM,N,R,O=map(words.index,[forms[0],names[0],verbs[0],things[0]])
K=16
T=5
S=12
B=24

def corpus(seed,steps):
    rng=np.random.default_rng(seed*37511+31)
    # Four actors in each short scene. No supervision except the next word.
    data=np.empty((steps,B,S,6),np.int16)
    for i in range(0,steps,100):
        b=min(100,steps-i)*B
        people=rng.random((b,K)).argsort(1)[:,:4]+N
        props=rng.integers(O,O+K,(b,4))
        actor=rng.integers(4,size=(b,S))
        idx=np.arange(b)
        w=data[i:i+100].reshape(b,S,6)
        w[:,:,0]=0;w[:,:,1]=rng.integers(FORM,FORM+4,(b,S))
        w[:,:,2]=people[idx[:,None],actor]
        w[:,:,3]=rng.integers(R,R+4,(b,S));w[:,:,5]=V-1
        for t in range(S):
            who=actor[:,t]
            change=rng.random(b)<.12
            props[idx[change],who[change]]=rng.integers(O,O+K,change.sum())
            w[:,t,4]=props[idx,who]
    return data

def paired(seed,b=256,length=32):
    # Each test sequence queried for both actors on independent state copies.
    rng=np.random.default_rng(235751+seed*1171)
    people=rng.random((b,K)).argsort(1)+N
    vals=rng.random((b,K)).argsort(1)+O
    actors=people[:,:2];objects=vals[:,:2]
    ix=np.arange(b)
    query=np.stack([np.zeros_like(actors),rng.integers(FORM,FORM+4,actors.shape),actors,rng.integers(R,R+4,actors.shape)],-1)
    a=np.tile(np.array([0,1,0,1]),(b,1))
    v=np.tile(np.array([0,1,1,0]),(b,1))
    base=np.zeros((b,4,T),int)
    base[:,:,1]=rng.integers(FORM,FORM+4,(b,1))
    base[:,:,2]=actors[ix[:,None],a]
    base[:,:,3]=R+(query[ix[:,None],a,3]-R+1)%4
    both=np.stack([base.copy(),base.copy()])
    for j in range(2):
        both[j,:,:,4]=objects[ix[:,None],v^j]
    # The same full sentences occur once per world, including identical surface forms.
    assert np.array_equal(both[0][:,[2,3,0,1]],both[1])
    y=both[:,:,-2:,4].copy()
    assert np.array_equal(y[0],y[1,:,::-1]) and (y[0]!=y[1]).all()
    gap=np.empty((b,length,T),int)
    gap[:,:,0]=0;gap[:,:,1]=rng.integers(FORM,FORM+4,(b,length))
    gap[:,:,2]=people[ix[:,None],rng.integers(2,K,(b,length))]
    gap[:,:,3]=rng.integers(R,R+4,(b,length))
    gap[:,:,4]=vals[ix[:,None],rng.integers(2,K,(b,length))]
    assert ((gap[:,:,2,None]!=actors[:,None,:]) & (gap[:,:,4,None]!=objects[:,None,:])).all()
    # One appearance per actor. The item sequence is identical for both histories.
    single=both[:,:,-2:].copy()
    single[1]=single[1,:,::-1].copy()
    assert np.array_equal(single[0,:,:,4],single[1,:,:,4])
    return both,single,gap,query,y
if __name__=='__main__':
    a,s,g,q,y=paired(85000)
    for v in a:
        print([''.join(words[i] for i in w[1:]) for w in v[0]])
    print([''.join(words[i] for i in w[1:]) for w in q[0]])
