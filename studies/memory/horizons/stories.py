"""Six independent facts in a shared place vocabulary. No time labels."""
import numpy as np
names=['阿'+s for s in '禾月明清宁星晴舟飞然冬雨枫桐阳音']
verbs=['刚到','正游览','供职于','受雇于','定居于','长住在']
places='临江 北山 白河 长宁 云州 海城 竹溪 西林 南浦 清泉 柳湾 石桥 松原 东岭 平川 玉湖'.split()
words=['<始>']+names+verbs+places+['。']
N,R,O=1,17,23
V=len(words)
B,S,T=3,96,4
P=np.array([.48,.12,.01])
KINDS=['visit','work','home']
AGES=[1536,8192,24576,36864,49152]
SEEDS=list(range(86201,86209))

def corpus(seed,steps):
    rng=np.random.default_rng(88171+seed*385)
    data=np.zeros((steps,B,S,T+1),np.int16)
    for offset in range(0,steps,512):
        n=min(steps-offset,512)*B
        x=data[offset:offset+512].reshape(n,S,T+1)
        ids=rng.random((n,16)).argsort(1)[:,:2]+N
        key=rng.integers(0,6,(n,S))
        topic=key%3
        ix=np.arange(n)
        x[:,:,1]=ids[ix[:,None],key//3]
        x[:,:,2]=R+2*topic+rng.integers(0,2,(n,S))
        x[:,:,4]=V-1
        val=rng.integers(0,16,(n,6))
        shifts=(rng.random((n,S))<P[topic])*rng.integers(1,16,(n,S))
        for j in range(S):
            k=key[:,j]
            val[ix,k]=(val[ix,k]+shifts[:,j])%16
            x[:,j,3]=O+val[ix,k]
    return data
