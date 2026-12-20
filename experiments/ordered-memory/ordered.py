"""Ordered per-lane synthetic documents. No sorting, skipping or packing across stories."""
import numpy as np
from stories import B, T, N, R, O, V, P

def documents(seed,count,length,lanes=B):
    """Raw chronological generator, same six changing facts as stories.corpus."""
    rng=np.random.default_rng(seed)
    n=count*lanes
    person=rng.random((n,16)).argsort(1)[:,:2]+N
    values=rng.integers(16,size=(n,6))
    key=rng.integers(6,size=(n,length))
    rel=key%3
    moves=(rng.random((n,length))<P[rel])*rng.integers(1,16,size=(n,length))
    x=np.zeros((n,length,T+1),np.int16)
    row=np.arange(n)
    x[:,:,1]=person[row[:,None],key//3]
    x[:,:,2]=R+2*rel+rng.integers(2,size=(n,length))
    x[:,:,4]=V-1
    for j in range(length):
        k=key[:,j]
        values[row,k]=(values[row,k]+moves[:,j])%16
        x[:,j,3]=O+values[row,k]
    return x.reshape(count,lanes,length,T+1)

def ordered_batches(source,width,drop,seed):
    """[round,lane,sentence,token] -> identical text for every arm, distinct keep masks.
    Each round begins new documents. Refuse lossy truncation of partial batches.
    """
    rounds,lanes,length,tokens=source.shape
    if width<1 or length%width:raise ValueError('documents must contain whole chunks')
    probs=np.asarray(drop,float)
    if probs.ndim!=1 or not np.all((0<=probs)&(probs<=1)):raise ValueError('drop probability')
    chunks=length//width
    text=source.reshape(rounds,lanes,chunks,width,tokens).transpose(0,2,1,3,4)
    text=text.reshape(rounds*chunks,lanes,width,tokens)
    u=np.random.default_rng(seed).random((len(text),1,lanes))
    keep=u>=probs[None,:,None]
    keep[::chunks]=False
    return text,keep
