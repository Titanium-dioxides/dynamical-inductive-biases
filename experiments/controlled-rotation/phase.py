"""A small feedback path from the top prefix to layer four. No second optimizer."""
import math
from base import torch, F, block, H, D, L, RATES
from dynamic import contrast, GAIN

ARMS=('ema','fixed','accumulate','relative','cosine','both')
K=6
SLOT=slice(H//2,H//2+2*K)
def proposal(p,l,h,a,v):
    # Ordinary upper blocks with the same weights, no trace read, no future token.
    m,n,t,d=h.shape
    h=h+torch.bmm(a.flatten(1,2),v).reshape_as(h)
    for j in range(l+1,L):
        h,a,v=block(p,j,h)
        h=h+torch.bmm(a.flatten(1,2),v).reshape_as(h)
    with torch.autocast('cuda',enabled=False):
        h=F.layer_norm(h.float(),(D,)).flatten(1,2)
        ctl=p[-1]
        return math.pi*torch.tanh(torch.bmm(h,ctl[:,:D])+ctl[:,D:])

def rotate(q,phi):
    x,y=q.unbind(-1)
    c=phi.cos()
    s=phi.sin()
    return torch.stack((x*c-y*s,x*s+y*c),-1)

def layout(dev):
    # First three pairs use one scalar and last three another only for the joint arm.
    select=torch.zeros(len(ARMS),1,1,1,K,device=dev)
    select[-1,:,:,:,3:]=1.
    acc=torch.zeros_like(select)
    acc[1:3]=1.
    acc[-1,:,:,:,:3]=1.
    freq=torch.arange(1,K+1,device=dev,dtype=torch.float32).expand(len(ARMS),K).clone()
    freq[-1,3:]=freq[-1,:3].clone()
    return select,acc,freq[:,None,None,None,:]

def sparse(q,old,theta,weights,mode,config,aux):
    # theta [model, batch, sentence, token, controller]. Token 2 is the verb, before the location.
    sel,acc,freq=config
    m,b,s,_=q.shape
    u=theta[...,0:1]*(1-sel)+theta[...,1:2]*sel
    u=torch.cat([torch.zeros_like(u[:1]),torch.full_like(u[1:2],math.pi/8),u[2:]],0)
    if mode=='off':u=u*0
    if mode=='roll':u=u.roll(1,1)
    delta=u*freq
    step=delta[:,:,:,2]
    cum=step.cumsum(2)
    prefix=torch.cat([torch.zeros_like(cum[:,:,:1]),cum[:,:,:-1]],2)
    # Accumulating arms carry the physical post-state. Relative arms carry it in a common frame.
    read=delta+acc*prefix.unsqueeze(3)
    if mode=='query_roll':
        read=read.clone()
        read[:,:,-1,2]=delta[:,:,-1,2].reshape(m,b//4,4,K).roll(-1,2).reshape(m,b,K)+acc.squeeze(2).squeeze(2)*prefix[:,:,-1]
    phase=step+acc.squeeze(3)*prefix
    incoming=q.reshape(m,b,s,K,2)
    writes=rotate(incoming,-phase)
    # Same angle budget for a nonrotating cosine control.
    writes=torch.cat([writes[:4],incoming[4:5]*phase[4:5].cos().unsqueeze(-1),writes[5:]],0)
    base,decay=weights
    common=base[2]@writes.flatten(-2)+old.unsqueeze(2)*decay[2,:,None]
    before=common[:,:,:s].reshape(m,b,s,1,K,2)
    aligned=rotate(before,read)
    aligned=torch.cat([aligned[:4],before[4:5]*read[4:5].cos().unsqueeze(-1),aligned[5:]],0)
    end=rotate(common[:,:,-1].view(m,b,K,2),cum[:,:,-1]*acc[:,0,0]).flatten(-2)
    if aux is not None:
        aux['angles']=u[:,:,:,2].detach()
        post=rotate(common[:,:,1:].reshape(m,b,s,K,2),phase)
        post[4]=common[4,:,1:].reshape(b,s,K,2)*phase[4].cos().unsqueeze(-1)
        aux['post']=post.flatten(-2).detach()
    return aligned.flatten(-2),end

def feedback(p,l,h,a,v,q,z,old,w,k,mode,aux):
    m,b,s,_=q.shape
    t=h.size(2)
    theta=proposal(p,l,h,a,v).reshape(m,b,s,t,2)
    with torch.autocast('cuda',enabled=False):
        aligned,end=sparse(q[:,:,:,SLOT],old[:,:,2,SLOT],theta,k[:2],mode,k[2],aux)
        fac=(w[:,l,None,:,None,None]*z[:,:,:,:s]).sum(2)
        fac=fac.reshape(m,b*s,1,H).expand(-1,-1,t,-1).clone()
        ordinary=z[:,:,2,:s,SLOT].unsqueeze(3)
        fac[:,:,:,SLOT]+=((aligned-ordinary)*w[:,l,2,None,None,None,None]).reshape(m,b*s,t,2*K)
        unary,edge=fac.clamp(-1,1).chunk(2,-1)
        g=(GAIN/2)*(unary+contrast(a).roll(1,-1)*edge)
        gated=a*(1+torch.stack((g,-g),-1).flatten(-2))
        last=z[:,:,:,-1].detach().clone()
        last[:,:,2,SLOT]=end.detach()
    return h+torch.bmm(gated.flatten(1,2),v).reshape_as(h),last

