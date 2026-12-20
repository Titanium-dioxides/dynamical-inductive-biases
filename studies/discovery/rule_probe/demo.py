"""Example: py demo.py --source 23 34 45 --recipient 54 43 32 --ask 6 7"""
import argparse
import torch
from holdout import ROOT,load,encode,decode,get_cache,read_v,edited,infer,SOURCE,TARGET,line

def render(pairs,fmt):
    if any(len(s)!=2 or any(c not in '0123456789' for c in s) for s in pairs):
        raise ValueError('Each example must be two digits, e.g. 23 maps 2 to 3.')
    return ''.join(line(a,b,fmt) for a,b in pairs)

@torch.inference_mode()
def demo(args):
    net,t=load()
    p=torch.load(ROOT/'projector.pt',weights_only=True)
    states=[]
    for pairs,fmt in [(args.source,SOURCE),(args.recipient,TARGET)]:
        s=render(pairs,fmt)
        cache=get_cache(net,t,[s])
        code=encode(read_v(cache),p)
        print(repr(s),[round(x,4) for x in code[0].tolist()])
        states.append((cache,code))
    (a,ca),(b,cb)=states
    delta=decode(ca-cb,p)
    print('input, donor, original, swap, amplified')
    for x in args.ask:
        q=[line(x,fmt=TARGET)]
        print(x,infer(net,t,edited(a),[line(x,fmt=SOURCE)])[0],infer(net,t,edited(b),q)[0],
              infer(net,t,edited(b,delta),q)[0],infer(net,t,edited(b,1.5*delta),q)[0])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',nargs=3,default=['23','34','45'])
    ap.add_argument('--recipient',nargs=3,default=['54','43','32'])
    ap.add_argument('--ask',nargs='+',type=int,choices=range(10),default=[6,7])
    demo(ap.parse_args())
