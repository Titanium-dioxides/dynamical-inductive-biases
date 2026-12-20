"""CPU pilot, frozen Qwen. Compare behavior before any interventions."""
import sys,random,csv
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'binding_probe'))
from qwen import load_network,DynamicCache
def load():
    return load_network(SimpleNamespace(path=Path.home()/'.cache'/'binding_probe'/'Qwen3-0.6B',threads=6))
WORDS='red blue green yellow gray purple brown black white silver gold orange pink cat dog fox lion bird fish tiger horse wolf bear mouse rat snake sheep cow pig duck deer frog rabbit apple pear peach grape cherry mango lemon banana plum lime berry tea milk coffee bread egg meat salt rice soup cheese water wine cake ball rock tree snow sun moon sky rain wind wood car bus train bike plane boat truck book pen box desk door chair bed table wall floor roof house leaf star lake river ocean hill road sand fire cloud stone glass shoe hat coat shirt ring clock key bell lamp light phone cup bag paper map pin spoon knife fork rug drum guitar'.split()
def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
@torch.inference_mode()
def pilot(net,tok):
    rng=random.Random(33156)
    data=[]
    for task in ['slot','cue','sort','shift']:
        for num in ([3,6,12] if task=='cue' else [1,3,6]):
            x=[];y=[]
            for i in range(36):
                r=i%3
                words=rng.sample(WORDS,(num+1)*3)
                inputs=rng.sample(range(1,9),min(8,num+1))
                lines=[]
                for j in range(num+1):
                    w=words[j*3:j*3+3]
                    if task in ('slot','cue'):
                        cue=(j%3 if j<num else i//3%3)
                        if task=='cue':
                            s='ABC'[cue]+':'
                            k=(r+cue)%3
                        else:
                            s='Input:'
                            k=r
                        inp=s+' '+' '.join(w)+' ->'
                        ans=' '+w[k]
                    elif task=='sort':
                        digits=rng.sample(range(10),3)
                        inp='Input: '+' '.join(map(str,digits))+' -> '
                        ans=str(sorted(digits)[r])
                    elif task=='shift':
                        inp='Input: '+str(inputs[j])+' -> '
                        ans=str(inputs[j]+r-1)
                    lines.append(inp+ans if j<num else inp)
                t='\n'.join(lines)
                assert len(tok.encode(ans).ids)==1 and tok.encode(t+ans).ids==tok.encode(t).ids+tok.encode(ans).ids
                x.append(tok.encode(t).ids);y.append(tok.encode(ans).ids[0])
            top=net(input_ids=torch.tensor(x),use_cache=False,logits_to_keep=1).logits[:,0].argmax(-1)
            hit=(top==torch.tensor(y)).reshape(-1,3).sum(0).tolist()
            print(task,num,hit,flush=True)
            data.append(dict(task=task,shots=num,rule0=hit[0],rule1=hit[1],rule2=hit[2],per_rule=12))
            save('pilot',data)
if __name__=='__main__':
    pilot(*load())
