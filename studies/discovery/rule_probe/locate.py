"""Locate the causal window and token using fixed-output calibration data."""
from validate import *
@torch.inference_mode()
def locate(net,t):
    h,cache=matched(net,t,(2,4,6),8)
    test=Test(net,t,[(6,2,4),(4,6,2)],[1,3,5])
    def trial(name,start=0,end=28,sites=None):
        test.run(name,mutate=kv_delta(test,cache,'v',start,end,sites))
    test.run('base')
    trial('all')
    for j in range(8):
        trial('site'+str(j),sites=[j,j+8,j+16])
    save('locate',test.rows)
    for i in range(0,28,4):
        trial('layers'+str(i),i,i+4)
    for i in range(12,22):
        trial('single'+str(i),i,i+1)
    save('locate',test.rows)

if __name__=='__main__':
    locate(*load())
