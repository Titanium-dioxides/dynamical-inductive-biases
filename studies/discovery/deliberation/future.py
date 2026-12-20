"""New independent sample for learning to anticipate natural endings."""
import readout as r
import sys
r.budgets=[0,128,256,384,512,640]
if __name__=='__main__':r.main(4,192,48,int(sys.argv[1]),2)
