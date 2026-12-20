"""Exploratory extension on a new random stream, same answer readout and generation."""
import readout as r
import sys
r.budgets=[0,128,256,384,512,640,768,896,1024]
if __name__=='__main__':r.main(3,96,24,int(sys.argv[1]),int(sys.argv[2]))
