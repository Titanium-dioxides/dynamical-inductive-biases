"""Exploratory, selected after observing the 90112 natural-history contrast."""
from evaluate import evaluate
from pathlib import Path
import time,sys
d=Path('runs')/sys.argv[1]
for step,mode in [(90112,'equal'),(98304,'native')]:
    while not (d/f'net_{step}.pt').exists():time.sleep(10)
    if not (d/f'{step}_{mode}_natural.npz').exists():evaluate(d,step,mode,'natural')
print('extra done',flush=True)
