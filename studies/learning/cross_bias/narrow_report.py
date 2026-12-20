from analyze import summarize,LEVELS
from report import table

if __name__=='__main__':
    summarize('lean_curves',('base','narrow','lean'),range(9501,9509),
              [(task,96) for task in LEVELS],stem='lean_')
    table('lean_')
