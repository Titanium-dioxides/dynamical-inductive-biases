"""Rebuild figures and audit interim results. Python 3, NumPy, SciPy and ReportLab."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

here=Path(__file__).resolve().parent
data=here/'data'
def read(name):
    with (data/(name+'.csv')).open() as f:
        return {(int(r['seed']),int(r['step']),r['arm']):r for r in csv.DictReader(f)}
m,e=read('ordered'),read('extension')
arms=['carry','drop05','drop20','reset','fixed05']
seeds=range(95101,95107)
end=393216
assert len(m)==270 and len(e)==20
for a in arms:
    for k in ['carry_place','clear_place','p32','p64','slow']:
        assert m[95101,end,a][k]==e[95101,end,a][k]
def col(k,step=end):
    return np.array([[float(m[s,step,a][k]) for a in arms] for s in seeds])
def interval(x):
    mid=x.mean()
    half=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return (mid,mid-half,mid+half)
w=100*col('slow')
gain=col('carry_place')-col('clear_place')
y=.5*(col('p32')+col('p64'))
with (data/'intervals.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['paired difference, percentage points','mean','lo95','hi95'])
    for name,x in [('slow weight 0 vs 100',w[:,0]-w[:,3]),('5% history advantage',gain[:,1]),
                   ('5% vs fixed history advantage',gain[:,1]-gain[:,4]),
                   ('5% vs fixed retained accuracy',col('carry_place')[:,1]-col('carry_place')[:,4])]:
        out.writerow([name,*interval(x)])
    for j,a in enumerate(arms):
        if j!=1: out.writerow(['Y 5% minus '+a,*interval(y[:,1]-y[:,j])])
for k in ('p0','p16','p32','p64','p128','n32'):
    changed=col(k+'_changed_n')
    dual=col(k+'_dual_n')
    assert np.all(dual<=changed) and np.all(np.abs(col(k))<=100*changed/1152+1e-7)
    print(k,'5% changes, dual, D',changed[:,1].sum(),dual[:,1].sum(),col(k)[:,1].mean())
assert col('p32_dual_n')[:,1].sum()==3
assert col('p32_changed_n')[:,1].sum()==37
print('mean slow %',w.mean(0),'gain',gain.mean(0),'Y',y.mean(0))
# Check the first-layer identity by direct recurrence and corner cases.
rng=np.random.default_rng(118)
a,b,c,d=rng.uniform(-1,1,(4,512))
for rho in [.15,.65,.94]:
    def update(z,xs):
        for x in xs:z=rho*z+(1-rho)*x
        return z
    init=rng.uniform(-1,1,512)
    u,v=update(init,[a,b,c,d]),update(init,[c,d,a,b])
    for n in (0,16,32,64,128):
        xs=rng.uniform(-1,1,(n,512))
        diff=update(u,xs)-update(v,xs)
        direct=(1-rho)*(1-rho**2)*(rho*(c-a)+d-b)*rho**n
        assert np.max(abs(diff-direct))<1e-12 and np.max(abs(diff))<=2*(1-rho**2)**2*rho**n+1e-12
        assert np.isclose(update(0,[-1,-1,1,1])-update(0,[1,1,-1,-1]),2*(1-rho**2)**2)

ink='#182F45'; grey='#4F6073'; sea='#006B64'; blue='#355FAD'; gold='#AA5B15'; rose='#9D4166'
def label(x,y,s,size=10,color=ink,bold=False,align='left'):
    c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,y,str(s))
def line(x,y,u,v,color,width=1):
    c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.line(x,y,u,v)
def point(x,y,color,size=2):
    c.setFillColor(HexColor(color));c.circle(x,y,size,stroke=0,fill=1)
def chart(file,title,ty,labels,maxy,yvals):
    global c
    c=Canvas(str(here/file),pagesize=(540,222),invariant=True)
    c.setTitle(title)
    X=lambda x:36+420*x/ty
    Y=lambda y:35+y/maxy*154
    for y in yvals:
        line(X(0),Y(y),X(ty),Y(y),'#D5DFE5',.65)
        label(29,Y(y)-3,str(y)+'%',9,grey,align='right')
    for x in [0,131072,262144,393216]+([524288,589824] if ty>end else []):
        label(X(x),19,round(x/1000),9,grey,align='center')
    label(246,3,'Optimizer updates (thousands)',10,grey,align='center')
    label(36,204,title,12,ink,True)
    if ty>end:
        c.setDash(3,2);line(X(end),35,X(end),190,grey,.8);c.setDash()
        label(X(end)+6,178,'Continuation',9,grey)
    for name,series,color,tag in labels:
        pts=[(X(ti),Y(yi)) for ti,yi in series]
        for p,q in zip(pts,pts[1:]):line(*p,*q,color,2)
        for p in pts:point(*p,color,2.5)
        line(pts[-1][0]+3,pts[-1][1],469,Y(tag),color,.85)
        label(473,Y(tag)-3,name,10,color,True)
    c.showPage();c.save()
times=sorted({k[1] for k in m})
chart('weights.pdf','Mean weight on the slow trace',end,[
    (label_,[(s,100*col('slow',s)[:,j].mean()) for s in times],color,tag)
    for j,(label_,color,tag) in enumerate(zip(['0% reset','5% reset','20% reset','100% reset'],[sea,blue,gold,rose],[84,72,60,9]))],100,range(0,101,20))
times=sorted(set(times)|{k[1] for k in e})
chart('trajectory.pdf','Next-location accuracy on the same 192 held-out stories',589824,[
    (name,[(s,float((m if s<=end else e)[95101,s,arm][metric])) for s in times],color,tag)
    for name,arm,metric,color,tag in [('0% reset','carry','carry_place',sea,61),('5% reset','drop05','carry_place',blue,12),
    ('Cleared (0%)','carry','clear_place',rose,3)]],75,[0,15,30,45,60,75])
