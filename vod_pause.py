"""Offline test: spot the end of a question from a pause in the raw audio, alone and with the word cues. No API credit.
Usage: python3 vod_pause.py   (tunes on 2016/2017/2019, checks on 2013/2018/2020, then breaks down what is still lost)"""
import json
import numpy as np, vod_cuts as C, re
from vod_bench import clip,RATE,outcome
T=['v0H_vISF2mA','uEaaddSigZY','3Dqz8VtjBhY'];H=['xocF4fyY55k','tqBICqbCLVA','czdBS5bwIQ0'];F=.02
ASK=re.compile(r"(?i)\b(what|which|who|whom|whose|how|when|where|why|name|identify|give|find|calculate|compute|determine|order|rank)\b")
D={}
for v in T+H:
    qs,e=C.data(v);R=json.load(open(C.HERE/f'vods/{v}.cuts.json'))
    for q in qs:
        cut=(q['buzzes'][0][0] if q['buzzes'] else q['end'])
        a=np.frombuffer(clip(v,q['start'],cut),dtype=np.int16).astype(float);n=int(F*RATE)
        a=a[:len(a)//n*n].reshape(-1,n);db=20*np.log10(np.sqrt((a**2).mean(1))+1)
        db=np.concatenate([db,np.zeros(int(4/F))])          # cut -> silence, as in the replay
        D[v,q['n']]=(q,e[str(q['n'])]['first'],R[str(q['n'])],db)
def quiet_runs(db,drop):
    """causal: quiet if `drop` dB under the loud level (90th pct) of the last 5 s"""
    out=np.zeros(len(db));run=0
    for i in range(len(db)):
        w=db[max(0,i-250):i+1];w=w[w>0]
        ref=np.percentile(w,90) if len(w)>25 else 60
        run=run+F if db[i]<ref-drop else 0
        out[i]=run
    return out
QR={(k,d):quiet_runs(x[3],d) for k,x in D.items() for d in (15,20,25)}
def looks_done(q,txt):
    body=re.sub(r'(?i)^.*?(short answer|multiple choice)( question)?','',txt)
    if q['mc']: return C.choice_at(txt,3) is not None
    return len(txt.split())>=10 and bool(ASK.search(body))
def pause_end(k,drop,P,PQ,gate=True):
    """first time quiet>=P (PQ if the transcript already ends in '?') and the words look finished"""
    q,x,cs,db=D[k];qr=QR[k,drop];h=x['heard'];j=-1
    for i in range(len(db)):
        t=(i+1)*F
        while j+1<len(h) and h[j+1][0]<=t: j+=1
        if qr[i]<min(P,PQ) or j<0: continue
        txt=h[j][1]
        need=PQ if (not q['mc'] and txt.rstrip().endswith('?')) else P
        if qr[i]>=need and (not gate or looks_done(q,txt)): return round(t,2)
def rule(base,cfg):
    def pick(k):
        q,x,cs,db=D[k];t,ok=base(q,cs);p=pause_end(k,*cfg)
        if p is None or (t is not None and t<=p): return t,ok
        past=[c for c in cs[:4] if c and c['t']<=p+.05]
        over=q['end'] and p>=q['end']-q['start']-.3
        return p,(cs[4]['ok'] if over else bool(past and past[-1]['ok']))
    return pick
def score(vs,pick):
    r=[]
    for v in vs:
        b=h=0
        for k in [k for k in D if k[0]==v]:
            q,x,cs,db=D[k];t,ok=pick(k);s={'first':{'buzz':{'t':t} if t else None,'ok':ok}}
            if q.get('reread'):
                c=cs[5];s['reread']={'buzz':{'t':c['t']} if c and c['t'] else None,'ok':bool(c and c['ok'])}
            y=outcome(q,s);b+=y[0];h+=y[1]
        r.append((b,h))
    return sum(b-h for b,h in r)/len(r),r
def timing(vs,cfg):
    d=[];miss=0
    for k in D:
        if k[0] in vs and D[k][0]['end']:
            p=pause_end(k,*cfg)
            if p is None: miss+=1
            else: d.append(p-(D[k][0]['end']-D[k][0]['start']))
    d=np.array(d);return f"median {np.median(d):+.2f}s, early(<-0.5s) {(d<-.5).sum()}/{len(d)}, none {miss}"
B={'today':C.rule(None,True),'80%+Y':C.rule(.8,True)}
def main():
    for n,b in B.items(): print(n,'no pause rule: tune %.1f  other %.1f'%(score(T,lambda k:b(D[k][0],D[k][2]))[0],score(H,lambda k:b(D[k][0],D[k][2]))[0]))
    rows=[]
    for drop in (15,20,25):
        for P in (.3,.45,.6,.8,1.0):
            for PQ in (.1,.3,.5):
                if PQ<=P:
                    c=(drop,P,PQ);rows.append((score(T,rule(B['80%+Y'],c))[0],score(T,rule(B['today'],c))[0],c))
    rows.sort(key=lambda r:-(r[0]+r[1]));print('TUNE top:');[print('  80%%+Y %.1f today %.1f'%r[:2],r[2],timing(T,r[2])) for r in rows[:6]]
    print('spread over all',len(rows),'configs: 80%%+Y %.1f..%.1f'%(min(r[0] for r in rows),max(r[0] for r in rows)))
    c=rows[0][2];print('LOCKED',c,'-> other three matches:');print('  timing',timing(H,c))
    for n,b in B.items(): print('  ',n,*score(H,rule(b,c)),'| all six',round(score(T+H,rule(b,c))[0],1))

    cfg=(20,1.0,.5)
    def combo(base):
        pr=rule(base,cfg)
        def pick(k):
            q,x,cs,db=D[k];C.EARS[id(q)]=x
            a=pr(k);b=C.known_end_rule(base,C.EARS,0)(q,cs)
            return min((a,b),key=lambda r:r[0] or 1e9)
        return pick
    for n,b in B.items():
        C_=lambda k:(C.EARS.__setitem__(id(D[k][0]),D[k][1]),C.known_end_rule(b,C.EARS,0)(D[k][0],D[k][2]))[1]
        for m,p in (('base',lambda k:b(D[k][0],D[k][2])),('pause',rule(b,cfg)),('cues',C_),('pause+cues',combo(b))):
            print(f'{n:7}{m:11} tune {score(T,p)[0]:5.1f} other {score(H,p)[0]:5.1f} all {score(T+H,p)[0]:5.1f}',score(T+H,p)[1])
    p=combo(B['80%+Y']);L=[]
    for k in D:
        q,x,cs,db=D[k]
        if not q['buzzes'] or not q['buzzes'][0][2]: continue
        hb=q['buzzes'][0][0]-q['start'];t,ok=p(k)
        if t and t<hb or not cs[4]['ok']: continue
        before=[c for c in cs[:4] if c and c['t']<hb]
        L.append((round(q['buzzes'][0][0]-q['end'],2) if q['end'] else None,round((t or 99)-hb,1),bool(before and before[-1]['ok']),before[-1]['p'] if before else 0))
    print('still lost though it knows the answer:',len(L))
    print(' human buzzed before the end (or cut the reader off):',sum(l[0] is None or l[0]<=0 for l in L),' within .5s after:',sum(l[0] is not None and 0<l[0]<=.5 for l in L),' later:',sum(l[0] is not None and l[0]>.5 for l in L))
    print(' LeBot already had the right answer at the last check before the human:',sum(l[2] for l in L),'; its odds then:',sorted(l[3] for l in L if l[2]))

if __name__=='__main__':
    main()
