"""How likely is LeBot right if it buzzes now, before anything is asked? Learned from the checks on recorded written questions; prints the held-out table and the weights for player.py."""
import sys; sys.argv=["x","1.5",".5"]
import json,re,collections,numpy as np, vod_early as E, player as P, vod_terse as T, vod_bench as B
rng=np.random.default_rng(0)
feats = P.hold_feats
def fit(X,y,w,l2=1.0):
    m,sd=X.mean(0),X.std(0)+1e-6; Z=np.c_[(X-m)/sd,np.ones(len(X))]; b=np.zeros(Z.shape[1])
    for _ in range(30):
        p=1/(1+np.exp(-Z@b)); g=Z.T@(w*(y-p))-l2*np.r_[b[:-1],0]; H=(Z*(w*p*(1-p))[:,None]).T@Z+l2*np.eye(len(b)); b+=np.linalg.solve(H,g)
    f=lambda x:1/(1+np.exp(-(np.r_[(np.asarray(x,float)-m)/sd,1]@b))); f.w=[(b[:-1]/sd).round(4).tolist(),round(float(b[-1]-(b[:-1]*m/sd).sum()),4)]; return f
def moments(plan):
    ev=sorted(plan,key=lambda c:c["t"]+c["lat"]); slow=[];fast=[]
    for c in ev:
        h=c["heard"]
        if B.is_mc(h) or P.LIST.search(h): return
        if P.really(h): return
        (fast if c.get("quick") else slow).append(c); n=len(P.HEAD.sub("",h).split())
        if slow and n>=P.MIN_WORDS: yield c["t"]+c["lat"],feats(slow,fast,n)
Qs=[]
for s in("iso","ssb","nsba4"):
    Q=T.questions(s); a,b=(json.loads((E.LV/f"{s}{x}.json").read_text()) for x in("","-terse"))
    for k,p in a.items():
        m=E.merge(p,b[k])
        if not m or Q[k]["mc"]: continue
        r=[(t,x,bool(E.answer(m,t,True))) for t,x in moments(m)]
        if r: Qs.append(r)
print(len(Qs),"questions",sum(map(len,Qs)),"moments, right",f"{np.mean([o for q in Qs for *_,o in q]):.0%}")
fold=rng.permutation(len(Qs))%8; pred=[None]*len(Qs)
def train(ix):
    X=np.array([x for i in ix for _,x,_ in Qs[i]]);y=np.array([o for i in ix for *_,o in Qs[i]],float);w=np.array([1/len(Qs[i])**.5 for i in ix for _ in Qs[i]]); return fit(X,y,w)
for f in range(8):
    M=train([i for i in range(len(Qs)) if fold[i]!=f])
    for i in np.where(fold==f)[0]: pred[i]=[M(x) for _,x,_ in Qs[i]]
def lead(name,pick):
    N=R=0;ts=[]
    for i,q in enumerate(Qs):
        j=pick(i,q)
        if j is not None: N+=1;R+=q[j][2];ts.append(q[-1][0]-q[j][0])
    print(f"{name:26} buzzes {N:3} right {R/max(N,1):.0%}  seconds gained in total {sum(ts):.0f}")
first=lambda c:next((j for j,v in enumerate(c) if v),None)
def rule(k,b,fq): return lambda i,q: first([x[2]>=k and x[1]>=np.log(b/(1.01-b)) and x[5]>=fq for _,x,_ in q])
lead("today (3x80 + fast 70)",rule(3,.8,.7)); lead("3x85, no fast",rule(3,.85,0)); lead("2x90, no fast",rule(2,.9,0)); lead("1x92",rule(1,.92,0))
for b in(.75,.8,.84,.87,.9,.93): lead(f"learned >= {b}",lambda i,q,b=b: first([v>=b for v in pred[i]]))
F=train(range(len(Qs)))
print('HOLD_W =',F.w)
