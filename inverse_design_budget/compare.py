"""Target-level benchmark. See README for timing scope and assumptions.
choose_gmm and grouped_multiscale_pairs from DCEKit (MIT; see LICENSE);
conditional means vectorized, with precomputed factors.
"""
from pathlib import Path
import math
from time import perf_counter as clock
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import qmc
from scipy.optimize import least_squares
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge
from systems import bounds,setup
def choose_gmm(z: np.ndarray, max_components: int, seed: int) -> GaussianMixture:
    upper = min(max_components, max(1, len(z) // 35))
    candidates: list[tuple[float, GaussianMixture]] = []
    for k in range(1, upper + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=2e-4,
            n_init=2,
            max_iter=400,
            random_state=seed + k * 13,
        )
        gmm.fit(z)
        candidates.append((float(gmm.bic(z)), gmm))
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]

def grouped_multiscale_pairs(
    x: np.ndarray,
    groups: np.ndarray | None,
    ranks: tuple[int, ...] = (1, 3, 7, 15, 31),
) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if groups is None:
        groups = np.zeros(n, dtype=int)
    origins: list[int] = []
    targets: list[int] = []
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        if len(idx) < 3:
            continue
        local_ranks = tuple(r for r in ranks if r < len(idx))
        if not local_ranks:
            local_ranks = (1,)
        nbr = NearestNeighbors(n_neighbors=max(local_ranks) + 1).fit(z[idx])
        _, ind = nbr.kneighbors(z[idx])
        for local_i, global_i in enumerate(idx):
            for rank in local_ranks:
                global_j = idx[ind[local_i, rank]]
                if global_j != global_i:
                    origins.append(int(global_i))
                    targets.append(int(global_j))
    return np.asarray(origins, dtype=int), np.asarray(targets, dtype=int)


def factors(mu,cov,w,uid):
    cid=np.setdiff1d(np.arange(len(mu)),uid)
    c=cov[np.ix_(cid,cid)]
    inv=np.linalg.inv(c)
    A=cov[np.ix_(uid,cid)]@inv
    offset=np.log(w)-np.linalg.slogdet(c)[1]/2
    return mu[uid],mu[cid],inv,A,offset

def apply(f,c):
    u,b,inv,A,offset=f
    z=c-b
    return u+z@A.T,offset-0.5*np.sum((z@inv)*z,axis=1)

class Model:
    def __init__(self,X,Y,kind,seed):
        self.X=X; self.Y=Y; self.kind=kind
        self.p=p=X.shape[1]; self.m=m=Y.shape[1]
        self.sd=Y.std(0); self.single=kind in ('Absolute','Absolute7')
        if self.single:
            fit=np.c_[X,Y]; uid=np.arange(p)
        else:
            i,j=grouped_multiscale_pairs(X,None)
            if kind=='Shuffle':
                g=np.random.default_rng(3701+seed)
                j=np.hstack([g.choice(np.delete(np.arange(len(X)),a),5,replace=False) for a in range(len(X))])
            self.delta=(kind!='Endpoint')
            fit=np.c_[X[i],Y[i],X[j]-X[i]*self.delta,Y[j]-Y[i]*self.delta]
            uid=np.arange(p+m,2*p+m)
        self.scale=sc=StandardScaler().fit(fit)
        Z=sc.transform(fit)
        if kind=='Absolute7':
            gm=GaussianMixture(n_components=7,random_state=seed+91,reg_covar=2e-4,n_init=2,max_iter=400).fit(Z)
        else: gm=choose_gmm(Z,7,seed)
        self.K=gm.n_components
        self.ff=[]
        self.uid=uid
        self.cid=np.setdiff1d(np.arange(Z.shape[1]),uid)
        self.gg=[]
        for u,C,w in zip(gm.means_,gm.covariances_,gm.weights_):
            C=C+np.eye(len(u))*1e-6
            self.ff.append(factors(u,C,w,uid))
            if kind=='Transition':
                d=p+m
                B=np.eye(2*d); B[d:,:d]=np.eye(d)
                self.gg.append((B@(u*sc.scale_+sc.mean_), B@(C*np.outer(sc.scale_,sc.scale_))@B.T,w))
    def predict(self,target,na=12,check=False):
        if self.single:
            aa=np.zeros((1,self.p)); c=target[None,:]
        else:
            idx=np.argsort(np.linalg.norm((self.Y-target)/self.sd,axis=1))[:na]
            aa=self.X[idx]; ya=self.Y[idx]
            c=np.c_[aa,ya,target-ya*self.delta]
        sc=self.scale
        cs=(c-sc.mean_[self.cid])/sc.scale_[self.cid]
        points=[]; scores=[]; mismatch=[]
        for k,f in enumerate(self.ff):
            u,v=apply(f,cs)
            xx=u*sc.scale_[self.uid]+sc.mean_[self.uid]
            if not self.single and self.delta: xx=xx+aa
            points.append(xx);scores.append(v)
            if check:
                f2=factors(*self.gg[k],self.uid)
                a2,v2=apply(f2,np.c_[aa,ya,np.broadcast_to(target,ya.shape)])
                mismatch.append(np.max(abs(xx-a2)/self.X.std(0)))
        if check: return max(mismatch)
        return np.vstack(points)[np.argsort(-np.hstack(scores))]

def fit_forward(X,Y):
    # Ridge trend + RBF residual model with shell selection per response.
    sx=StandardScaler().fit(X); Z=sx.transform(X)
    sy=StandardScaler().fit(Y); t=sy.transform(Y)
    d=np.sort(cdist(Z,Z),axis=1)[:,1:6].mean(1)
    core=d<=np.quantile(d,.7)
    zz=Z[core]; zq=Z[~core]
    t0=t[core]; tq=t[~core]
    def pick(o):return np.argmin(np.mean((np.array(o)-tq)**2,axis=1),axis=0)
    grid=[1e-4,1e-3,.01,.1,1,10,100]
    tr=[Ridge(alpha=a).fit(zz,t0) for a in grid]
    cc=pick([v.predict(zq) for v in tr])
    aa=np.array(grid)[cc]
    ridge=Ridge(alpha=aa).fit(zz,t0)
    u=t0-ridge.predict(zz); mu=ridge.predict(zq)
    rates=[(l,v) for l in (.35,.55,.85,1.30,2.) for v in (.005,.015,.05,.15)]
    def weights(z,e,l,v):
        return solve(np.exp(-cdist(z,z,'sqeuclidean')/(2*l*l))+np.eye(len(z))*v,e,assume_a='pos')
    ll=pick([mu+np.exp(-cdist(zq,zz,'sqeuclidean')/(2*l*l))@weights(zz,u,l,v) for l,v in rates])
    trend=Ridge(alpha=aa).fit(Z,t)
    err=t-trend.predict(Z)
    params=[(rates[k][0],weights(Z,err[:,j],*rates[k])) for j,k in enumerate(ll)]
    def predict(x):
        z=sx.transform(x); d=cdist(z,Z,'sqeuclidean')
        return sy.inverse_transform(trend.predict(z)+np.column_stack([np.exp(-d/(2*l*l))@w for l,w in params]))
    def multistart(target,B,starts):
        target=(target-sy.mean_)/sy.scale_
        slopes=np.ptp(B,axis=1)/sx.scale_
        base=(B[:,0]-sx.mean_)/sx.scale_
        def both(x,jac=False):
            z=x*slopes+base
            a=z-Z
            rr=np.sum(a*a,axis=1)
            if jac:
                return (trend.coef_+np.array([-(np.exp(-rr/(2*l*l))*w)@a/(l*l) for l,w in params]))*slopes
            return trend.coef_@z+trend.intercept_-target+np.array([np.exp(-rr/(2*l*l))@w for l,w in params])
        rr=[least_squares(both,x,jac=lambda x:both(x,True),bounds=(0,1),max_nfev=75,ftol=1e-8,xtol=1e-8,gtol=1e-8) for x in starts]
        return np.array([B[:,0]+r.x*np.ptp(B,axis=1) for r in sorted(rr,key=lambda a:a.cost)]),sum(v.nfev for v in rr)
    return predict,multistart

def unique(X,B,s):
    good=X[np.all((X>=B[:,0])&(X<=B[:,1]),axis=1)].copy()
    if s==6: good[:,-1]=np.rint(good[:,-1])
    ans=[]; scale=np.ptp(B,axis=1)
    for x in good:
        if not ans or np.all(np.linalg.norm((x-ans)/scale,axis=1)>.025): ans.append(x)
        if len(ans)>=5:break
    return np.asarray(ans)

def draw(s,r):
    b,_=bounds(s)
    seed=98220+s*100+r
    data=pd.read_csv('data/D%d_%d.csv'%(s,r)).iloc[:,1:].to_numpy()
    X=data[:120,:5]; Y=data[:120,5:]; T=data[120:,5:]
    std=Y.std(0,ddof=1)
    dist=cdist(T/std,Y/std)/np.sqrt(T.shape[1])
    out=[]; plan=[]
    for kind in ('Absolute','Absolute7','Transition','One','Endpoint','Shuffle','Screen','Search'):
        t=clock()
        if kind in ('Screen','Search'):
            pred,optim=fit_forward(X,Y)
            starts=qmc.Sobol(5,scramble=True,seed=seed).random_base2(12 if kind=='Screen' else 3)
            if kind=='Screen':
                pool=qmc.scale(starts,*b.T)
                if s==6:pool[:,-1]=np.rint(pool[:,-1])
                phat=pred(pool)
            K=0
        else:
            M=Model(X,Y,'Transition' if kind=='One' else kind,seed)
            K=M.K
        offline=clock()-t
        for idx,target in enumerate(T):
            def propose():
                nf=0
                if kind=='Screen':
                    candidates=pool[np.argsort(np.linalg.norm((phat-target)/std,axis=1))]
                elif kind=='Search':
                    candidates,nf=optim(target,b,starts)
                else:
                    candidates=M.predict(target,1 if kind=='One' else 12)
                return unique(candidates,b,s),nf
            times=[]
            for _ in range(3):
                t=clock(); ans,nf=propose(); times.append(clock()-t)
            v=M.predict(target,check=True) if kind=='Transition' else np.nan
            out.append(dict(system=s,rep=r,target=idx,nearest=dist[idx].min(),method=kind,K=K,fit=offline,seconds=np.median(times),n=len(ans),nfev=nf,max_identity_error=v))
            for j,x in enumerate(ans):
                plan.append([s,r,idx,kind,j+1,*x])
        print(s,r,kind,K,round(offline,3),flush=True)
    pd.DataFrame(out).to_csv('runs/timing_%d_%d.csv'%(s,r),index=False)
    pd.DataFrame(plan,columns=['system','rep','target','method','rank','x1','x2','x3','x4','x5']).to_csv('runs/plan_%d_%d.csv'%(s,r),index=False)

if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    with threadpool_limits(1):
        for s in (6,1):
            for r in range(4):
                draw(s,r)
