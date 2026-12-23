"""Symmetry check on the four-branch test and separate polynomial control."""
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.preprocessing import PolynomialFeatures
from itertools import product
from compare import grouped_multiscale_pairs, unique
from threadpoolctl import threadpool_limits
def exercise():
    res=[]
    for r in range(4):
        X=2*qmc.LatinHypercube(2,seed=6070+r).random(120)-1
        Y=X**2; sd=Y.std(0,ddof=1)
        tars=np.array(list(product([1.1,1.2,1.3,1.4],repeat=2)))**2
        i,j=grouped_multiscale_pairs(X,None)
        pairs=np.vstack([np.c_[X[i],X[j]],np.c_[X[j],X[i]]])
        p=np.vstack([pairs*np.tile(s,2) for s in product([-1,1],repeat=2)])
        a,b=p[:,:2],p[:,2:]
        c=np.c_[a,a*a,b*b]
        u=np.cov(np.c_[b,c].T)
        reg=u[:2,2:]@np.linalg.inv(u[2:,2:])
        beta=np.diag(reg[:,:2])
        assert np.all(abs(beta)<=1) and np.allclose(reg,np.c_[np.diag(beta),np.zeros((2,4))])
        B=np.array([[-1.6,1.6]]*2)
        S=qmc.scale(qmc.Sobol(2,seed=1905+r).random_base2(12),*B.T)
        poly=PolynomialFeatures(2)
        pred=poly.fit_transform(S)@np.linalg.lstsq(poly.transform(X),Y,rcond=None)[0]
        assert np.max(abs(pred-S**2))<1e-10
        for k,t in enumerate(tars):
            xs=unique(S[np.argsort(np.linalg.norm((pred-t)/sd,axis=1))],B,0)
            good=np.sqrt(np.mean(((xs**2-t)/sd)**2,axis=1))<=.5
            res.append([r,k,*beta,len(set(map(tuple,np.sign(xs[good])))),good.sum(),abs(pred-S**2).max()])
    df=pd.DataFrame(res,columns=['rep','target','beta_1','beta_2','branches','passing_points','max_polynomial_error'])
    print(df.groupby('rep')[['beta_1','beta_2']].mean())
    print('branches recovered',df.branches.sum(), 'any',(df.branches>0).sum(),'all',(df.branches==4).sum(),'max err',df.max_polynomial_error.max())
    df.to_csv('symmetry.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):exercise()
