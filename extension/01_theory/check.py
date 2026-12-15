"""Independent finite-alphabet checks of the theorem and attaining menus."""
from pathlib import Path
import numpy as np, json, scipy
from scipy.special import rel_entr
from scipy.optimize import brentq, minimize
rng=np.random.default_rng(311204)
def kl(b,a):return rel_entr(b,a)+rel_entr(1-b,1-a)
def main():
    opt=[]; floor=[]; worst=[]; count=0; active=0
    for i in range(60):
        q=rng.dirichlet(np.full(7,3.)); u=q[:3].sum()
        rho=rng.uniform(.15,.95); a=rho*u*rng.uniform(.05,1.3)
        p=np.r_[q[:3]*a/u,rng.dirichlet(np.full(4,3.))*(1-a)]
        def out(b):return np.r_[p[:3]*b/a,p[3:]*(1-b)/(1-a)]
        def c(w):return max(0.,1-(1-rho)/w) if w else 0.
        B=kl(max(a,rho*u),a); active+=int(B>0)
        for w in [0.,1.,.5,rng.uniform(0,1)]:
            low=np.r_[q[:3]*c(w),np.zeros(4)]
            sol=minimize(lambda x:np.sum(rel_entr(x,p)),low+(1-low.sum())/7,
                jac=lambda x:np.log(x/p)+1,bounds=[(max(v,1e-14),1) for v in low],
                constraints=dict(type="eq",fun=lambda x:x.sum()-1,jac=lambda x:np.ones_like(x)),
                method="SLSQP",options=dict(ftol=1e-12,maxiter=500))
            assert sol.success,sol.message
            opt.append(abs(sol.fun-kl(max(a,u*c(w)),a)))
        for k in (1,2,4,8,16):
            vals=[a]*k if B==0 else [brentq(lambda b:kl(b,a)-B*j/k,a,rho*u,xtol=1e-15) for j in range(1,k)]+[rho*u]
            w=np.linspace(0,1,1001); b=np.maximum(a,u*(1-(1-rho)/np.maximum(w,1e-200)))
            idx=np.minimum(np.searchsorted(vals,b),k-1)
            ss=np.array([out(x) for x in vals])[idx]
            m=(1-w[:,None])*q+w[:,None]*ss
            floor.append(float(np.min(m[:,:3]-rho*q[:3])))
            cost=np.sum(rel_entr(ss,p),axis=1)-kl(b,a)
            worst.append(abs(cost.max()-B/k))
            assert cost.min()>-1e-11
            count+=len(w)
    result=dict(contexts=60,active_contexts=active,optimisations=len(opt),menu_checks=count,max_optimisation_error=float(max(opt)),max_menu_error=float(max(worst)),min_floor_slack=min(floor),numpy=np.__version__,scipy=scipy.__version__)
    assert max(opt)<1e-8 and max(worst)<1e-10 and min(floor)>-1e-12
    (Path(__file__).parent/"checks.json").write_text(json.dumps(result,indent=2))
    print(result)
if __name__=="__main__":main()

