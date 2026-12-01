"""Self-consistent Dudarev correction of an orthonormal spinor tight-binding model.

E_U = sum_I Ueff_I/2 Tr[n_I - n_I^2]; V_I=Ueff_I(1/2 I-n_I).
This is fixed-H0 mean-field postprocessing, not charge-self-consistent DFT+U.
Every spinor eigenstate holds ONE electron. Only disjoint orthonormal local
subspaces are accepted; nonorthogonal OpenMX matrices need a separate adapter.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.special import expit, xlogy
from scipy.optimize import brentq

@dataclass
class Subspace:
    indices: np.ndarray
    u_eff: float
    label: str = ''
    seed_sign: float = 0.


def dudarev(n, u):
    n=np.asarray(n,complex)
    if n.ndim!=2 or n.shape[0]!=n.shape[1] or not np.allclose(n,n.conj().T,atol=1e-10):
        raise ValueError('Occupation matrix must be square and Hermitian')
    if not np.isfinite(u) or u<0: raise ValueError('Ueff must be finite and nonnegative')
    v=u*(.5*np.eye(len(n))-n)
    energy=.5*u*np.trace(n-n@n).real
    return float(energy),v


def subspaces_from_basis(basis, u_by_label, labels=None, signs=None):
    """Tailwater V4 d slots 8..17: spatial orbital outer, spin inner.

    Use the complete ten-state d shell; no unverified t2g/eg frame assignment.
    Label-specific U takes precedence over element-specific U.
    """
    labels=labels if labels is not None else [b['element'] for b in basis]
    signs=np.zeros(len(basis)) if signs is None else np.asarray(signs)
    if len(labels)!=len(basis) or len(signs)!=len(basis):raise ValueError('Site metadata length mismatch')
    blocks=[];offset=0
    for atom,(b,label,sign) in enumerate(zip(basis,labels,signs)):
        slots=b['slots']
        if len(set(slots))!=len(slots):raise ValueError('Duplicate basis slots')
        u=u_by_label.get(label,u_by_label.get(b['element']))
        if u is not None:
            if any(s not in slots for s in range(8,18)):raise ValueError('Complete spinful d shell required')
            ids=np.array([offset+slots.index(s) for s in range(8,18)])
            if not np.isfinite(u) or u<0:raise ValueError('Invalid Ueff')
            blocks.append(Subspace(ids,float(u),f'{atom}:{label}',float(sign)))
        offset+=len(slots)
    if not blocks:raise ValueError('No correlated subspaces selected')
    return blocks


class HubbardSCF:
    def __init__(self,h0,subspaces,nelectrons,kT=.025,weights=None):
        self.h0=np.asarray(h0,complex);self.blocks=subspaces
        if self.h0.ndim!=3 or self.h0.shape[1]!=self.h0.shape[2]:raise ValueError('Expected (nk,n,n) H0')
        self.n=self.h0.shape[1];self.ne=float(nelectrons);self.kT=float(kT)
        if not 0<self.ne<self.n or not np.isfinite(self.kT) or self.kT<=0:raise ValueError('Invalid filling/temperature')
        if not np.all(np.isfinite(self.h0)) or np.max(np.abs(self.h0-self.h0.conj().transpose(0,2,1)))>1e-9:raise ValueError('H0 must be finite and Hermitian')
        ids=np.concatenate([b.indices for b in subspaces])
        if len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=self.n:raise ValueError('Correlated subspaces must be disjoint valid indices')
        for b in subspaces:
            if not np.isfinite(b.u_eff) or b.u_eff<0:raise ValueError('Invalid Ueff')
        self.weights=np.ones(len(self.h0))/len(self.h0) if weights is None else np.asarray(weights,float)
        if self.weights.shape!=(len(self.h0),) or np.any(self.weights<0) or not np.all(np.isfinite(self.weights)) or not np.isclose(self.weights.sum(),1):raise ValueError('k weights must sum to one')

    def interaction(self,index,rho):
        return dudarev(rho,self.blocks[index].u_eff)

    def embed(self,potentials):
        v=np.zeros((self.n,self.n),complex)
        for b,p in zip(self.blocks,potentials):v[np.ix_(b.indices,b.indices)]=p
        return v

    def density(self,potentials):
        v=self.embed(potentials);es=[];projected=[]
        for h in self.h0:
            e,c=eigh(h+v,check_finite=False,driver='evr')
            es.append(e);projected.append([c[b.indices,:] for b in self.blocks])
        es=np.array(es)
        mu=brentq(lambda m:np.sum(self.weights[:,None]*expit((m-es)/self.kT))-self.ne,es.min()-max(10,40*self.kT),es.max()+max(10,40*self.kT),xtol=1e-12)
        f=expit((mu-es)/self.kT)
        rho=[np.zeros((len(b.indices),len(b.indices)),complex) for b in self.blocks]
        for w,occ,ck in zip(self.weights,f,projected):
            for i,c in enumerate(ck):rho[i]+=w*((c*occ[None,:])@c.conj().T)
        rho=[(r+r.conj().T)/2 for r in rho]
        eu=sum(self.interaction(i,r)[0] for i,r in enumerate(rho))
        band=float(np.sum(self.weights[:,None]*f*es))
        # Remove the potential counted in the band sum, add the interaction
        # functional once. Free energy belongs only to this fixed-H0 model.
        ev=float(sum(np.trace(r@p).real for r,p in zip(rho,potentials)))
        entropy=float(-np.sum(self.weights[:,None]*(xlogy(f,f)+xlogy(1-f,1-f))))
        count=float(np.sum(self.weights[:,None]*f))
        assert abs(count-self.ne)<1e-7
        for r in rho:
            evr=np.linalg.eigvalsh(r)
            assert evr.min()>-1e-9 and evr.max()<1+1e-9
        return rho,es,dict(mu_eV=float(mu),electron_count=count,band_energy_eV=band,hubbard_energy_eV=eu,model_energy_eV=band-ev+eu,model_free_energy_eV=band-ev+eu-self.kT*entropy)

    def solve(self,maxiter=200,tol=1e-6,mixing=.3,seed_eV=.2,history_size=6,callback=None,initial_potentials=None):
        if not 0<mixing<=1 or maxiter<1 or tol<=0 or history_size<0:raise ValueError('Invalid SCF controls')
        p=[np.zeros((len(b.indices),len(b.indices)),complex) for b in self.blocks]
        if initial_potentials is not None:
            p=[np.array(x,complex) for x in initial_potentials]
            if len(p)!=len(self.blocks):raise ValueError('Restart subspace mismatch')
            for x,b in zip(p,self.blocks):
                if x.shape!=(len(b.indices),)*2 or not np.allclose(x,x.conj().T,atol=1e-10):raise ValueError('Invalid restart potential')
        else:
            for i,b in enumerate(self.blocks):
                if b.u_eff>0 and b.seed_sign:
                    if len(b.indices)%2:raise ValueError('Spin seed needs complete spin pairs')
                    p[i]=-seed_eV*b.seed_sign*np.diag(np.tile([1.,-1.],len(b.indices)//2)).astype(complex)
        history=[];pouts=[];resids=[];converged=False
        for it in range(1,maxiter+1):
            rho,es,info=self.density(p)
            target=[self.interaction(i,r)[1] for i,r in enumerate(rho)]
            resid=np.concatenate([(t-x).ravel() for t,x in zip(target,p)])
            error=float(np.max(np.abs(resid)))
            info.update(iteration=it,residual_potential_eV=error)
            history.append(info.copy())
            if callback:callback(info)
            if error<tol:converged=True;break
            if it==maxiter:break
            pouts.append(np.concatenate([t.ravel() for t in target]));resids.append(resid)
            pouts=pouts[-max(1,history_size):];resids=resids[-max(1,history_size):]
            old=np.concatenate([x.ravel() for x in p]);candidate=pouts[-1]
            if history_size>=2 and len(resids)>=2:
                m=len(resids);B=np.empty((m+1,m+1));B[:m,:m]=np.real(np.array(resids).conj()@np.array(resids).T)
                B[:m,:m]+=np.eye(m)*max(np.trace(B[:m,:m])/m*1e-10,1e-16)
                B[m,:]=B[:,m]=-1;B[m,m]=0;rhs=np.zeros(m+1);rhs[m]=-1
                try:
                    coef=np.linalg.solve(B,rhs)[:m]
                    if np.max(np.abs(coef))<20:candidate=np.sum(np.asarray(pouts)*coef[:,None],axis=0)
                except np.linalg.LinAlgError:pass
            mixed=old+mixing*(candidate-old);start=0
            for i,b in enumerate(self.blocks):
                size=len(b.indices)**2;p[i]=mixed[start:start+size].reshape(len(b.indices),-1);p[i]=(p[i]+p[i].conj().T)/2;start+=size
        return dict(converged=converged,potentials=p,densities=rho,eigenvalues=es,history=history,**info)


def add_onsite_potential(hr,v):
    """Return a new Tailwater SparseHR; preserve H0 and all existing hoppings."""
    from .sparse import SparseHR
    v=np.asarray(v,complex)
    if v.shape!=(hr.num_wann,hr.num_wann) or not np.allclose(v,v.conj().T,atol=1e-10):raise ValueError('Invalid Hermitian onsite correction')
    i,j=np.triu_indices(hr.num_wann,1);keep=np.abs(v[i,j])>0;i=i[keep];j=j[keep]
    return SparseHR(hr.num_wann,hr.on_site+np.diag(v).real,np.r_[hr.rows,i],np.r_[hr.cols,j],np.vstack([hr.Rs,np.zeros((len(i),3),int)]),np.r_[hr.vals,v[i,j]],cell=hr.cell,positions=hr.positions)


def spin_moments(densities):
    """Tr(n sigma), in spin-polarization units conventionally quoted as mu_B.
    These are local d-projector moments, not total real-space atomic moments.
    """
    pauli=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    return np.array([[np.trace(r@np.kron(np.eye(len(r)//2),s)).real for s in pauli] for r in densities])
