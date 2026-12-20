import numpy as np
from scipy.integrate import solve_ivp, cumulative_simpson
from scipy.optimize import brentq, minimize_scalar

M = 1.0

def f(r, a):  return 1 - 2*M/r + a*M**2/r**4
def fp(r, a): return 2*M/r**2 - 4*a*M**2/r**5
def fpp(r, a): return -4*M/r**3 + 20*a*M**2/r**6

def horizon(a):
    if a == 0: return 2*M
    # largest root of r^4 - 2 M r^3 + a M^2 = 0
    rts = np.roots([1, -2*M, 0, 0, a*M**2])
    rts = rts[np.abs(rts.imag) < 1e-10].real
    return rts.max()

def TH(a):
    rh = horizon(a); return fp(rh, a)/(4*np.pi)

def photon(a):
    # max of f/r^2
    rh = horizon(a)
    g = lambda r: -(f(r, a)/r**2)
    res = minimize_scalar(g, bounds=(rh*1.0001, 6), method='bounded', options={'xatol':1e-13})
    rc = res.x
    return rc, rc/np.sqrt(f(rc, a))

def Wfun(r, a, s, l):
    L = l*(l+1)
    W = L/r**2
    if s == 0: W = W + fp(r, a)/r
    return W
def Wprime(r, a, s, l, h=1e-6):
    return (Wfun(r+h, a, s, l) - Wfun(r-h, a, s, l))/(2*h)

def V(r, a, s, l): return f(r, a)*Wfun(r, a, s, l)

# ---------- asymptotic series at infinity ----------
def asym_coeffs(w, a, s, l, eps, K=14):
    L = l*(l+1); d = 1 if s == 0 else 0
    c = np.zeros(K+1, complex); c[0] = 1
    for m in range(1, K+1):
        g = lambda k: c[k] if k >= 0 else 0
        num = ((m-1)*m - L)*g(m-1) - (2*(m-2)*m + 2*d)*g(m-2) + (a*(m-5)*m + 4*a*d)*g(m-5)
        c[m] = num/(2j*eps*w*m)
    return c
def asym_eval(c, r):
    u = 1/r; k = np.arange(len(c))
    Y = np.sum(c*u**k)
    dYdu = np.sum(c[1:]*k[1:]*u**(k[1:]-1))
    return Y, -u**2*dYdu

def Wr(y, dy, Y, dY, r, a, w):
    # Wronskian of e^{-i w x} y and e^{+i w x} Y in the tortoise coordinate
    return 2j*w*y*Y + f(r, a)*(y*dY - dy*Y)

def gamma_exact(w, a, s, l, rmax=None, rtol=1e-10):
    rh = horizon(a)
    if rmax is None: rmax = max(600.0, 300.0/w)
    W0 = Wfun(rh, a, s, l); f1 = fp(rh, a); f2 = fpp(rh, a)
    y1 = W0/(f1 - 2j*w)
    y2 = (Wprime(rh, a, s, l) + W0*y1 - f2*y1)/(2*f1 - 2j*w)
    dr = 1e-5*rh
    y = 1 + y1*dr + 0.5*y2*dr**2; dy = y1 + y2*dr
    def rhs(r, z):
        yy = z[0] + 1j*z[1]; dd = z[2] + 1j*z[3]
        dd2 = (Wfun(r, a, s, l)*yy - (fp(r, a) - 2j*w)*dd)/f(r, a)
        return [dd.real, dd.imag, dd2.real, dd2.imag]
    sol = solve_ivp(rhs, (rh+dr, rmax), [y.real, y.imag, dy.real, dy.imag],
                    method='DOP853', rtol=rtol, atol=1e-14)
    z = sol.y[:, -1]; yy = z[0]+1j*z[1]; dd = z[2]+1j*z[3]
    cp = asym_coeffs(w, a, s, l, +1); cm = asym_coeffs(w, a, s, l, -1)
    Yp, dYp = asym_eval(cp, rmax); Ym, dYm = asym_eval(cm, rmax)
    A = Wr(yy, dd, Yp, dYp, rmax, a, w)/Wr(Ym, dYm, Yp, dYp, rmax, a, w)
    return 1/abs(A)**2

# ---------- tortoise grid ----------
class Grid:
    def __init__(self, a, xmin=-60.0, xmax=1500.0, h=0.01, r0=3.0):
        self.a = a; rh = horizon(a); self.rh = rh
        x = np.arange(xmin, xmax+h/2, h); self.x = x; self.h = h
        # integrate d ln(r - rh)/dx = f/(r - rh)
        g = lambda xx, q: [f(rh+np.exp(q[0]), a)/np.exp(q[0])]
        q0 = np.log(r0 - rh)
        i0 = np.searchsorted(x, 0.0)
        right = solve_ivp(g, (0, xmax), [q0], t_eval=x[i0:], method='DOP853', rtol=1e-12, atol=1e-14)
        left = solve_ivp(g, (0, xmin), [q0], t_eval=x[:i0][::-1], method='DOP853', rtol=1e-12, atol=1e-14)
        q = np.concatenate([left.y[0][::-1], right.y[0]])
        self.r = rh + np.exp(q)

def pt_params(G, s, l):
    Vx = V(G.r, G.a, s, l)
    i = np.argmax(Vx)
    # refine maximum and second derivative in x by fitting a parabola on +-k points
    k = 20; xs = G.x[i-k:i+k+1]; vs = Vx[i-k:i+k+1]
    p = np.polyfit(xs - G.x[i], vs, 4)
    xm_off = minimize_scalar(lambda t: -np.polyval(p, t), bounds=(-k*G.h, k*G.h), method='bounded', options={'xatol':1e-12}).x
    Vm = np.polyval(p, xm_off); d2 = np.polyval(np.polyder(p, 2), xm_off)
    kap = np.sqrt(-d2/(2*Vm))
    return G.x[i] + xm_off, Vm, kap, Vx

def gamma_pt(w, Vm, kap):
    a = np.sinh(np.pi*w/kap)**2
    arg = Vm/kap**2 - 0.25
    c = np.cosh(np.pi*np.sqrt(arg))**2 if arg >= 0 else np.cos(np.pi*np.sqrt(-arg))**2
    return a/(a + c)

def gamma_wkb1(w, Vm, kap):
    # first order (Schutz-Will) WKB; V'' = -2 Vm kap^2
    return 1/(1 + np.exp(2*np.pi*(Vm - w**2)/np.sqrt(4*Vm*kap**2)))

def hpm(w, G, s, l, N=12, pars=None):
    """Homotopy series: returns list of partial-sum Gammas and Pade value."""
    xm, Vm, kap, Vx = pars if pars is not None else pt_params(G, s, l)
    x = G.x
    Vpt = Vm/np.cosh(kap*(x - xm))**2
    dV = Vx - Vpt
    # PT Jost solution u ~ e^{-i w x} at x -> -inf, integrated numerically on the grid
    def rhs(xx, z):
        vpt = Vm/np.cosh(kap*(xx - xm))**2
        return [z[2], z[3], (vpt - w**2)*z[0], (vpt - w**2)*z[1]]
    x0 = x[0]
    z0 = [np.cos(w*x0), -np.sin(w*x0), w*np.sin(-w*x0)*(-1)*0 - w*np.sin(w*x0)*0, 0]
    # u = e^{-iwx}: u' = -i w u
    u0 = np.exp(-1j*w*x0); du0 = -1j*w*u0
    sol = solve_ivp(rhs, (x0, x[-1]), [u0.real, u0.imag, du0.real, du0.imag], t_eval=x,
                    method='DOP853', rtol=1e-11, atol=1e-13)
    u = sol.y[0] + 1j*sol.y[1]; du = sol.y[2] + 1j*sol.y[3]
    v = np.conj(u); dv = np.conj(du)
    Wuv = 2j*w
    # asymptotic basis at xmax
    rmax = G.r[-1]; a = G.a
    cp = asym_coeffs(w, a, s, l, +1); cm = asym_coeffs(w, a, s, l, -1)
    Yp, dYp = asym_eval(cp, rmax); Ym, dYm = asym_eval(cm, rmax)
    den = Wr(Ym, dYm, Yp, dYp, rmax, a, w)
    xe = x[-1]
    def amp(psi, dpsi):
        # write psi = e^{-iwx} y, so y = psi e^{iwx}; dy/dr = (dpsi/dx + i w psi) e^{iwx}/f
        ph = np.exp(1j*w*xe)
        y = psi*ph; dy = (dpsi + 1j*w*psi)*ph/f(rmax, a)
        return Wr(y, dy, Yp, dYp, rmax, a, w)/den
    A = [amp(u[-1], du[-1])]
    psi_prev = u
    for n in range(1, N+1):
        Iu = cumulative_simpson(u*dV*psi_prev, x=x, initial=0)
        Iv = cumulative_simpson(v*dV*psi_prev, x=x, initial=0)
        psi = (u*Iv - v*Iu)/(-Wuv)  # = [v Iu - u Iv]/W with W(u,v)
        psi = (v*Iu - u*Iv)/Wuv
        dpsi = (dv*Iu - du*Iv)/Wuv
        A.append(amp(psi[-1], dpsi[-1]))
        psi_prev = psi
    A = np.array(A)
    partial = np.cumsum(A)
    gam = 1/np.abs(partial)**2
    return gam, A

def pade_at1(A, L, Mo):
    """[L/M] Pade of sum A_n p^n evaluated at p=1."""
    from scipy.interpolate import pade
    p, q = pade(A[:L+Mo+1], Mo, L)
    return p(1.0)/q(1.0)


# ======================= production job =======================
AL=[0.0,0.5,1.0,1.5]
SL=[(0,l) for l in range(0,8)]+[(1,l) for l in range(1,8)]
W=np.round(np.arange(0.01,1.2001,0.01),4)
class _G: pass
def load_grid(a):
    d=np.load(f'grid_{a}.npz'); g=_G(); g.x=d['x']; g.r=d['r']; g.a=a; g.h=0.01; return g
def build_grid(a):
    if not os.path.exists(f'grid_{a}.npz'):
        G=Grid(a,xmin=-60,xmax=1000,h=0.01); np.savez(f'grid_{a}.npz',x=G.x,r=G.r,rh=G.rh)
    return a
def job(args):
    """columns: omega, Gamma_exact, Gamma_HPM^(N) for N=0..12"""
    a,s,l=args
    g=load_grid(a); pars=pt_params(g,s,l); xm,Vm,kap,_=pars
    out=[]
    for w in W:
        gh,A=hpm(w,g,s,l,N=12,pars=pars)
        out.append((w,gamma_exact(w,a,s,l),*gh))
    return (a,s,l,xm,Vm,kap,np.array(out))
import os

# ======================= WKB 6th order + Pade =======================
import mpmath as mp
mp.mp.dps=40
def derivs_num(Vfun,ffun,rm,J=12):
    # Taylor arithmetic: build Taylor series of V(r(x)) about x=0 via mpmath taylor of composite with r(x) from ODE series
    # series for r(x): r' = f(r). compute coefficients recursively using mp.taylor on f around rm
    fc=mp.taylor(ffun,rm,J+1)          # f(rm+d)=sum fc[k] d^k
    Vc=mp.taylor(Vfun,rm,J+1)
    # r(x)=rm+sum_{k>=1} a_k x^k ; r'=f(r)
    a=[mp.mpf(0)]*(J+2)
    def compose(c,a,K):  # sum c_k (sum a_i x^i)^k up to x^K, a_0=0
        res=[mp.mpf(0)]*(K+1); p=[mp.mpf(1)]+[mp.mpf(0)]*K
        for k in range(len(c)):
            for i in range(K+1): res[i]+=c[k]*p[i]
            q=[mp.mpf(0)]*(K+1)
            for i in range(K+1):
                if p[i]==0: continue
                for j in range(1,K+1-i): q[i+j]+=p[i]*a[j]
            p=q
        return res
    for k in range(1,J+2):
        fr=compose(fc,a,k-1)
        a[k]=fr[k-1]/k
    Vx=compose(Vc,a,J)
    return [Vx[j]*mp.factorial(j) for j in range(J+1)]

def rs_energy(d, b, n, P=10):
    """RS series E = sum_k g^k E_k (k=0..P) of H=-d2+b s^2+sum_{p>=1} g^p d[p+2] s^{p+2}, level n."""
    D = n + 3*P + 8
    m = np.arange(D-1)
    s = np.zeros((D, D), complex); s[m, m+1] = np.sqrt((m+1)/2); s = (s + s.T)*b**-0.25
    sp_ = {1: s}
    for k in range(2, P+3): sp_[k] = sp_[k-1] @ s
    Vp = {p: d.get(p+2, 0)*sp_[p+2] for p in range(1, P+1)}
    E0 = np.sqrt(b)*(2*np.arange(D)+1)
    den = E0[n] - E0; den[n] = 1.0
    R = 1/den; R[n] = 0.0
    psi = [np.zeros(D, complex)]; psi[0][n] = 1
    E = [E0[n]]
    for k in range(1, P+1):
        Ek = sum(Vp[p][n] @ psi[k-p] for p in range(1, k+1))
        E.append(Ek)
        rhs = sum(Vp[p] @ psi[k-p] for p in range(1, k+1)) - sum(E[j]*psi[k-j] for j in range(1, k+1))
        psi.append(R*rhs)
    return np.array(E)

def wkb_series(Vd, P=10, nmax=10):
    """Vd[j]=d^jV/dx^j at the maximum. Returns V0 and coefficient functions B_k(K), k=1..P/2,
    omega^2 = V0 + sum_k B_k(K) eps^k (Konoplya's eps-ordering)."""
    c = {j: -float(Vd[j])/float(mp.factorial(j)) for j in range(2, len(Vd))}
    b = c[2]
    d = {j: -1j*c[j]*np.exp(1j*j*np.pi/4) for j in range(3, len(Vd))}
    ns = np.arange(nmax+1)
    Es = np.array([rs_energy(d, b, int(n), P) for n in ns])     # (n, k)
    polys = []
    for k in range(0, P+1, 2):
        deg = k//2 + 1
        # fit in K=n+1/2
        co = np.polyfit(ns+0.5, Es[:, k], min(deg, nmax))
        polys.append(co)
    return float(Vd[0]), polys   # E_{2m}(K) polynomials, omega^2-V0 = -i sum_m E_{2m} eps^{m+1}

def omega2(K, V0, polys, order=6, pade=(3,3)):
    B = [V0] + [-1j*np.polyval(polys[m], K) for m in range(order)]
    if pade is None: return sum(B)
    from scipy.interpolate import pade as _pade
    p, q = _pade(np.array(B, complex), pade[1], pade[0])
    return p(1.0)/q(1.0)


def wkb_setup(a,s,l):
    """derivatives d^jV/dx^j (j<=12) at the barrier top and the WKB series"""
    mp.mp.dps=40
    a=mp.mpf(a); L=l*(l+1)
    f_=lambda r:1-2/r+a/r**4; fp_=lambda r:2/r**2-4*a/r**5
    V_=(lambda r:f_(r)*(L/r**2+fp_(r)/r)) if s==0 else (lambda r:f_(r)*L/r**2)
    rm=mp.findroot(lambda r: mp.diff(V_,r),3.0)
    Vd=derivs_num(V_,f_,rm,12)
    V0,polys=wkb_series(Vd)
    return V0,float(Vd[2]),polys
def gamma_wkb(w,setup,order=6,pade=(3,3)):
    """Gamma=1/(1+exp(2 pi i K)), K from omega^2 = Pade[3/3] of the eps-series (Konoplya-Zhidenko-Zinhailo 2019)"""
    V0,V2,polys=setup
    K=1j*(w**2-V0)/np.sqrt(-2*V2)
    for it in range(80):
        F=omega2(K,V0,polys,order,pade)-w**2
        h=1e-6; dF=(omega2(K+h,V0,polys,order,pade)-omega2(K-h,V0,polys,order,pade))/(2*h)
        K=K-F/dF
        if abs(F)<1e-15: break
    return (1/(1+np.exp(2j*np.pi*K))).real
