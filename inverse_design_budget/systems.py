"""D1 and D6 excerpts from H. Kaneko's DCEKit, physics_simulators.py.
Commit ebc3138c22358b11e56a6f6700435223a2a698cb; see LICENSE.
Changed design randomization and D6 nuclei by replicate; simulator functions unmodified."""
import numpy as np
import pandas as pd
import math
from scipy.ndimage import gaussian_filter
from scipy.integrate import solve_ivp
from scipy.stats import qmc
from pathlib import Path
def _cstr_one(x: np.ndarray) -> np.ndarray:
    tau, t_feed, t_cool, c_feed, gamma = map(float, x)
    k_ref = 0.18  # min^-1 at T_ref
    t_ref = 350.0  # K
    e_over_r = 7200.0  # K
    heat_rise = 72.0  # K per mol/L reacted
    rho_cp = 4.0  # kJ L^-1 K^-1

    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        c_a = max(float(state[0]), 0.0)
        temp = float(np.clip(state[1], 250.0, 700.0))
        k = k_ref * math.exp(-e_over_r * (1.0 / temp - 1.0 / t_ref))
        rate = k * c_a
        dc = (c_feed - c_a) / tau - rate
        dt = (t_feed - temp) / tau + heat_rise * rate - gamma * (temp - t_cool)
        return np.array([dc, dt])

    horizon = max(160.0, 35.0 * tau)
    sol = solve_ivp(
        rhs,
        (0.0, horizon),
        np.array([c_feed, t_feed]),
        method="BDF",
        rtol=2e-8,
        atol=np.array([1e-9, 1e-7]),
    )
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        return np.full(3, np.nan)
    c_a, temp = sol.y[:, -1]
    conversion = np.clip((c_feed - c_a) / max(c_feed, 1e-12), 0.0, 1.0)
    heat_removal = rho_cp * gamma * (temp - t_cool)
    return np.array([conversion, temp, heat_removal])


def simulate_cstr(x: np.ndarray) -> np.ndarray:
    return np.vstack([_cstr_one(row) for row in np.atleast_2d(x)])
_NUCLEI_RNG = np.random.default_rng(20260823)
_NUCLEI = _NUCLEI_RNG.uniform(0.0, 32.0, size=(40, 2))


def _phase_field_one(x: np.ndarray) -> np.ndarray:
    temp, anneal_time, mobility_prefactor, kappa, nuclei_value = map(float, x)
    n_grains = int(np.clip(np.rint(nuclei_value), 8, 40))
    size = 32
    yy, xx = np.mgrid[0:size, 0:size]
    dx = np.abs(xx[None, :, :] - _NUCLEI[:n_grains, 0, None, None])
    dy = np.abs(yy[None, :, :] - _NUCLEI[:n_grains, 1, None, None])
    dx = np.minimum(dx, size - dx)
    dy = np.minimum(dy, size - dy)
    labels0 = np.argmin(dx * dx + dy * dy, axis=0)
    eta = np.zeros((n_grains, size, size), dtype=np.float64)
    for grain in range(n_grains):
        eta[grain] = gaussian_filter((labels0 == grain).astype(float), sigma=0.65, mode="wrap")
    eta /= np.maximum(np.sum(eta, axis=0, keepdims=True), 1e-12)

    q_over_r = 4200.0
    mobility = mobility_prefactor * math.exp(-q_over_r * (1.0 / temp - 1.0 / 1000.0))
    gamma_cross = 1.45
    n_steps = int(np.clip(round(110.0 * anneal_time), 45, 420))
    dt = min(0.030, 0.055 / max(mobility * kappa, 1.0))
    for _ in range(n_steps):
        lap = (
            np.roll(eta, 1, axis=1)
            + np.roll(eta, -1, axis=1)
            + np.roll(eta, 1, axis=2)
            + np.roll(eta, -1, axis=2)
            - 4.0 * eta
        )
        sum_sq = np.sum(eta * eta, axis=0, keepdims=True)
        derivative = eta**3 - eta + 2.0 * gamma_cross * eta * (sum_sq - eta * eta) - kappa * lap
        eta -= dt * mobility * derivative
        eta = np.clip(eta, -0.05, 1.10)

    labels = np.argmax(eta, axis=0)
    areas = np.bincount(labels.ravel(), minlength=n_grains).astype(float)
    active = areas >= 4.0
    active_areas = areas[active]
    diameter = np.sqrt(4.0 * active_areas / np.pi)
    boundary = 0.5 * (
        np.mean(labels != np.roll(labels, 1, axis=0))
        + np.mean(labels != np.roll(labels, 1, axis=1))
    )
    mean_diameter = float(np.mean(diameter))
    grain_count = float(len(active_areas))
    size_cv = float(np.std(diameter, ddof=1) / max(mean_diameter, 1e-12)) if len(diameter) > 1 else 0.0
    return np.array([mean_diameter, grain_count, float(boundary), size_cv])


def simulate_phase_field(x: np.ndarray) -> np.ndarray:
    return np.vstack([_phase_field_one(row) for row in np.atleast_2d(x)])
def bounds(s):
    if s==1:
        return (np.array([[0.9, 8.5], [326, 362], [288, 332], [0.55, 1.45], [0.08, 0.75]]),
                np.array([[2.0, 6.2], [334, 353], [299, 322], [0.78, 1.22], [0.20, 0.56]]))
    assert s==6
    return (np.array([[780,1220],[0.45,3.2],[0.55,1.45],[0.70,1.30],[10,32]]),
            np.array([[900,1100],[1.,2.4],[0.78,1.22],[0.84,1.16],[15,27]]))

def setup(s,r):
    global _NUCLEI
    _NUCLEI=np.random.default_rng(83700+r).uniform(0,32,(40,2))
    return _cstr_one if s==1 else _phase_field_one

def generate(s,r):
    solve=setup(s,r)
    B,C=bounds(s)
    def lhs(b,n,j):
        return qmc.scale(qmc.LatinHypercube(5,seed=412000+100*s+2*r+j).random(n),*b.T)
    tr=lhs(C,120,0)
    pool=lhs(B,384,1)
    delta=.035*np.ptp(B,axis=1)
    te=pool[np.any((pool<C[:,0]-delta)|(pool>C[:,1]+delta),axis=1)][:48]
    assert len(te)==48
    X=np.vstack((tr,te))
    Y=np.array([solve(x) for x in X])
    assert np.isfinite(Y).all()
    df=pd.DataFrame(np.c_[X,Y],columns=['x'+str(i+1) for i in range(5)]+['y'+str(i+1) for i in range(Y.shape[1])])
    df.insert(0,'split',['train']*120+['test']*48)
    Path('data').mkdir(exist_ok=True)
    df.to_csv('data/D%d_%d.csv'%(s,r),index=False)
    print(s,r,len(df),flush=True)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        jobs=[ex.submit(generate,s,r) for s in (6,1) for r in range(4)]
        for j in jobs: j.result()
