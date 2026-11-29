"""Exact causal replay copied from the audited development implementation."""
import math
import numpy as np
LN2=math.log(2.)

def sigmoid(x):
    return np.exp(-np.logaddexp(0., -np.asarray(x)))

def replay(q, p, r, u, outside, arm, rho=0.5):
    nll = np.empty_like(q)
    local_nll = np.empty_like(q)
    ratio = np.empty_like(q)
    ws = np.empty_like(q)
    vs = np.empty_like(q)
    correction = np.zeros(q.shape, dtype=bool)
    outer = 0.
    for d in range(len(q)):
        local = 0.
        for t in range(q.shape[1]):
            w, v = float(sigmoid(local)), float(sigmoid(outer))
            c = (max(0., 1. - (1.-rho) / max(w, 1e-300)) if arm == 'dynamic'
                 else rho if arm == 'fixed' else 0.)
            sr = math.exp(q[d, t] - p[d, t])
            if r[d, t] < c:
                correction[d, t] = True
                sr *= (c / r[d, t] if outside[d, t]
                       else (1. - c * u[d, t]) / (1. - r[d, t] * u[d, t]))
            mr = (1. - w) + w * sr
            hr = (1. - v) + v * mr
            local_nll[d, t] = q[d, t] - math.log(mr)
            nll[d, t] = q[d, t] - math.log(hr)
            ratio[d, t] = (1. - v) + v * ((1. - w) + w * max(r[d, t], c))
            ws[d, t], vs[d, t] = w, v
            local += math.log(sr)
            outer += math.log(mr)
    local_excess = (local_nll - q).sum(1)
    expected = LN2 - np.logaddexp(0., -local_excess.sum())
    assert abs((nll - q).sum() - expected) < 1e-8
    if arm != 'ordinary':
        assert ratio.min() >= rho - 1e-12
        assert (nll - q).sum(1).max() <= LN2 + 1e-8
    return dict(nll=nll, local_nll=local_nll, local_excess=local_excess,
                ratio=ratio, w=ws, v=vs, correction=correction)
