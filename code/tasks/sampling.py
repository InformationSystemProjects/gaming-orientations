"""Marginal posterior sampling for the rare-purchase random-intercept logit."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


from numba import njit


@njit(nogil=True)
def _likelihood(eta, y, bounds, nodes, log_weights, sd, gradient, adaptive, per_player=None):
    total, scale_score = 0.0, 0.0
    scores = np.zeros(len(y))
    node_logs = np.empty(len(nodes))
    for player in range(len(bounds) - 1):
        first, last = bounds[player], bounds[player + 1]
        center, width = 0.0, 1.0
        if adaptive:
            # Center the quadrature at the player's conditional posterior mode.
            for _ in range(20):
                score, curvature = -center, 1.0
                for row in range(first, last):
                    p = 1 / (1 + np.exp(-(eta[row] + sd * center)))
                    score += sd * (y[row] - p)
                    curvature += sd**2 * p * (1 - p)
                change = score / curvature
                if abs(change) < 1e-8:
                    break
                center += max(-2.0, min(change, 2.0))
            width = 1 / np.sqrt(curvature)
        for j in range(len(nodes)):
            z = center + width * nodes[j]
            contribution = log_weights[j] + np.log(width) + 0.5 * (nodes[j]**2 - z**2)
            random = sd * z
            for row in range(first, last):
                signed_eta = (1 - 2*y[row]) * (eta[row] + random)
                contribution -= max(0.0, signed_eta) + np.log1p(np.exp(-abs(signed_eta)))
            node_logs[j] = contribution
        peak = node_logs.max()
        posterior_nodes = np.exp(node_logs - peak)
        normalizer = posterior_nodes.sum()
        total += peak + np.log(normalizer)
        if per_player is not None:
            per_player[player] = peak + np.log(normalizer)
        if gradient:
            for j in range(len(nodes)):
                prob = posterior_nodes[j] / normalizer
                random = sd * (center + width * nodes[j])
                for row in range(first, last):
                    s = eta[row] + random
                    score = prob * (y[row] - 1 / (1 + np.exp(-s)))
                    scores[row] += score
                    scale_score += score * random
    return total, scores, scale_score


def _objective(x, y, groups, order, adaptive, prior_scale=1.0):
    indices = np.argsort(groups, kind="stable")
    x = np.ascontiguousarray(x[indices])
    y = y[indices]
    bounds = np.r_[0, np.cumsum(np.bincount(groups))]
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    nodes, log_weights = np.sqrt(2) * nodes, np.log(weights / np.sqrt(np.pi))
    prior = np.r_[1 / 2.5**2, np.ones(x.shape[1]-1)] / prior_scale**2

    def evaluate(parameters, gradient):
        beta, log_sd = parameters[:-1], parameters[-1]
        sd = np.exp(log_sd)
        if not np.isfinite(sd) or sd > 30:
            return (np.inf, np.zeros_like(parameters)) if gradient else np.inf
        log_likelihood, beta_score, scale_score = _likelihood(x @ beta, y, bounds, nodes, log_weights, sd, gradient, adaptive)
        log_prior = -0.5 * ((beta**2) @ prior + sd**2/prior_scale**2) + log_sd
        if gradient:
            return -log_likelihood - log_prior, -np.r_[x.T @ beta_score - prior * beta, scale_score + 1 - sd**2/prior_scale**2]
        return -log_likelihood - log_prior
    return evaluate


def fit_chain(x, y, group, seed, warmup, draws, adaptive=False, quadrature_orders=(28, 44), prior_scale=1.0):
    """Independence Metropolis on the Gaussian-quadrature marginal posterior."""
    rng = np.random.default_rng(seed)
    with threadpool_limits(limits=1):
        low_order, high_order = quadrature_orders
        objective = _objective(x, y, group, low_order, adaptive, prior_scale)
        target = _objective(x, y, group, high_order, adaptive, prior_scale)
        start = np.zeros(x.shape[1] + 1)
        start[0] = np.log(y.mean() / (1 - y.mean()))
        mode = minimize(lambda theta: objective(theta, True), start, method="L-BFGS-B", jac=True,
                        options={"ftol": 1e-11, "gtol": 1e-5, "maxiter": 600})
        if not mode.success:
            raise RuntimeError(f"Quadrature posterior optimization failed: {mode.message}")
        center = mode.x
        gradient = np.eye(len(center)) * 1e-4
        hessian = np.column_stack([(objective(center + shift, True)[1] - objective(center - shift, True)[1])
                                   / 2e-4 for shift in gradient])
        precision = np.linalg.cholesky((hessian + hessian.T) / 2)
        dof = 12
        dimension = len(center)
        current = center.copy()
        origin = target(current, False)
        boundary = center[-1] < -3.
        log_weight = 0.5 if boundary else 0.0
        saved = np.empty((draws, dimension))
        kept = 0
        sensitivity = 0.0
        for i in range(warmup + draws):
            standard = rng.normal(size=dimension) / np.sqrt(rng.chisquare(dof) / dof)
            candidate = center + solve_triangular(precision.T, standard, check_finite=False)
            if boundary:
                # At a near-zero SD, propose the SD on its natural scale.
                # The target includes the Jacobian for a log SD.
                normal=rng.normal(size=dimension-1)
                ratio=abs(rng.normal())
                candidate[:-1]=center[:-1]+np.linalg.solve(precision[:-1,:-1].T,normal)
                candidate[-1]=center[-1]+np.log(ratio)
            posterior_delta = origin - target(candidate, False)
            candidate_weight = posterior_delta + (dof + dimension) / 2 * np.log1p(standard @ standard / dof)
            if boundary:
                candidate_weight=posterior_delta+.5*(normal@normal+ratio**2)-np.log(ratio)
            if np.log(rng.uniform()) < candidate_weight - log_weight:
                current, log_weight = candidate, candidate_weight
                kept += int(i >= warmup)
            if i >= warmup:
                saved[i - warmup] = np.r_[current[:-1], np.exp(current[-1])]
                if i % 200 == 0:
                    sensitivity = max(sensitivity, abs(objective(current, False) - target(current, False)))
        return saved, {"acceptance_rate": kept / draws, f"max_log_density_{low_order}_vs_{high_order}_nodes": sensitivity}

# Integrate both the random intercepts and the fixed effects before sampling
# log SDs. This avoids the slow variance mixing of centered Gibbs updates.
def fit_gaussian(x,y,group,seed,warmup=1000,draw_count=3000,prior_scale=1.0):
    rng=np.random.default_rng(seed)
    z=np.column_stack([x,y]);g=z.T@z
    h=np.bincount(group);unique,freq=np.unique(h,return_counts=True)
    s=np.column_stack([np.bincount(group,col) for col in z.T])
    a=np.stack([s[h==n].T@s[h==n] for n in unique])
    prior=np.diag([1/2.5**2]+[1.]*(x.shape[1]-1))/prior_scale**2
    def energy(t,conditional=False):
        if np.max(t)>8 or np.min(t)<-22:return np.inf
        v,e=np.exp(2*t)
        q=(g-np.einsum('i,ijk->jk',v/(e+unique*v),a))/e
        l=np.linalg.cholesky(q[:-1,:-1]+prior)
        u=np.linalg.solve(l,q[:-1,-1])
        if conditional:return np.linalg.solve(l.T,u+rng.normal(size=len(u)))
        return .5*(len(y)*np.log(e)+freq@np.log1p(unique*v/e)+q[-1,-1]-u@u+(v+e)/prior_scale**2)+np.log(l.diagonal()).sum()-t.sum()
    point=minimize(energy,[-1.,0.],method='Nelder-Mead',options={'xatol':1.e-7}).x
    h0=.0001;eye=np.eye(2)*h0
    H=np.array([[(energy(point+i+j)-energy(point+i-j)-energy(point-i+j)+energy(point-i-j))/(4*h0**2) for i in eye] for j in eye])
    L=np.linalg.cholesky(H)
    theta=point.copy();last=0.;base=energy(point);draws=[]
    for i in range(warmup+draw_count):
        r=rng.normal(size=2)/np.sqrt(rng.chisquare(5)/5)
        cand=point+np.linalg.solve(L.T,r)
        val=base-energy(cand)+3.5*np.log1p(r@r/5)
        if np.log(rng.random())<val-last:theta,last=cand,val
        if i>=warmup:draws.append(np.r_[energy(theta,True),np.exp(theta)])
    return np.array(draws)


def player_loglik(x,y,groups,draws,binary):
    """Marginal log likelihood by player, integrating one intercept per player."""
    idx=np.argsort(groups,kind="stable")
    x,y=np.ascontiguousarray(x[idx]),np.ascontiguousarray(y[idx])
    n=np.bincount(groups)
    bounds=np.r_[0,n.cumsum()]
    if binary:
        nodes,weights=np.polynomial.hermite.hermgauss(22)
        nodes,logw=np.sqrt(2)*nodes,np.log(weights/np.sqrt(np.pi))
    for b in draws:
        if binary:
            ll=np.empty(len(n))
            total=_likelihood(x@b[:-1],y,bounds,nodes,logw,b[-1],False,True,ll)[0]
            np.testing.assert_allclose(ll.sum(),total,rtol=1e-9)
        else:
            v,e=b[-2:]**2
            r=y-x@b[:-2]
            sr=np.add.reduceat(r,bounds[:-1])
            ss=np.add.reduceat(r*r,bounds[:-1])
            ll=-.5*(n*np.log(2*np.pi*e)+np.log1p(n*v/e)+(ss-sr**2*v/(e+n*v))/e)
        yield ll

def player_waic(x,y,groups,draws,binary):
    """WAIC on the deviance scale, using each player's joint history as a unit."""
    params,repeats=np.unique(draws,axis=0,return_counts=True)
    n=int(groups.max()+1)
    lp=np.full(n,-np.inf)
    mean=np.zeros(n)
    m2=np.zeros(n)
    count=0
    for ll,w in zip(player_loglik(x,y,groups,params,binary),repeats):
        lp=np.logaddexp(lp,ll+np.log(w))
        count+=w
        delta=ll-mean
        mean+=delta*(w/count)
        m2+=w*delta*(ll-mean)
    penalty=m2/count
    return -2*(lp-np.log(count)-penalty).sum(),int((penalty>.4).sum()),penalty.max()
