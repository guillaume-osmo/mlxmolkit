"""One thread per rigid pose. Preserve MLX's reduction order for dot products."""
from functools import lru_cache
import mlx.core as mx

_SOURCE = r"""
uint i = thread_position_in_grid.x;
bool valid = finite_trial[i];
float norm = 0;
for (uint k=0; k<6; ++k) {
    float v = gt[6*i+k];
    norm = max(norm, abs(v));
}
float a = step[i], slope = gd[i], energy = e[i];
bool armijo = et[i] <= energy + C1*a*slope;
bool wolfe = et[i] <= energy + (REL*abs(energy)+ABS_NOISE) && trial_dot[i] <= WOLFE*slope;
bool accept = !done[i] && valid && (armijo || wolfe);
bool reject = !done[i] && !accept;
bool store = accept && inv[i] > 0;
int count = min(M, nh[i] + int(store));
for (int j=0; j<M; ++j) {
    uint dst = i*M+j;
    bool insert = store && j==0;
    uint src = dst - uint(store && j>0);
    ro[dst] = insert ? inv[i] : rho[src];
    for (uint k=0; k<6; ++k) {
        uint t=6*i+k;
        so[6*dst+k] = insert ? xt[t]-x[t] : s[6*src+k];
        yo[6*dst+k] = insert ? gt[t]-g[t] : y[6*src+k];
    }
}
for (uint k=0; k<6; ++k) {
    uint t=6*i+k;
    xo[t] = accept ? xt[t] : x[t];
    go[t] = accept ? gt[t] : g[t];
}
eo[i] = accept ? et[i] : energy;
int it = iters[i]+int(accept);
io[i] = it;
bool converged = accept && norm <= TOL;
bool limit = accept && !converged && it >= MAX_IT;
int tries = reject ? ls[i]+1 : (accept ? 0 : ls[i]);
bool exhausted = reject && tries >= MAX_LS;
bool restart = exhausted && count>0;
bool failed = exhausted && count==0;
no[i] = restart ? 0 : count;
lo[i] = restart ? 0 : tries;
bool stop = done[i] || converged || limit || failed;
finished[i] = stop;
code[i] = converged ? 0 : (limit ? 1 : (failed ? 2 : status[i]));
need[i] = !stop && (accept || restart);

"""


@lru_cache(32)
def _kernel(c1, wolfe, rel, noise, tol):
    header = ''.join(f'constant float {name} = {float(value):.10e}f;\n'
                     for name, value in zip(('C1', 'WOLFE', 'REL', 'ABS_NOISE', 'TOL'),
                                            (c1, wolfe, rel, noise, tol)))
    return mx.fast.metal_kernel(
        name='pose_line_search',
        input_names='x e g s y rho nh gd step ls done status iters xt et gt inv trial_dot finite_trial'.split(),
        output_names='xo eo go so yo ro no lo finished code io need'.split(),
        source=_SOURCE, header=header)


def make_update(direction, max_iters, grad_tol, c1, wolfe_delta, rel, noise, eps, max_ls):
    kernel = _kernel(c1, 2*wolfe_delta-1, rel, noise, grad_tol)

    def update(x, e, g, s, y, rho, nh, d, gd, step, ls, done, status, iters, xt, et, gt):
        rows, m, _ = s.shape
        dy = gt-g
        sy = mx.sum((xt-x)*dy, axis=1)
        inv = mx.where(sy > eps*mx.sum(dy*dy, axis=1), 1.0/sy, 0.0)
        trial_dot = mx.sum(gt*d, axis=1)
        # Keep the safeguarded interpolation in MLX. Metal reassociation
        # here changed selected starts on the ALDH1 benchmark.
        denom = 2.0*(et-e-gd*step)
        valid = mx.isfinite(et) & mx.all(mx.isfinite(gt), axis=-1)
        aq = mx.where(valid & (denom>0), -gd*step*step/mx.maximum(denom, 1e-30), 0.1*step)
        bt = mx.clip(aq, 0.1*step, 0.5*step)
        state = [x, e, g, s, y, rho, nh, ls, done, status, iters]
        result = kernel(
            inputs=[x, e, g, s, y, rho, nh, gd, step, ls, done, status, iters,
                    xt, et, gt, inv, trial_dot, valid],
            template=[('M', m), ('MAX_IT', max_iters), ('MAX_LS', max_ls)],
            output_shapes=[v.shape for v in state]+[(rows,)],
            output_dtypes=[v.dtype for v in state]+[mx.bool_],
            grid=(rows, 1, 1), threadgroup=(min(rows, 128), 1, 1))
        x, e, g, s, y, rho, nh, ls, done, status, iters, need = result
        nd, slope, a, count = direction(g, s, y, rho, nh)
        d = mx.where(need[:, None], nd, d)
        gd = mx.where(need, slope, gd)
        nh = mx.where(need, count, nh)
        step = mx.where(done, 0.0, mx.where(need, a, bt))
        return x, e, g, s, y, rho, nh, d, gd, step, ls, done, status, iters
    return update
