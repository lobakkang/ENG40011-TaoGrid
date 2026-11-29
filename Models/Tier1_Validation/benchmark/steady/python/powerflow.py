"""Version 1.6 four-conductor radial steady-state power flow.

All arrays retain the v1.5 shapes.  A house's ``supply`` and ``pv`` records
describe one physical service and one physical inverter; no rating is ever
multiplied by the number of phases.  Indices 0, 1, 2 denote A, B, C.
"""
import json
from pathlib import Path
import numpy as np
try:
    from numba import njit, prange, set_num_threads, get_num_threads
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        return lambda fn: fn


PHASE = np.exp(2j * np.pi * np.array([0, -1 / 3, 1 / 3]))
ALPHA = np.exp(2j * np.pi / 3)


def _phase(value):
    if value in (0, 1, 2):
        return int(value)
    if isinstance(value, str) and value.upper() in ('A', 'B', 'C'):
        return 'ABC'.index(value.upper())
    raise ValueError('phase must be A/B/C or 0/1/2')


class Network:
    def __init__(self, config):
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text(encoding='utf-8'))
        self.config = config
        es, hs = config['edges'], config['houses']
        self.edges, self.houses = len(es), len(hs)
        if not es or not hs:
            raise ValueError('Empty circuit or household set')
        self.parent = np.asarray([e['parent'] for e in es], int)
        self.child = np.asarray([e['child'] for e in es], int)
        if sorted(self.child.tolist()) != list(range(1, self.edges + 1)):
            raise ValueError('Every non-source node needs one incoming edge')
        self.incoming = np.empty(self.edges + 1, int)
        self.incoming[0] = -1
        for k, ch in enumerate(self.child):
            self.incoming[ch] = k
            if self.parent[k] < 0 or self.parent[k] >= ch:
                raise ValueError('Edges must be ordered parent before child')
        self.hnode = np.asarray([h['node'] for h in hs], int)
        if np.any((self.hnode < 1) | (self.hnode > self.edges)) or len(set(self.hnode)) != self.houses:
            raise ValueError('Each physical household needs a distinct service node')
        self.R = np.asarray([e['R_ohm'] for e in es], float)
        self.X = np.asarray([e['X_ohm'] for e in es], float)
        if self.R.shape != (self.edges, 4, 4) or self.X.shape != self.R.shape or not np.isfinite(self.R).all() or not np.isfinite(self.X).all():
            raise ValueError('Each edge needs a finite 4 x 4 impedance')
        self.Z = self.R + 1j * self.X
        self.source = np.r_[config['source_line_V'] / np.sqrt(3) * PHASE, 0j]
        self.phase_rating = np.asarray([e.get('phase_rating_A', np.inf) for e in es], float)
        self.neutral_qualification = np.asarray([e.get('neutral_qualification_A', np.inf) for e in es], float)
        self.kinds = np.asarray([e.get('kind', '') for e in es])
        self.supply_phases = []
        self.pv_phases = []
        self.pv_ac_W = np.empty(self.houses)
        self.pv_max_phase_A = np.empty(self.houses)
        self.pv_model = []
        default_pv = config.get('pv', {})
        for k, h in enumerate(hs):
            supply = h.get('supply', 'three_phase')
            if isinstance(supply, dict):
                supply = supply.get('phases', supply.get('type', 'three_phase'))
            if supply in ('single_phase', 'single', 1):
                self.supply_phases.append((_phase(h.get('phase', 'A')),))
            elif supply in ('three_phase', 'three', 3):
                self.supply_phases.append((0, 1, 2))
            else:
                raise ValueError(f'Invalid house {k} supply')
            pv = h.get('pv', default_pv)
            if pv is None:
                pv = {}
            phases = pv.get('phases', pv.get('supply', 'three_phase'))
            if phases in ('single_phase', 'single', 1):
                pph = (_phase(pv.get('phase', h.get('phase', 'A'))),)
            elif phases in ('three_phase', 'three', 3):
                pph = (0, 1, 2)
            elif phases in ('none', 0):
                pph = ()
            else:
                raise ValueError(f'Invalid house {k} PV phases')
            if any(ph not in self.supply_phases[-1] for ph in pph):
                raise ValueError(f'House {k} PV phase is absent from supply')
            self.pv_phases.append(pph)
            self.pv_ac_W[k] = float(pv.get('AC_W', 0))
            self.pv_max_phase_A[k] = float(pv.get('max_phase_A', 0))
            self.pv_model.append(pv.get('model', 'unspecified'))
        if np.any(self.pv_ac_W < 0) or np.any(self.pv_max_phase_A < 0) or not np.isfinite(self.pv_ac_W).all() or not np.isfinite(self.pv_max_phase_A).all():
            raise ValueError('PV ratings must be finite and nonnegative')


def prepare_inputs(config, P_W, Q_var, pv_available_W, options=None):
    c = config if isinstance(config, Network) else Network(config)
    opt = {} if options is None else dict(options)
    if c.config.get('explicit_neutral', True) is not True or opt.get('explicit_neutral', True) is not True:
        raise ValueError('v1.6 requires an explicit neutral conductor')
    p = np.asarray(P_W, float)
    q = np.asarray(Q_var, float)
    pv = np.asarray(pv_available_W, float)
    if p.ndim == 2:
        p = p[None]
    if q.ndim == 2:
        q = q[None]
    if pv.ndim == 1:
        pv = pv[None]
    if p.ndim != 3 or p.shape[1:] != (c.houses, 3):
        raise ValueError('P_W must have N x 3 or T x N x 3 shape')
    t = p.shape[0]
    try:
        q = np.broadcast_to(q, p.shape).copy()
        pv = np.broadcast_to(pv, (t, c.houses)).copy()
    except ValueError as exc:
        raise ValueError('Q_var/PV dimensions disagree with P_W') from exc
    if np.any(p < 0) or np.any(pv < 0) or not all(np.isfinite(a).all() for a in (p, q, pv)):
        raise ValueError('Finite nonnegative load/PV and finite Q required')
    for h, allowed in enumerate(c.supply_phases):
        if any(np.any(p[:, h, ph] != 0) or np.any(q[:, h, ph] != 0) for ph in set(range(3)) - set(allowed)):
            raise ValueError(f'House {h} load on disconnected phase')
    ex = np.broadcast_to(np.asarray(opt.get('P_exponent', 0.), float), (t,)).copy()
    qex = np.broadcast_to(np.asarray(opt.get('Q_exponent', 0.), float), (t,)).copy()
    source = np.asarray(opt.get('source_phasors', c.source), complex)
    if source.shape == (4,):
        source = np.broadcast_to(source, (t, 4)).copy()
    if source.shape != (t, 4) or not np.isfinite(source).all():
        raise ValueError('source_phasors must be 4 or T x 4 finite complex values')
    tol = float(opt.get('tolerance_V', 1e-10))
    maxiter = int(opt.get('max_iter', 500))
    minv = float(opt.get('min_voltage_V', 1.))
    vref = float(opt.get('load_reference_V', c.config['load_reference_V']))
    if tol <= 0 or maxiter < 1 or minv <= 0 or vref <= 0 or not np.isfinite(ex).all() or not np.isfinite(qex).all():
        raise ValueError('Invalid solver option')
    return c, p, q, pv, source, ex, qex, tol, maxiter, minv, vref


def injections(c, v, p, q, available, pex, qex, minv, vref):
    inj = np.zeros((c.edges + 1, 4), complex)
    usedp = np.zeros((c.houses, 3))
    usedq = np.zeros((c.houses, 3))
    actual = np.zeros(c.houses)
    for h, node in enumerate(c.hnode):
        u = v[node, :3] - v[node, 3]
        for ph in c.supply_phases[h]:
            if abs(u[ph]) < minv:
                raise ValueError('LOW_VOLTAGE: algebraic load domain below minimum')
            usedp[h, ph] = p[h, ph] * (abs(u[ph]) / vref) ** pex
            usedq[h, ph] = q[h, ph] * (abs(u[ph]) / vref) ** qex
            current = np.conj((usedp[h, ph] + 1j * usedq[h, ph]) / u[ph])
            inj[node, ph] += current
            inj[node, 3] -= current
        pp = c.pv_phases[h]
        if not pp:
            continue
        if len(pp) == 1:
            ph = pp[0]
            if abs(u[ph]) < minv:
                raise ValueError('LOW_VOLTAGE: PV terminal below minimum')
            ac = min(available[h], c.pv_ac_W[h], abs(u[ph]) * c.pv_max_phase_A[h])
            ipv = np.conj(ac / u[ph])
            inj[node, ph] -= ipv
            inj[node, 3] += ipv
        else:
            up = (u[0] + ALPHA * u[1] + ALPHA**2 * u[2]) / 3
            if abs(up) < minv:
                raise ValueError('LOW_POSITIVE_SEQUENCE_VOLTAGE: PV reference below minimum')
            ac = min(available[h], c.pv_ac_W[h], 3 * abs(up) * c.pv_max_phase_A[h])
            ipv = PHASE * np.conj(ac / (3 * up))
            inj[node, :3] -= ipv
            inj[node, 3] += ipv.sum()
        actual[h] = ac
    return inj, usedp, usedq, actual


def report(c, v, i, actual, usedp, usedq, iterations, source):
    loss = np.einsum('tea,eab,teb->t', np.conj(i), c.R, i).real
    root_i = i[:, c.parent == 0].sum(axis=1)
    core = float(c.config['transformer']['P0_W'])
    grid = (source * np.conj(root_i)).sum(axis=1).real + core
    balance = grid + actual.sum(axis=1) - usedp.sum(axis=(1, 2)) - loss - core
    u = v[:, 1:, :3] - v[:, 1:, 3, None]
    pos = (u[:, :, 0] + ALPHA * u[:, :, 1] + ALPHA**2 * u[:, :, 2]) / 3
    neg = (u[:, :, 0] + ALPHA**2 * u[:, :, 1] + ALPHA * u[:, :, 2]) / 3
    vuf = 100 * np.abs(neg / pos)
    hu = np.abs(v[:, c.hnode, :3] - v[:, c.hnode, 3, None])
    ia = np.abs(i)
    loading = ia[:, :, :3] / c.phase_rating[None, :, None]
    neutral_domain = ia[:, :, 3] / c.neutral_qualification[None, :]
    # Keep the v1.5 low-side criterion, and disclose source-side VA too.
    root_edges = np.flatnonzero(c.parent == 0)
    low_txs = np.zeros(len(v))
    for edge in root_edges:
        node = c.child[edge]
        low_txs += np.abs((v[:, node, :3] - v[:, node, 3, None]) * np.conj(i[:, edge, :3])).sum(axis=1)
    source_txs = np.abs((source[:, :3] - source[:, 3, None]) * np.conj(root_i[:, :3])).sum(axis=1)
    limits = c.config.get('voltage_limits_V', (216, 252))
    connected = np.zeros((c.houses, 3), bool)
    for h, phases in enumerate(c.supply_phases):
        connected[h, list(phases)] = True
    voltage_pass = (((hu >= limits[0] - 1e-8) & (hu <= limits[1] + 1e-8)) | ~connected[None]).all(axis=(1, 2))
    status = dict(voltage_ok=voltage_pass,
                  phase_capacity_ok=(loading <= 1 + 1e-9).all(axis=(1, 2)),
                  transformer_ok=low_txs <= c.config['transformer']['rating_VA'] + 1e-6,
                  VUF_research_ok=(vuf <= c.config.get('VUF_research_limit_percent', np.inf) + 1e-8).all(axis=1),
                  neutral_thermal_domain_ok=(neutral_domain < 1).all(axis=1), protection_assessed=False)
    return dict(node_voltage=v, edge_current=i, house_voltage_RMS=hu, pv_actual_W=actual,
                load_actual_W=usedp, reactive_actual_var=usedq, loss_W=loss, grid_W=grid,
                power_balance_W=balance, iterations=iterations, VUF_percent=vuf,
                phase_loading=loading, neutral_domain_ratio=neutral_domain,
                transformer_VA=low_txs, transformer_low_side_VA=low_txs,
                transformer_source_side_VA=source_txs, status=status)


def solve_reference(config, P_W, Q_var, pv_available_W, options=None):
    c, p, q, pv, src, pex, qex, tol, maxiter, minv, vref = prepare_inputs(config, P_W, Q_var, pv_available_W, options)
    nt, nn, ne = len(p), c.edges + 1, c.edges
    vv = np.empty((nt, nn, 4), complex)
    ii = np.empty((nt, ne, 4), complex)
    ap = np.empty((nt, c.houses))
    lp = np.empty((nt, c.houses, 3))
    lq = np.empty_like(lp)
    nit = np.zeros(nt, int)
    for t in range(nt):
        v = np.broadcast_to(src[t], (nn, 4)).copy()
        for step in range(maxiter):
            inj, _, _, _ = injections(c, v, p[t], q[t], pv[t], pex[t], qex[t], minv, vref)
            acc = inj.copy()
            branch = np.empty((ne, 4), complex)
            for e in range(ne - 1, -1, -1):
                branch[e] = acc[c.child[e]]
                acc[c.parent[e]] += branch[e]
            newv = np.empty_like(v)
            newv[0] = src[t]
            for e in range(ne):
                newv[c.child[e]] = newv[c.parent[e]] - c.Z[e] @ branch[e]
            if np.max(np.abs(newv - v)) < tol:
                v = newv
                nit[t] = step + 1
                break
            v = newv
        if nit[t] == 0:
            raise ValueError('NONCONVERGENCE: radial iteration limit')
        inj, lp[t], lq[t], ap[t] = injections(c, v, p[t], q[t], pv[t], pex[t], qex[t], minv, vref)
        acc = inj.copy()
        for e in range(ne - 1, -1, -1):
            branch[e] = acc[c.child[e]]
            acc[c.parent[e]] += branch[e]
        vv[t], ii[t] = v, branch
    return report(c, vv, ii, ap, lp, lq, nit, src)


@njit(cache=True)
def _compiled_sweep(parent, child, hnode, z, p, q, pv, source, pex, qex,
                    connected, pvkind, pvphase, pvmax, imax, tol, maxiter, minv, vref):
    nt, nh, _ = p.shape
    ne = len(parent)
    nn = ne + 1
    vv = np.empty((nt, nn, 4), np.complex128)
    ii = np.empty((nt, ne, 4), np.complex128)
    ap = np.empty((nt, nh), np.float64)
    lp = np.zeros((nt, nh, 3), np.float64)
    lq = np.zeros((nt, nh, 3), np.float64)
    nit = np.zeros(nt, np.int64)
    a = np.exp(2j * np.pi / 3)
    phase = np.array([1 + 0j, a * a, a])
    for t in range(nt):
        v = np.empty((nn, 4), np.complex128)
        for node in range(nn):
            v[node] = source[t]
        for step in range(maxiter):
            inj = np.zeros((nn, 4), np.complex128)
            for h in range(nh):
                node = hnode[h]
                u = v[node, :3] - v[node, 3]
                for ph in range(3):
                    if connected[h, ph]:
                        if abs(u[ph]) < minv:
                            raise ValueError('LOW_VOLTAGE: algebraic load domain below minimum')
                        lp[t, h, ph] = p[t, h, ph] * (abs(u[ph]) / vref) ** pex[t]
                        lq[t, h, ph] = q[t, h, ph] * (abs(u[ph]) / vref) ** qex[t]
                        cur = np.conj((lp[t, h, ph] + 1j * lq[t, h, ph]) / u[ph])
                        inj[node, ph] += cur
                        inj[node, 3] -= cur
                ac = 0.
                if pvkind[h] == 1:
                    ph = pvphase[h]
                    if abs(u[ph]) < minv:
                        raise ValueError('LOW_VOLTAGE: PV terminal below minimum')
                    ac = min(pv[t, h], pvmax[h], abs(u[ph]) * imax[h])
                    cur = np.conj(ac / u[ph])
                    inj[node, ph] -= cur
                    inj[node, 3] += cur
                elif pvkind[h] == 3:
                    up = (u[0] + a * u[1] + a * a * u[2]) / 3
                    if abs(up) < minv:
                        raise ValueError('LOW_POSITIVE_SEQUENCE_VOLTAGE: PV reference below minimum')
                    ac = min(pv[t, h], pvmax[h], 3 * abs(up) * imax[h])
                    fac = np.conj(ac / (3 * up))
                    for ph in range(3):
                        cur = phase[ph] * fac
                        inj[node, ph] -= cur
                        inj[node, 3] += cur
                ap[t, h] = ac
            acc = inj.copy()
            branch = np.empty((ne, 4), np.complex128)
            for e in range(ne - 1, -1, -1):
                branch[e] = acc[child[e]]
                acc[parent[e]] += branch[e]
            newv = np.empty_like(v)
            newv[0] = source[t]
            for e in range(ne):
                for ph in range(4):
                    drop = 0j
                    for other in range(4):
                        drop += z[e, ph, other] * branch[e, other]
                    newv[child[e], ph] = newv[parent[e], ph] - drop
            error = np.max(np.abs(newv - v))
            v = newv
            if error < tol:
                nit[t] = step + 1
                break
        if nit[t] == 0:
            raise ValueError('NONCONVERGENCE: radial iteration limit')
        # One final current evaluation at the reported voltages.  The
        # iteration-current difference is bounded by convergence tolerance.
        inj = np.zeros((nn, 4), np.complex128)
        for h in range(nh):
            node = hnode[h]
            u = v[node, :3] - v[node, 3]
            for ph in range(3):
                if connected[h, ph]:
                    lp[t, h, ph] = p[t, h, ph] * (abs(u[ph]) / vref) ** pex[t]
                    lq[t, h, ph] = q[t, h, ph] * (abs(u[ph]) / vref) ** qex[t]
                    cur = np.conj((lp[t, h, ph] + 1j * lq[t, h, ph]) / u[ph])
                    inj[node, ph] += cur
                    inj[node, 3] -= cur
            ac = 0.
            if pvkind[h] == 1:
                ph = pvphase[h]
                ac = min(pv[t, h], pvmax[h], abs(u[ph]) * imax[h])
                cur = np.conj(ac / u[ph])
                inj[node, ph] -= cur
                inj[node, 3] += cur
            elif pvkind[h] == 3:
                up = (u[0] + a * u[1] + a * a * u[2]) / 3
                ac = min(pv[t, h], pvmax[h], 3 * abs(up) * imax[h])
                fac = np.conj(ac / (3 * up))
                for ph in range(3):
                    cur = phase[ph] * fac
                    inj[node, ph] -= cur
                    inj[node, 3] += cur
            ap[t, h] = ac
        acc = inj.copy()
        for e in range(ne - 1, -1, -1):
            branch[e] = acc[child[e]]
            acc[parent[e]] += branch[e]
        vv[t] = v
        ii[t] = branch
    return vv, ii, ap, lp, lq, nit


def solve(config, P_W, Q_var, pv_available_W, options=None):
    """Compiled single-thread numeric solve with the v1.5 public API."""
    if not NUMBA_AVAILABLE:
        return solve_reference(config, P_W, Q_var, pv_available_W, options)
    c, p, q, pv, src, pex, qex, tol, maxiter, minv, vref = prepare_inputs(config, P_W, Q_var, pv_available_W, options)
    connected = np.zeros((c.houses, 3), np.bool_)
    kind = np.zeros(c.houses, np.int64)
    phase = np.zeros(c.houses, np.int64)
    for h in range(c.houses):
        connected[h, list(c.supply_phases[h])] = True
        kind[h] = len(c.pv_phases[h])
        if kind[h] == 1:
            phase[h] = c.pv_phases[h][0]
    vv, ii, ap, lp, lq, nit = _compiled_sweep(
        c.parent, c.child, c.hnode, c.Z, np.ascontiguousarray(p),
        np.ascontiguousarray(q), np.ascontiguousarray(pv), np.ascontiguousarray(src),
        pex, qex, connected, kind, phase, c.pv_ac_W, c.pv_max_phase_A,
        tol, maxiter, minv, vref)
    return report(c, vv, ii, ap, lp, lq, nit, src)


@njit(cache=True, parallel=True)
def _parallel_sweep(parent, child, hnode, z, p, q, pv, source, pex, qex,
                    connected, pvkind, pvphase, pvmax, imax, tol, maxiter, minv, vref):
    """Parallel independent times; original serial point equations are reused."""
    nt, nh, _ = p.shape
    vv=np.empty((nt,len(parent)+1,4),np.complex128)
    ii=np.empty((nt,len(parent),4),np.complex128)
    ap=np.empty((nt,nh),np.float64)
    lp=np.empty((nt,nh,3),np.float64);lq=np.empty_like(lp)
    nit=np.empty(nt,np.int64)
    for t in prange(nt):
        a,b,c,d,e,f=_compiled_sweep(parent,child,hnode,z,p[t:t+1],q[t:t+1],pv[t:t+1],source[t:t+1],pex[t:t+1],qex[t:t+1],connected,pvkind,pvphase,pvmax,imax,tol,maxiter,minv,vref)
        vv[t]=a[0];ii[t]=b[0];ap[t]=c[0];lp[t]=d[0];lq[t]=e[0];nit[t]=f[0]
    return vv,ii,ap,lp,lq,nit


def solve_parallel(config, P_W, Q_var, pv_available_W, options=None):
    """Compiled single-thread numeric solve with the v1.5 public API."""
    if not NUMBA_AVAILABLE:
        return solve_reference(config, P_W, Q_var, pv_available_W, options)
    set_num_threads(min(4, get_num_threads()))
    c, p, q, pv, src, pex, qex, tol, maxiter, minv, vref = prepare_inputs(config, P_W, Q_var, pv_available_W, options)
    connected = np.zeros((c.houses, 3), np.bool_)
    kind = np.zeros(c.houses, np.int64)
    phase = np.zeros(c.houses, np.int64)
    for h in range(c.houses):
        connected[h, list(c.supply_phases[h])] = True
        kind[h] = len(c.pv_phases[h])
        if kind[h] == 1:
            phase[h] = c.pv_phases[h][0]
    vv, ii, ap, lp, lq, nit = _parallel_sweep(
        c.parent, c.child, c.hnode, c.Z, np.ascontiguousarray(p),
        np.ascontiguousarray(q), np.ascontiguousarray(pv), np.ascontiguousarray(src),
        pex, qex, connected, kind, phase, c.pv_ac_W, c.pv_max_phase_A,
        tol, maxiter, minv, vref)
    return report(c, vv, ii, ap, lp, lq, nit, src)
