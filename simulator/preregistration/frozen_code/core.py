"""
Core cluster state + placement kernels (numba).

Cluster state (N nodes, up to G=8 GPUs each):
  cpu_free[N], mem_free[N]  (milli-cores / MiB)
  gfree[N,G]                (GPU milli free; 1000 = idle full GPU; slots >= ngpu unused)
  ngpu[N], tbit[N]          (#GPUs, GPU-type bitmask = 1<<type_id)
  cpu_cap[N]
  ntask[N]                  (#resident tasks)
  tag[N]                    (clustering tag of first resident, -1 if empty)
  node_end[N]               (predicted remaining lifetime (h) of the longest resident; 0 if empty)

Task: cpu, mem, num (#GPUs), milli (per-GPU milli for num==1, 1000 otherwise), mask (allowed GPU types, 0=any)

Task-type catalogue for fragmentation (FGD):  T_cpu, T_mem, T_num, T_milli, T_mask, and per-node-type
relevance lists so we only loop over types that can run on that GPU model.
"""
import numpy as np
from numba import njit

G = 16  # max GPUs per server (ASI XPU-E servers have 16)
BIG = 1e18

# policy ids
RANDOM, BESTFIT, DOTPROD, GPUPACK, GPUCLUST, FGD, LAVA, ASIRANK, PGFA, PGFAL = range(10)
POLICY_NAMES = {RANDOM: "Random-Fit", BESTFIT: "Best-Fit", DOTPROD: "Dot-Product (Tetris)",
                GPUPACK: "GPU-Packing", GPUCLUST: "GPU-Clustering", FGD: "FGD (ATC'23)",
                LAVA: "LAVA-style lifetime-aware (MLSys'25)", ASIRANK: "ASI-Rank packing+homog. (OSDI'26)",
                PGFA: "PGFA (ours)", PGFAL: "PGFA-L lifetime-led (ours, pre-registered)"}


@njit(cache=True)
def node_frag(cpu_free, mem_free, grow, ng, tbit, T_cpu, T_mem, T_num, T_milli, T_mask, T_p,
              rel, nrel, p_other):
    """FGD fragment measure F_n(M) of one node (in GPU-milli), with per-type relevance lists.
    Types that cannot use this GPU model contribute p_other * total_free."""
    total = 0
    full = 0
    partial = 0
    for g in range(ng):
        f = grow[g]
        total += f
        if f == 1000:
            full += 1
        else:
            partial += f
    if total == 0:
        return 0.0
    F = p_other * total
    for i in range(nrel):
        m = rel[i]
        p = T_p[m]
        if p == 0.0:
            continue
        if T_num[m] == 0 or T_cpu[m] > cpu_free or T_mem[m] > mem_free:
            F += p * total
        elif T_num[m] == 1 and T_milli[m] < 1000:
            s = 0
            for g in range(ng):
                if grow[g] < T_milli[m]:
                    s += grow[g]
            F += p * s
        else:
            if full < T_num[m]:
                F += p * total
            else:
                F += p * partial
    return F


@njit(cache=True)
def feasible(n, cpu, mem, num, milli, mask, cpu_free, mem_free, gfree, ngpu, tbit):
    if mask != 0 and (mask & tbit[n]) == 0:
        return False
    if cpu > cpu_free[n] or mem > mem_free[n]:
        return False
    if num == 0:
        return True
    ng = ngpu[n]
    if num == 1 and milli < 1000:
        for g in range(ng):
            if gfree[n, g] >= milli:
                return True
        return False
    c = 0
    for g in range(ng):
        if gfree[n, g] == 1000:
            c += 1
    return c >= num


@njit(cache=True)
def bestfit_gpu(n, milli, gfree, ngpu):
    """GPU with least free capacity that still fits a fractional request."""
    best = -1
    bv = 10**9
    for g in range(ngpu[n]):
        f = gfree[n, g]
        if f >= milli and f < bv:
            bv = f
            best = g
    return best


@njit(cache=True)
def apply_alloc(n, gsel, cpu, mem, num, milli, cpu_free, mem_free, gfree, ngpu, sign):
    """sign=+1 allocate, -1 release.  gsel: chosen GPU for fractional; for full GPUs we
    allocate the first `num` idle GPUs (returns bitmask of GPUs used so it can be released)."""
    cpu_free[n] -= sign * cpu
    mem_free[n] -= sign * mem
    used = 0
    if num == 0:
        return 0
    if num == 1 and milli < 1000:
        gfree[n, gsel] -= sign * milli
        return 1 << gsel
    return 0


@njit(cache=True)
def alloc_full(n, num, gfree, ngpu):
    used = 0
    c = 0
    for g in range(ngpu[n]):
        if c == num:
            break
        if gfree[n, g] == 1000:
            gfree[n, g] = 0
            used |= (1 << g)
            c += 1
    return used


@njit(cache=True)
def release_full(n, used, gfree, ngpu):
    for g in range(ngpu[n]):
        if (used >> g) & 1:
            gfree[n, g] = 1000


@njit(cache=True)
def choose(policy, cpu, mem, num, milli, mask, task_tag, task_life, flex_pen_vec,
           cpu_free, mem_free, gfree, ngpu, tbit, ttype, cpu_cap, ntask, tag, node_end,
           T_cpu, T_mem, T_num, T_milli, T_mask, T_p, rel, nrel, p_other, Fcache,
           beta, alpha, rnd):
    """Return (node, gpu) for a task under `policy`; node=-1 if infeasible everywhere.
    rnd: array of uniform random numbers, one per node (for random/tie-breaks)."""
    N = cpu_free.shape[0]
    best_n = -1
    best_g = -1
    best_s = BIG
    req_g = 0.0
    if num == 1 and milli < 1000:
        req_g = milli / 1000.0
    else:
        req_g = float(num)
    grow = np.empty(G, dtype=np.int64)
    for n in range(N):
        if not feasible(n, cpu, mem, num, milli, mask, cpu_free, mem_free, gfree, ngpu, tbit):
            continue
        ng = ngpu[n]
        gcap = 1000.0 * ng
        gtot = 0
        for g in range(ng):
            gtot += gfree[n, g]
        frac = (num == 1 and milli < 1000)
        # default GPU choice (best-fit GPU) for non-FGD policies
        g0 = bestfit_gpu(n, milli, gfree, ngpu) if frac else -1
        s = 0.0
        g_choice = g0
        if policy == RANDOM:
            s = rnd[n]
        elif policy == BESTFIT:
            s = (cpu_free[n] - cpu) / cpu_cap[n] + (gtot - req_g * 1000.0) / gcap + 1e-6 * rnd[n]
        elif policy == DOTPROD:
            d1 = cpu / cpu_cap[n]
            d2 = req_g * 1000.0 / gcap
            s = -(d1 * cpu_free[n] / cpu_cap[n] + d2 * gtot / gcap) + 1e-6 * rnd[n]
        elif policy == GPUPACK:
            # 0: fractional on a partially used GPU, 1: idle GPU on used node, 2: idle node
            if frac:
                f = gfree[n, g0]
                cls = 0 if f < 1000 else (1 if gtot < gcap else 2)
                s = cls * 1e4 + f + rnd[n] * 1e-3
            else:
                cls = 1 if gtot < gcap else 2
                s = cls * 1e4 + gtot / 1000.0 + rnd[n] * 1e-3
        elif policy == GPUCLUST:
            # prefer nodes already hosting the same request class, then empty nodes, then others
            cls = 0 if tag[n] == task_tag else (1 if ntask[n] == 0 else 2)
            s = cls * 1e4 + gtot / 1000.0 + rnd[n] * 1e-3
        elif policy == ASIRANK:
            # ASI SpotGPU non-preemptive ranking: packing + homogeneous co-location (job class)
            homo = 0.0 if (tag[n] == task_tag or ntask[n] == 0) else 1.0
            s = homo * 0.5 + (cpu_free[n] - cpu) / cpu_cap[n] + (gtot - req_g * 1000.0) / gcap + 1e-6 * rnd[n]
        elif policy == LAVA:
            # lifetime-aware: prefer hosts whose predicted end already covers this task (no extension),
            # best-fit among them; else minimal extension; empty hosts last.
            if ntask[n] == 0:
                cls = 2.0
                ext = task_life
            else:
                ext = task_life - node_end[n]
                cls = 0.0 if ext <= 0 else 1.0
                if ext < 0:
                    ext = 0.0
            s = cls * 1e4 + ext * 10.0 + (gtot - req_g * 1000.0) / gcap + 1e-6 * rnd[n]
        else:  # FGD or PGFA : fragmentation gradient
            Fb = Fcache[n]
            ttn = ttype[n]
            for g in range(ng):
                grow[g] = gfree[n, g]
            bestd = BIG
            bg = -1
            if frac:
                # try each distinct GPU that fits
                for g in range(ng):
                    f = gfree[n, g]
                    if f < milli:
                        continue
                    dup = False
                    for h in range(g):
                        if gfree[n, h] == f:
                            dup = True
                            break
                    if dup:
                        continue
                    grow[g] = f - milli
                    Fa = node_frag(cpu_free[n] - cpu, mem_free[n] - mem, grow, ng, tbit[n], T_cpu, T_mem,
                                   T_num, T_milli, T_mask, T_p, rel[ttn], nrel[ttn], p_other[ttn])
                    grow[g] = f
                    d = Fa - Fb
                    if d < bestd:
                        bestd = d
                        bg = g
            else:
                c = 0
                for g in range(ng):
                    if c == num:
                        break
                    if grow[g] == 1000:
                        grow[g] = 0
                        c += 1
                Fa = node_frag(cpu_free[n] - cpu, mem_free[n] - mem, grow, ng, tbit[n], T_cpu, T_mem,
                               T_num, T_milli, T_mask, T_p, rel[ttn], nrel[ttn], p_other[ttn])
                bestd = Fa - Fb
            g_choice = bg
            s = bestd / 1000.0
            if policy == FGD:
                s += 1e-6 * rnd[n]
            elif policy == PGFAL:
                # pre-registered (PREREG_heldout_v1.md, Sec. 2): LAVA keys first, fragmentation as tie-breaker
                if ntask[n] == 0:
                    cls = 2.0
                    ext = task_life
                else:
                    ext = task_life - node_end[n]
                    cls = 0.0 if ext <= 0 else 1.0
                    if ext < 0:
                        ext = 0.0
                s = cls * 1e4 + ext * 10.0 + (gtot - req_g * 1000.0) / gcap + 1e-5 * bestd / gcap + 1e-7 * rnd[n]
            else:
                # PGFA extra terms (all in "GPU" units)
                # (1) lifetime-alignment: predicted extension of the node's busy lifetime (log-hours)
                if beta > 0.0:
                    ne = node_end[n] if ntask[n] > 0 else 0.0
                    ext = np.log1p(task_life) - np.log1p(ne)
                    if ext < 0:
                        ext = 0.0
                    s += beta * ext * req_g
                # (2) type-scarcity for flexible (multi-type) tasks
                if alpha > 0.0:
                    s += alpha * flex_pen_vec[ttn] * req_g
                # (3) deterministic packing tie-break (instead of random): prefer fuller nodes
                s += 1e-4 * (gtot / gcap) + 1e-7 * rnd[n]
        if s < best_s:
            best_s = s
            best_n = n
            best_g = g_choice
    return best_n, best_g


@njit(cache=True)
def all_frag(cpu_free, mem_free, gfree, ngpu, tbit, ttype, T_cpu, T_mem, T_num, T_milli, T_mask, T_p,
             rel, nrel, p_other, out):
    N = cpu_free.shape[0]
    grow = np.empty(G, dtype=np.int64)
    for n in range(N):
        for g in range(ngpu[n]):
            grow[g] = gfree[n, g]
        t = ttype[n]
        out[n] = node_frag(cpu_free[n], mem_free[n], grow, ngpu[n], tbit[n], T_cpu, T_mem, T_num, T_milli,
                           T_mask, T_p, rel[t], nrel[t], p_other[t])
    return out


class Catalogue:
    """Task-type catalogue (the FGD 'target workload' M) with relevance lists per GPU type."""

    def __init__(self, cpu, mem, num, milli, mask, ntypes, keep_mass=0.995):
        self.cpu = np.asarray(cpu, np.int64)
        self.mem = np.asarray(mem, np.int64)
        self.num = np.asarray(num, np.int64)
        self.milli = np.asarray(milli, np.int64)
        self.mask = np.asarray(mask, np.int64)
        self.K = len(self.cpu)
        self.ntypes = ntypes
        rel = np.zeros((ntypes, self.K), np.int64)
        nrel = np.zeros(ntypes, np.int64)
        for t in range(ntypes):
            idx = [m for m in range(self.K) if self.mask[m] == 0 or (self.mask[m] >> t) & 1]
            rel[t, :len(idx)] = idx
            nrel[t] = len(idx)
        self.rel, self.nrel = rel, nrel

    def weights(self, p):
        """returns (T_p, p_other[ntypes]) for a popularity vector p (sums to 1)."""
        p = np.asarray(p, np.float64)
        p = p / p.sum()
        p_other = np.zeros(self.ntypes)
        for t in range(self.ntypes):
            p_other[t] = 1.0 - p[self.rel[t, :self.nrel[t]]].sum()
        p_other = np.clip(p_other, 0, 1)
        return p, p_other
