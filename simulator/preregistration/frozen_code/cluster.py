import numpy as np
from core import (G, choose, all_frag, node_frag, alloc_full, release_full, bestfit_gpu,
                  FGD, PGFA, Catalogue)


class Cluster:
    def __init__(self, cpu_cap, mem_cap, ngpu, ttype, cat: Catalogue, seed=0):
        self.N = len(cpu_cap)
        self.cpu_cap = np.asarray(cpu_cap, np.float64)
        self.cpu_free = np.asarray(cpu_cap, np.int64).copy()
        self.mem_cap = np.asarray(mem_cap, np.int64)
        self.mem_free = self.mem_cap.copy()
        self.ngpu = np.asarray(ngpu, np.int64)
        self.ttype = np.asarray(ttype, np.int64)
        self.tbit = (np.int64(1) << self.ttype).astype(np.int64)
        self.gfree = np.full((self.N, G), -1, np.int64)
        for n in range(self.N):
            self.gfree[n, :self.ngpu[n]] = 1000
        self.ntask = np.zeros(self.N, np.int64)
        self.tag = np.full(self.N, -1, np.int64)
        self.node_end = np.zeros(self.N, np.float64)   # absolute predicted end time (h) of longest resident
        self.cat = cat
        self.total_gpu = float(self.ngpu.sum())
        self.rng = np.random.default_rng(seed)
        self.Fcache = np.zeros(self.N)
        self.flex_pen = np.zeros(cat.ntypes)
        self.set_weights(np.ones(cat.K))

    # ---------- fragmentation target workload ----------
    def set_weights(self, p):
        self.T_p, self.p_other = self.cat.weights(p)
        self.refresh_frag()

    def refresh_frag(self):
        c = self.cat
        all_frag(self.cpu_free, self.mem_free, self.gfree, self.ngpu, self.tbit, self.ttype, c.cpu, c.mem,
                 c.num, c.milli, c.mask, self.T_p, c.rel, c.nrel, self.p_other, self.Fcache)

    def _upd_frag(self, n):
        c = self.cat
        t = self.ttype[n]
        grow = self.gfree[n].copy()
        self.Fcache[n] = node_frag(self.cpu_free[n], self.mem_free[n], grow, self.ngpu[n], self.tbit[n], c.cpu,
                                   c.mem, c.num, c.milli, c.mask, self.T_p, c.rel[t], c.nrel[t],
                                   self.p_other[t])

    # ---------- placement ----------
    def schedule(self, policy, cpu, mem, num, milli, mask, task_tag=-1, life_rem=0.0, now=0.0,
                 beta=0.0, alpha=0.0):
        """life_rem: predicted remaining lifetime (h) of the task."""
        c = self.cat
        rnd = self.rng.random(self.N)
        node_rem = np.maximum(self.node_end - now, 0.0)
        n, g = choose(policy, cpu, mem, num, milli, mask, task_tag, life_rem, self.flex_pen,
                      self.cpu_free, self.mem_free, self.gfree, self.ngpu, self.tbit, self.ttype, self.cpu_cap,
                      self.ntask, self.tag, node_rem, c.cpu, c.mem, c.num, c.milli, c.mask, self.T_p,
                      c.rel, c.nrel, self.p_other, self.Fcache, beta, alpha, rnd)
        if n < 0:
            return None
        self.cpu_free[n] -= cpu
        self.mem_free[n] -= mem
        if num == 0:
            used = 0
        elif num == 1 and milli < 1000:
            if g < 0:
                g = bestfit_gpu(n, milli, self.gfree, self.ngpu)
            self.gfree[n, g] -= milli
            used = -(g + 1)  # negative => fractional on GPU g
        else:
            used = alloc_full(n, num, self.gfree, self.ngpu)
        if self.ntask[n] == 0:
            self.tag[n] = task_tag
            self.node_end[n] = now + life_rem
        else:
            self.node_end[n] = max(self.node_end[n], now + life_rem)
        self.ntask[n] += 1
        self._upd_frag(n)
        return (n, used, cpu, mem, num, milli)

    def place_on(self, n, cpu, mem, num, milli, task_tag=-1, life_rem=0.0, now=0.0):
        """Place a task on a given node (used to load the observed initial state); None if it does not fit."""
        from core import feasible
        if not feasible(n, cpu, mem, num, milli, 0, self.cpu_free, self.mem_free, self.gfree, self.ngpu, self.tbit):
            return None
        self.cpu_free[n] -= cpu; self.mem_free[n] -= mem
        if num == 0:
            used = 0
        elif num == 1 and milli < 1000:
            g = bestfit_gpu(n, milli, self.gfree, self.ngpu); self.gfree[n, g] -= milli; used = -(g + 1)
        else:
            used = alloc_full(n, num, self.gfree, self.ngpu)
        if self.ntask[n] == 0:
            self.tag[n] = task_tag; self.node_end[n] = now + life_rem
        else:
            self.node_end[n] = max(self.node_end[n], now + life_rem)
        self.ntask[n] += 1
        self._upd_frag(n)
        return (n, used, cpu, mem, num, milli)

    def release(self, rec):
        n, used, cpu, mem, num, milli = rec
        self.cpu_free[n] += cpu
        self.mem_free[n] += mem
        if num > 0:
            if used < 0:
                self.gfree[n, -used - 1] += milli
            else:
                release_full(n, used, self.gfree, self.ngpu)
        self.ntask[n] -= 1
        if self.ntask[n] == 0:
            self.tag[n] = -1
            self.node_end[n] = 0.0
        self._upd_frag(n)
        return n

    # ---------- metrics ----------
    def gpu_alloc(self):
        g = self.gfree.copy()
        g[g < 0] = 0
        return 1.0 - g.sum() / (1000.0 * self.total_gpu)

    def unalloc_gpus(self):
        g = self.gfree.copy()
        g[g < 0] = 0
        return g.sum() / 1000.0

    def frag_rate(self, p_true):
        """FGD fragmentation rate (share of unallocated GPU that is fragmented w.r.t. true workload)."""
        c = self.cat
        Tp, po = c.weights(p_true)
        # type-conditional measure: for each GPU model, only the tasks that may run on it count
        po = np.zeros_like(po)
        Tp = Tp.copy()
        out = np.zeros(self.N)
        tot = 0.0
        for t in range(c.ntypes):
            idx = c.rel[t, :c.nrel[t]]
            nodes = np.where(self.ttype == t)[0]
            if len(nodes) == 0:
                continue
            pt = np.zeros_like(Tp); pt[idx] = Tp[idx]
            if pt.sum() == 0:
                continue
            pt /= pt.sum()
            o = np.zeros(self.N)
            all_frag(self.cpu_free, self.mem_free, self.gfree, self.ngpu, self.tbit, self.ttype, c.cpu, c.mem,
                     c.num, c.milli, c.mask, pt, c.rel, c.nrel, po, o)
            tot += o[nodes].sum()
        un = self.unalloc_gpus() * 1000.0
        return tot / un if un > 0 else 0.0
        out = np.zeros(self.N)
        all_frag(self.cpu_free, self.mem_free, self.gfree, self.ngpu, self.tbit, self.ttype, c.cpu, c.mem,
                 c.num, c.milli, c.mask, Tp, c.rel, c.nrel, po, out)
        un = self.unalloc_gpus() * 1000.0
        return out.sum() / un if un > 0 else 0.0

    def empty_nodes(self):
        return int((self.ntask == 0).sum())
