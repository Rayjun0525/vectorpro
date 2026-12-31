"""Goal-conditioned next-operation model over relational state features.

Names and contents are never embedded: features are generic equality/containment relations
between registers, the current state and the goal state. They are designed by hand; the
choice of operation and arguments from them is learned.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from dsl import BINARY, SIG, UNARY, parent

REG, PAIR, GLOBAL = 17, 12, 8


def features(state, goal):
    """(R,REG), (R,R,PAIR), (GLOBAL,) averaged over cases. Passing goal=state.fss blinds the model."""
    n, cases = len(state.regs), len(state.fss)
    reg = np.zeros((n, REG), np.float32)
    pair = np.zeros((n, n, PAIR), np.float32)
    glob = np.zeros(GLOBAL, np.float32)
    used = {r for _, refs in state.program for r in refs}
    paths = [i for i, r in enumerate(state.regs) if r[0] == "path"]
    bufs = [i for i, r in enumerate(state.regs) if r[0] == "buffer"]
    for c in range(cases):
        (cf, cd), (gf, gd) = state.fss[c], goal[c]
        v = [r[1][c] for r in state.regs]
        known = {v[i] for i in paths}
        wrong = {p: t for p, t in gf.items() if cf.get(p) != t}
        extra = [p for p in cf if p not in gf]
        lost = {cf[p] for p in cf if gf.get(p) != cf[p]}
        need, surplus = gd - cd, cd - gd
        texts = list(wrong.values())
        glob += (len(wrong), sum(p not in known for p in wrong), len(extra), sum(p not in known for p in extra),
                 len(need), sum(p not in known for p in need), len(surplus), sum(p not in known for p in surplus))
        occupied = {parent(p) for p in (*cf, *cd)}
        goal_occupied = {parent(p) for p in (*gf, *gd)}
        for i in paths:
            p = v[i]
            up = parent(p)
            reg[i, :9] += (p in cf, p in cd, p in gf, p in gd, not up or up in cd, p in gf and cf.get(p) == gf[p],
                           p in occupied, p in goal_occupied, 1)
            for j in paths:
                q = v[j]
                pair[i, j, :4] += (q in cf and gf.get(p) == cf[q], parent(q) == p,
                                   p in gf and gf.get(q) == gf[p], p == q)
            for j in bufs:
                b, g = v[j], gf.get(p)
                child = p + "/" + b
                pair[i, j, 4:12] += (g == b, bool(b) and g is not None and g.startswith(b),
                                     bool(b) and g is not None and g.endswith(b), cf.get(p) == b,
                                     child in gf or child in gd, child in cf or child in cd,
                                     child in known, child in wrong or child in need)
        basenames = {p.rpartition("/")[2] for p in (*wrong, *need)}
        current = {p.rpartition("/")[2] for p in cf}
        for i in bufs:
            b = v[i]
            reg[i, 9:15] += (b in texts, bool(b) and any(b in t for t in texts), b in lost,
                             b in basenames, b in current, "\0" in b)
            for j in bufs:
                both = b + v[j]
                pair[i, j, :4] += (both in texts, any(both in t for t in texts),
                                   b + v[j] + "\0" in texts, bool(b) and b in v[j])
    reg /= cases
    pair /= cases
    for i, r in enumerate(state.refs):
        reg[i, 15:] = (r in used, r[0] == "t")
    return reg, pair, glob / (cases * 3)


class PathModel(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        mlp = lambda a, b: nn.Sequential(nn.Linear(a, dim), nn.ReLU(), nn.Linear(dim, b))
        self.enc = mlp(REG + GLOBAL, dim)
        self.msg = mlp(2 * dim + 2 * PAIR, dim)
        self.upd = mlp(3 * dim, dim)
        self.one = mlp(2 * dim, len(UNARY))
        self.two = mlp(3 * dim + 2 * PAIR, len(BINARY))

    def forward(self, reg, pair, glob, mask):
        """mask: (B,R) real registers. Returns raw scores (B,R,unary), (B,R,R,binary)."""
        b, n, _ = reg.shape
        h = self.enc(torch.cat([reg, glob[:, None].expand(b, n, -1)], -1))
        both = torch.cat([pair, pair.transpose(1, 2)], -1)
        grid = torch.cat([h[:, :, None].expand(b, n, n, -1), h[:, None].expand(b, n, n, -1), both], -1)
        m = self.msg(grid)
        w = mask[:, None, :, None]
        mean = (m * w).sum(2) / w.sum(2)
        peak = m.masked_fill(w == 0, -1e9).amax(2)
        h = h + self.upd(torch.cat([h, mean, peak], -1))
        pool = ((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))[:, None]
        grid = torch.cat([h[:, :, None].expand(b, n, n, -1), h[:, None].expand(b, n, n, -1), both,
                          pool[:, None].expand(b, n, n, -1)], -1)
        return self.one(torch.cat([h, pool.expand(b, n, -1)], -1)), self.two(grid)


def legal(is_path, mask):
    """Type masks for both score tensors."""
    kind = {"path": is_path * mask, "buffer": (1 - is_path) * mask}
    one = torch.stack([kind[SIG[op][0][0]] for op in UNARY], -1)
    two = torch.stack([kind[SIG[op][0][0]][:, :, None] * kind[SIG[op][0][1]][:, None] for op in BINARY], -1)
    return one, two


def log_probs(model, reg, pair, glob, mask, is_path):
    one, two = model(reg, pair, glob, mask)
    a, b = legal(is_path, mask)
    flat = torch.cat([one.masked_fill(a == 0, -1e9).flatten(1), two.masked_fill(b == 0, -1e9).flatten(1)], 1)
    return flat.log_softmax(1)


def flat_index(op, args, n):
    if op in UNARY:
        return args[0] * len(UNARY) + UNARY.index(op)
    return n * len(UNARY) + (args[0] * n + args[1]) * len(BINARY) + BINARY.index(op)


class Policy:
    def __init__(self, model, blind):
        self.model, self.blind = model.eval(), blind

    def __call__(self, state, goal):
        reg, pair, glob = features(state, state.fss if self.blind else goal)
        n = len(reg)
        is_path = torch.tensor([[float(r[0] == "path") for r in state.regs]])
        with torch.no_grad():
            lp = log_probs(self.model, torch.from_numpy(reg)[None], torch.from_numpy(pair)[None],
                           torch.from_numpy(glob)[None], torch.ones(1, n), is_path)[0].tolist()
        return [(lp[flat_index(op, args, n)], op, args) for op, args in state.actions()]
