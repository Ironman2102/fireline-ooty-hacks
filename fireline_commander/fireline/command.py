"""Orders under uncertainty: the Blackout belief drives the units.

Many possible fires are drawn from the belief. Every candidate order is tried on all of them.
- Safety gate   an order is refused if fire could be on the crew's route or at its work spot before it has finished
                and left, under the present wind OR the wind turned by 90, 180 or 270 degrees (see ops.py).
- Posture       CONTAIN / PROTECT, from how many possible fires the plan actually stops.
- Critical cell an unseen cell whose true state would change the order; its value is the expected
                hectares saved by looking there first (value of one perfect look).
Orders are advice for a first wave leaving from base at that checkpoint. They do not alter the blind
forecasts, which assume no firefighting.
"""
import numpy as np
import torch
from .engine import NEVER, masks
from .ops import CLOCK, LEAVE_MIN, MAX_RISK, SET_MIN, TURNS, Operations, State, length, rotate, stand_spot, rc
from .preprocess import N


def usable(weight):
    """The belief's weights. Missing or negative ones count as zero; a cell with no weight left trusts every fire equally."""
    ok = torch.isfinite(weight) & (weight >= 0); total = torch.where(ok, weight, 0.0).sum(0)
    if ok.all() and (total > 0).all():
        return weight
    return torch.where(total > 0, torch.where(ok, weight, 0.0) / total.clamp_min(1e-30), 1 / len(weight))


def draw_fires(st, cutoff, k, gen):
    """k possible fires from the regionally weighted belief, using each fire's weight where fires disagree."""
    _, aff = masks(st["arrival"], cutoff, st["burn"])
    W = usable(st["weight"]); p = (aff * W).sum(0); u = p * (1 - p)
    w = (W * u).sum((1, 2)); w = w / w.sum() if w.sum() > 0 else W.sum((1, 2)) / W.sum()       # all agree: the weights alone decide
    i = torch.multinomial(w, k, replacement=True, generator=gen)
    return st["arrival"][i].clone(), st["burn"][i].clone()


class Commander(Operations):
    def safety(self, u, cell, step, A, B):
        """Shortest safe route, and how close fire comes to the work spot under each wind."""
        start = self.home[u].cpu().numpy().astype(float); via, risk = self.safe_route(u, start, cell, step * 10.0, A, B); w = -1 if via is None else via
        r, c = stand_spot(start if w < 0 else rc(w), cell); travel = length(start, cell, w) / float(self.speed[u])
        leave = step * 10 + travel + SET_MIN * float(self.capacity[u]) + LEAVE_MIN; rows = {}
        for i, name in enumerate(TURNS):
            t = np.where((A[i, :, r, c] <= max(step + CLOCK, leave / 10)) & ((A[i, :, r, c] + B[:, r, c]) * 10.0 > step * 10 + travel), A[i, :, r, c] * 10.0, 1e5); q = float(np.quantile(t, .1))     # ground already burnt out is no danger
            rows[name] = {"risk": round(float(risk[i]), 3), "margin_min": None if q > 9e4 else round(q - leave)}
        return {"safe": via is not None, "via": w, "arrive_min": round(travel), "leave_min": round(leave - step * 10), "checks": rows}

    @torch.no_grad()
    def plan(self, st, step, wind, seed=0, fires=96, horizon=18, tail=.2):
        d = self.e.device; gen = torch.Generator(d).manual_seed(900 + seed)
        w = torch.tensor(wind, dtype=torch.float32, device=d)[None]
        if not torch.isfinite(w).all():
            raise ValueError("the plan needs a wind with no missing numbers")
        keep, self._treat, self._gen = self._treat, None, gen                          # imagined fires draw their own treatment luck
        arrival, burn = draw_fires(st, step, fires, gen)
        A, B = self.fire_clock(arrival, burn, step, w[0], gen), burn.cpu().numpy()
        z = lambda v=0.0: torch.full((fires, self.U), v, device=d)
        s = State(step, arrival, burn, torch.zeros_like(arrival, dtype=torch.bool), self.home.expand(fires, -1, -1).clone(),
                  z(step * 10.0), torch.full((fires, self.U), -1, device=d), z(1e9), z(), z(), z(), torch.zeros_like(arrival, dtype=torch.bool), torch.full((fires, self.U), -1, device=d))
        luck = torch.rand(horizon, fires, N, N, device=d, generator=gen)
        burning, _ = masks(arrival, step, burn); p = burning.float().mean(0).flatten()
        orders, everyone = [], torch.arange(fires, device=d)
        for u in self.capacity.argsort(descending=True).tolist():
            cand, refused = self._places(s, u, w, p), []
            checks = {c: self.safety(u, c, step, A, B) for c in cand}
            refused = [c for c in cand if not checks[c]["safe"]]
            cand = [c for c in cand if checks[c]["safe"]] + [-1]; C = len(cand)
            r = s.expand(everyone.repeat(C))
            for i, c in enumerate(cand):
                b = torch.arange(i * fires, (i + 1) * fires, device=d)
                if c >= 0:
                    self.order(r, u, b, torch.full((fires,), c, device=d), checks[c]["via"])
                else:
                    r.ready[b, u] = 1e9
            W = w.expand(C * fires, 2)
            for h in range(horizon):
                if h:
                    self.finish_work(r, W)
                if h >= 2:
                    self.threat_rule(r, W)
                self.spread(r, W, luck[h].repeat(C, 1, 1))
            loss = ((r.arrival < NEVER).sum((1, 2)) + 3.0 * self.burning(r).sum((1, 2))).float().view(C, fires)
            stopped = (~self.burning(r).any(2).any(1)).float().view(C, fires).mean(1)
            m = max(1, int(tail * fires)); score = .5 * loss.mean(1) + .5 * loss.sort(1).values[:, -m:].mean(1)
            best = int(score.argmin()); cell = cand[best]
            if cell >= 0:
                self.order(s, u, everyone, torch.full((fires,), cell, device=d), checks[cell]["via"])
            else:
                s.ready[:, u] = 1e9
            orders.append({"unit": self.names[u], "cell": cell, "score": round(float(score[best]), 1),
                           "saves_vs_hold_ha": round(float(loss[-1].mean() - loss[best].mean()), 1),
                           "options": [{"cell": c, "score": round(float(x), 1)} for c, x in sorted(zip(cand, score.tolist()), key=lambda t: t[1])[:4]],
                           "refused_unsafe": [{"cell": c, **checks[c]} for c in refused[:3]],
                           "safety": checks.get(cell), "stopped": float(stopped[best]),
                           "critical": self._critical(loss, burning.flatten(1), p, cand, best)})
        stop = orders[-1]["stopped"]; after = (r.arrival < NEVER).sum((1, 2)).view(C, fires)[best].float().mean()
        r = s.expand(everyone); r.target[:] = -1; r.ready[:] = 1e9                    # the same fires with nobody sent
        for h in range(horizon): self.spread(r, w.expand(fires, 2), luck[h])
        self._treat = keep
        saved = float((r.arrival < NEVER).sum((1, 2)).float().mean() - after)
        return {"saved_ha": round(saved), "posture": "CONTAIN" if stop >= .5 else "PROTECT", "chance_fire_stopped": round(stop, 2), "orders": orders}

    def _places(self, s, u, w, p, k=7):
        v = self.threat_map(s, w.expand(len(s.arrival), 2)).mean(0)
        steps = (self.grid - self.home[u]).norm(dim=1) * 100 / self.speed[u] / 10
        q, out = v * torch.exp(-steps / 8), []
        while len(out) < k and q.max() > 0:
            c = int(q.argmax()); out.append(c); q = q * (((self.grid - self.grid[c]) ** 2).sum(1) > 16)
        x = w[0] / w[0].norm().clamp_min(.1)
        lead = [(self.grid[c] + torch.stack([x[1], x[0]]) * m).round().clamp(0, N - 1) for c in out[:4] for m in (3, 6)]
        return list(dict.fromkeys(out + [int(y[0] * N + y[1]) for y in lead]))

    def _critical(self, loss, burning, p, cand, best, minimum=20, top=3):
        """Cells where knowing burning / not burning flips the best order, with the hectares that is worth."""
        F_ = loss.shape[1]; unsure = torch.nonzero((p * F_ >= minimum) & ((1 - p) * F_ >= minimum))[:, 0]
        if not len(unsure):
            return []
        b = burning[:, unsure].float(); n1 = b.sum(0)
        m1, m0 = loss @ b / n1, loss @ (1 - b) / (F_ - n1)                                      # [C, cells]
        q = n1 / F_; value = loss.mean(1).min() - (q * m1.min(0).values + (1 - q) * m0.min(0).values)
        flips = (m1.argmin(0) != best) | (m0.argmin(0) != best); value = value * flips
        # guard against luck: the same calculation on shuffled fires sets the noise level
        noise = []
        for i in range(20):
            x = b[torch.randperm(F_, device=b.device, generator=torch.Generator(b.device).manual_seed(i))]
            noise.append((loss.mean(1).min() - (q * (loss @ x / n1).min(0).values + (1 - q) * (loss @ (1 - x) / (F_ - n1)).min(0).values)).max())
        bar = torch.stack(noise).quantile(.9); out = []
        for j in value.argsort(descending=True)[:top].tolist():
            if value[j] > bar:
                out.append({"cell": int(unsure[j]), "p_burning": round(float(p[unsure[j]]), 2), "worth_ha": round(float(value[j]), 1),
                            "if_burning": cand[int(m1[:, j].argmin())], "if_clear": cand[int(m0[:, j].argmin())]})
        return out
