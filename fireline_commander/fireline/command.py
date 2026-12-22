"""Orders under uncertainty: the Blackout belief drives the units.

Many possible fires are drawn from the belief. Every candidate order is tried on all of them.
- Safety gate   an order is refused if fire could reach the crew before it has finished and left,
                under the present wind OR the wind turned by 90, 180 or 270 degrees.
- Posture       CONTAIN / PROTECT, from how many possible fires the plan actually stops.
- Critical cell an unseen cell whose true state would change the order; its value is the expected
                hectares saved by looking there first (value of one perfect look).
Orders are advice for a first wave leaving from base at that checkpoint. They do not alter the blind
forecasts, which assume no firefighting.
"""
import numpy as np
import torch
from .engine import NEVER, masks
from .ops import Operations, REACH, SET_MIN, State
from .preprocess import N

TURNS = {"present wind": 0, "turned 90": 90, "reversed": 180, "turned 270": 270}
MAX_RISK, LEAVE_MIN = .10, 10.0


def rotate(w, deg):
    a = np.radians(deg); c, s = float(np.cos(a)), float(np.sin(a))
    return torch.stack([c * w[..., 0] - s * w[..., 1], s * w[..., 0] + c * w[..., 1]], -1)


def draw_fires(st, cutoff, k, gen):
    """k possible fires from the regionally weighted belief, using each fire's weight where fires disagree."""
    _, aff = masks(st["arrival"], cutoff, st["burn"])
    p = (aff * st["weight"]).sum(0); u = p * (1 - p)
    w = (st["weight"] * u).sum((1, 2)); w = w / w.sum() if w.sum() > 0 else torch.full_like(w, 1 / len(w))
    i = torch.multinomial(w, k, replacement=True, generator=gen)
    return st["arrival"][i].clone(), st["burn"][i].clone()


class Commander(Operations):
    def stand_cell(self, u, cell):
        """Crews work from the near edge of the treated disc, on the side they came from."""
        t = self.grid[cell]; d = self.home[u] - t
        return (t + d / d.norm().clamp_min(1) * min(REACH, float(d.norm()))).round().long()

    def fire_clock(self, arrival, burn, step, wind, gen, horizon=16):
        """Arrival maps with no firefighting under each wind turn: {name: [k, N, N]}."""
        out, k = {}, len(arrival)
        for name, deg in TURNS.items():
            a = arrival.clone()
            for h in range(horizon):
                self.e.step(a, step + h, rotate(wind, deg).expand(k, 2), burn, gen)
            out[name] = a
        return out

    def safety(self, u, cell, step, clock):
        r, c = self.stand_cell(u, cell)
        travel = float((self.grid[cell] - self.home[u]).norm() * 100 / self.speed[u])
        leave = step * 10 + travel + SET_MIN * float(self.capacity[u]) + LEAVE_MIN
        ok, rows = True, {}
        for name, a in clock.items():
            t = a[:, r, c].float() * 10
            risk = float((t <= leave).float().mean())
            rows[name] = {"risk": round(risk, 3), "margin_min": None if float(t.quantile(.1)) > 9e4 else round(float(t.quantile(.1)) - leave)}
            ok &= risk < MAX_RISK
        return {"safe": ok, "arrive_min": round(travel), "leave_min": round(leave - step * 10), "checks": rows}

    @torch.no_grad()
    def plan(self, st, step, wind, seed=0, fires=96, horizon=18, tail=.2):
        d = self.e.device; gen = torch.Generator(d).manual_seed(900 + seed)
        w = torch.tensor(wind, dtype=torch.float32, device=d)[None]
        arrival, burn = draw_fires(st, step, fires, gen)
        clock = self.fire_clock(arrival, burn, step, w[0], gen)
        z = lambda v=0.0: torch.full((fires, self.U), v, device=d)
        s = State(step, arrival, burn, torch.zeros_like(arrival, dtype=torch.bool), self.home.expand(fires, -1, -1).clone(),
                  z(step * 10.0), torch.full((fires, self.U), -1, device=d), z(1e9), z(), z(), z(), torch.zeros_like(arrival, dtype=torch.bool))
        luck = torch.rand(horizon, fires, N, N, device=d, generator=gen)
        burning, _ = masks(arrival, step, burn); p = burning.float().mean(0).flatten()
        orders, everyone = [], torch.arange(fires, device=d)
        for u in self.capacity.argsort(descending=True).tolist():
            cand, refused = self._places(s, u, w, p), []
            checks = {c: self.safety(u, c, step, clock) for c in cand}
            refused = [c for c in cand if not checks[c]["safe"]]
            cand = [c for c in cand if checks[c]["safe"]] + [-1]; C = len(cand)
            r = s.expand(everyone.repeat(C))
            for i, c in enumerate(cand):
                b = torch.arange(i * fires, (i + 1) * fires, device=d)
                if c >= 0:
                    self.order(r, u, b, torch.full((fires,), c, device=d))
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
                self.order(s, u, everyone, torch.full((fires,), cell, device=d))
            else:
                s.ready[:, u] = 1e9
            orders.append({"unit": self.names[u], "cell": cell, "score": round(float(score[best]), 1),
                           "saves_vs_hold_ha": round(float(loss[-1].mean() - loss[best].mean()), 1),
                           "options": [{"cell": c, "score": round(float(x), 1)} for c, x in sorted(zip(cand, score.tolist()), key=lambda t: t[1])[:4]],
                           "refused_unsafe": [{"cell": c, **checks[c]} for c in refused[:3]],
                           "safety": checks.get(cell), "stopped": float(stopped[best]),
                           "critical": self._critical(loss, burning.flatten(1), p, cand, best)})
        stop = orders[-1]["stopped"]
        return {"posture": "CONTAIN" if stop >= .5 else "PROTECT", "chance_fire_stopped": round(stop, 2), "orders": orders}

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
