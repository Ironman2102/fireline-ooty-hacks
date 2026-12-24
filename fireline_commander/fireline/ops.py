"""Firefighting operations: units, dispatch strategies and fair comparison.

Assumptions (the brief does not define these; each is a setting)
- capacity_cells = cells treated per deployment, restored by the cooldown; cooldown starts when work ends.
- Travel is straight-line at the supplied speed. Working time is SET_MIN minutes per cell of capacity.
- A deployment treats cells within REACH of its target: burning cells are put out first, then the most
  threatened unburnt cells become fire line. Each cell treatment works with probability `success` (1.0 = upper bound).
- A unit on its way is committed; it cannot be redirected.
- A crew works from the near edge of the treated area, on the side it came from, and waits there afterwards.

Safety (our planner only): an order is refused if, in 10% or more of imagined fires, fire would be on the route while the
crew passes or at its work spot before it has finished and left. This is checked for the present wind and for the wind
turned by 90, 180 and 270 degrees. If the straight route is unsafe, longer routes round the fire are tried.

Fairness: the luck of world w is a fixed random number for every (step, cell). Every strategy meets the
same luck. The optimiser plans on DIFFERENT random numbers and assumes the present wind persists, so it
never sees the true future.
"""
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .engine import DIRS, FireEngine, NEVER, shift
from .preprocess import CLEAN, RAW, ROOT, N

MODELS = ROOT / "models"

SET_MIN, REACH = 1.0, 3
TURNS = {"present wind": 0, "turned 90": 90, "reversed": 180, "turned 270": 270}
MAX_RISK, LEAVE_MIN = .10, 10.0
CLOCK = 16                                             # steps of imagined fire behind the safety check (longer for slow crews, see fire_clock)
DETOURS = (0, 6, -6, 12, -12, 20, -20, 28, -28)      # cells to the side of the straight line
STRATEGIES = ("no_action", "nearest_fire", "threat_rule", "trained_rule", "optimised")


def rotate(w, deg):
    a = np.radians(deg); c, s = float(np.cos(a)), float(np.sin(a))
    return torch.stack([c * w[..., 0] - s * w[..., 1], s * w[..., 0] + c * w[..., 1]], -1)


def rc(cell):
    return np.array([cell // N, cell % N], float)


def stand_spot(frm, cell):
    """Where the crew works: the near edge of the treated disc, seen from where it comes from."""
    d = frm - rc(cell); L = np.hypot(*d)
    return np.round(rc(cell) + d / max(L, 1) * min(REACH, L)).astype(int)


def path(start, cell, via=-1):
    """Cells passed and metres walked at each, from `start` to the work spot, one point per cell."""
    pts = [start] + ([rc(via)] if via >= 0 else []); pts.append(stand_spot(pts[-1], cell).astype(float)); out, m, far = [], [], 0.0
    for a, b in zip(pts, pts[1:]):
        L = float(np.hypot(*(b - a))); k = max(1, int(np.ceil(L))); f = np.arange(k + 1) / k
        out.append(a + (b - a) * f[:, None]); m.append((far + L * f) * 100); far += L
    return np.round(np.concatenate(out)).astype(int), np.concatenate(m)


def length(start, cell, via=-1):
    """Metres from start to the target cell, by way of `via` if there is one."""
    return 100 * float(np.hypot(*(rc(cell) - start)) if via < 0 else np.hypot(*(rc(via) - start)) + np.hypot(*(rc(cell) - rc(via))))


def in_danger(A, B, start, cell, via, now, speed, capacity):
    """Which fires ([..., N, N] arrival steps A, burning time B in steps) catch the crew on the way or at work. Times in minutes."""
    p, m = path(start, cell, via); t = now + m / speed; on, off = A * 10.0, (A + B) * 10.0
    r, c = p[1:, 0], p[1:, 1]                                                # it is already leaving its present place
    way = ((on[..., r, c] <= t[1:]) & (t[1:] < off[..., r, c])).any(-1)
    r, c = p[-1]; done = now + length(start, cell, via) / speed + SET_MIN * capacity
    work = (on[..., r, c] <= done + LEAVE_MIN) & (off[..., r, c] > t[-1])
    return way | work


def load_units():
    u = pd.read_csv(RAW / "core_reference/resources.csv")
    u["cell"] = u.start_cell.str[1:].astype(int)
    return u


def core_wind(start_hour, steps):
    """Map-average wind from the organisers' hourly station table, interpolated to 10-minute steps."""
    w = pd.read_parquet(CLEAN / "weather_normal.parquet")
    h = w.groupby("hour")[["wind_u", "wind_v"]].median().to_numpy()
    t = start_hour + np.arange(steps + 1) / 6
    i, f = np.floor(t).astype(int) % 24, (t % 1)[:, None]
    return h[i] * (1 - f) + h[(i + 1) % 24] * f


@dataclass
class State:
    step: int
    arrival: torch.Tensor      # [B, N, N] step fire reached each cell
    burn: torch.Tensor         # [B, N, N] steps each cell burns; shortened when put out
    blocked: torch.Tensor      # [B, N, N] fire line
    pos: torch.Tensor          # [B, U, 2] row, col
    ready: torch.Tensor        # [B, U] minute the unit is next available
    target: torch.Tensor       # [B, U] cell, -1 when idle
    done: torch.Tensor         # [B, U] minute current work finishes
    km: torch.Tensor           # [B, U]
    trips: torch.Tensor        # [B, U]
    treated: torch.Tensor      # [B, U]
    doused: torch.Tensor       # [B, N, N] put out by a crew
    via: torch.Tensor          # [B, U] cell passed on the way round the fire, -1 when straight

    def expand(self, index):
        return State(self.step, *(getattr(self, f)[index].clone() for f in list(self.__dataclass_fields__)[1:]))


class Operations:
    def __init__(self, engine=None, success=1.0):
        if not 0 <= success <= 1:                                                       # also refuses NaN, which would count as certain success
            raise ValueError(f"success must be a chance from 0 to 1, not {success}")
        self.success, self._treat, self._par, self._gen, self._flared = success, None, None, None, None
        self.e = engine or FireEngine(); d = self.e.device; u = load_units()
        self.names, self.U = list(u.unit_id), len(u)
        t = lambda c: torch.tensor(u[c].to_numpy(float), dtype=torch.float32, device=d)
        self.speed, self.capacity, self.cooldown = t("speed_m_per_min"), t("capacity_cells"), t("cooldown_min")
        self.home = torch.tensor(np.stack([u.cell // N, u.cell % N], 1), dtype=torch.float32, device=d)
        r, c = torch.meshgrid(torch.arange(N, device=d), torch.arange(N, device=d), indexing="ij")
        self.grid = torch.stack([r.ravel(), c.ravel()], 1).float()                      # [4096, 2]
        k = torch.arange(-REACH, REACH + 1, device=d)
        self.disc = ((k[:, None] ** 2 + k[None] ** 2) <= REACH ** 2).float()[None, None]

    def with_crews(self, times):
        """Bring in the same six crew types again (mutual aid), each from its own base."""
        for k in ("speed", "capacity", "cooldown"):
            setattr(self, k, getattr(self, k).repeat(times))
        self.home = self.home.repeat(times, 1); self.U *= times
        self.names = [n + ("" if i == 0 else chr(97 + i)) for i in range(times) for n in self.names]
        return self

    def surprises(self, s, wind, embers, flare, gens):
        """Optional events the planner is not told about. Both rates are our assumptions, not from the data.
        embers: chance per burning cell per step of landing a spark 3 to 8 cells downwind.
        flare: chance per step that a cell put out in the last 2 hours starts burning again."""
        for b, g in enumerate(gens):
            x = torch.rand(3, N, N, device=self.e.device, generator=g)
            if embers:
                cell = torch.nonzero(self.burning(s)[b] & (x[0] < embers))
                if len(cell):
                    w = wind[b] / wind[b].norm().clamp_min(.1); far = 3 + 5 * x[1][cell[:, 0], cell[:, 1]]
                    to = (cell + torch.stack([w[1], w[0]]) * far[:, None]).round().long(); to = to[((to >= 0) & (to < N)).all(1)]
                    m = torch.zeros(N, N, dtype=torch.bool, device=self.e.device); m[to[:, 0], to[:, 1]] = True
                    s.arrival[b][m & (s.arrival[b] == NEVER) & self.e.burnable & ~s.blocked[b]] = s.step + 1
            if flare:
                since = s.step - s.arrival[b] - s.burn[b]                                 # steps since it stopped burning
                again = s.doused[b] & (since >= 0) & (since < 12) & (x[2] < flare)
                s.burn[b][again] = (s.step + 5 - s.arrival[b][again]).to(s.burn.dtype)    # burns again for about 40 minutes
                s.doused[b] &= ~again
                if self._flared is not None:
                    self._flared[b] |= again

    def initial(self, worlds, cells, burn, step=0):
        d, B = self.e.device, worlds
        a = torch.full((B, N, N), NEVER, dtype=torch.int16, device=d)
        for c in np.atleast_1d(cells):
            a[:, c // N, c % N] = 0
        a[:, ~self.e.burnable] = NEVER                                                    # rock cannot be set alight
        z = lambda v=0.0: torch.full((B, self.U), v, device=d)
        return State(step, a, burn.clone(), torch.zeros_like(a, dtype=torch.bool), self.home.expand(B, -1, -1).clone(),
                     z(step * 10.0), torch.full((B, self.U), -1, device=d), z(1e9), z(), z(), z(), torch.zeros_like(a, dtype=torch.bool), torch.full((B, self.U), -1, device=d))

    # ---- physics of one step -------------------------------------------------------------------------
    def burning(self, s):
        return (s.arrival <= s.step) & (s.step < s.arrival + s.burn)

    def emitted(self, s, wind):
        """Threat of each burning cell: the ignition hazard it puts on neighbours that can still burn."""
        fresh = (s.arrival == NEVER) & self.e.burnable & ~s.blocked
        along = (wind @ self.e.unit.T) * self.e.coef["wind_toward_target_ms"]
        out = torch.zeros(s.arrival.shape, device=self.e.device)
        for i, (dr, dc) in enumerate(DIRS):
            h = F.softplus(self.e.static[i] + along[:, i, None, None]) * fresh
            out += shift(h, -dr, -dc, 0.0)
        return out * self.burning(s)

    def finish_work(self, s, wind):
        now = s.step * 10.0
        for u in range(self.U):
            b = torch.nonzero((s.target[:, u] >= 0) & (s.done[:, u] <= now))[:, 0]
            if not len(b):
                continue
            sub = s.expand(b); g = self.grid[s.target[b, u]]
            near = ((self.grid[None] - g[:, None]) ** 2).sum(-1) <= REACH ** 2                      # [b, 4096]
            fire = self.burning(sub).flatten(1)
            hz = self.e.hazard(sub.arrival, s.step, wind[b], sub.burn).flatten(1)
            fresh = (sub.arrival == NEVER).flatten(1) & ~sub.blocked.flatten(1)
            score = torch.where(fire, 100 + self.emitted(sub, wind[b]).flatten(1), hz * fresh) * near
            val, idx = score.topk(int(self.capacity[u]), 1)
            hit = torch.zeros_like(near).scatter_(1, idx, val > 0)
            used = hit.sum(1)                                            # effort is spent even when it fails
            if self.success < 1:
                x = self._treat[s.step, b].flatten(1) if self._treat is not None else torch.rand(near.shape, device=near.device, generator=self._gen)
                hit &= x < self.success
            hf, hl = (hit & fire).view(-1, N, N), (hit & ~fire).view(-1, N, N)
            s.burn[b] = torch.where(hf, (s.step - sub.arrival).to(s.burn.dtype), s.burn[b])
            s.blocked[b] |= hl; s.doused[b] |= hf
            s.treated[b, u] += used; s.target[b, u] = -1
            frm = torch.where(s.via[b, u, None] >= 0, self.grid[s.via[b, u].clamp_min(0)], s.pos[b, u]) - g; L = frm.norm(dim=1, keepdim=True)
            s.pos[b, u] = (g + frm / L.clamp_min(1) * L.clamp_max(REACH)).round(); s.via[b, u] = -1
            s.ready[b, u] = s.done[b, u] + self.cooldown[u]; s.done[b, u] = 1e9

    def free(self, s):
        return (s.target < 0) & (s.ready <= s.step * 10.0)

    def order(self, s, u, b, cells, via=-1):
        d = (self.grid[cells] - s.pos[b, u]).norm(dim=1) * 100
        if via >= 0:
            d = ((self.grid[via] - s.pos[b, u]).norm(dim=1) + (self.grid[cells] - self.grid[via]).norm(dim=1)) * 100
        s.target[b, u] = cells; s.via[b, u] = via; s.km[b, u] += d / 1000; s.trips[b, u] += 1
        s.done[b, u] = s.step * 10.0 + d / self.speed[u] + SET_MIN * self.capacity[u]

    def spread(self, s, wind, luck):
        lam = self.e.hazard(s.arrival, s.step, wind, s.burn) * ~s.blocked
        s.arrival[(luck < -torch.expm1(-lam)) & (s.arrival == NEVER)] = s.step + 1
        s.step += 1

    # ---- simple strategies, used as baselines and inside the optimiser's look-ahead --------------------
    def nearest_fire(self, s, wind, only=None):
        fire = self.burning(s).flatten(1); alive = fire.any(1) if only is None else fire.any(1) & only; free = self.free(s)
        for u in range(self.U):
            b = torch.nonzero(free[:, u] & alive)[:, 0]
            if len(b):
                d = ((self.grid[None] - s.pos[b, u][:, None]) ** 2).sum(-1)
                self.order(s, u, b, torch.where(fire[b], d, 1e9).argmin(1))

    def threat_map(self, s, wind):
        """Hazard that one deployment centred on each cell could remove, minus areas already claimed."""
        v = F.conv2d(self.emitted(s, wind)[:, None], self.disc, padding=REACH).flatten(1)
        for u in range(self.U):
            b = torch.nonzero(s.target[:, u] >= 0)[:, 0]
            if len(b):
                v[b] *= ((self.grid[None] - self.grid[s.target[b, u]][:, None]) ** 2).sum(-1) > (REACH + 1) ** 2
        return v

    def threat_rule(self, s, wind, only=None, delay=6.0):
        free = self.free(s) if only is None else self.free(s) & only[:, None]
        if not free.any():
            return
        for u in self.capacity.argsort(descending=True).tolist():
            b = torch.nonzero(free[:, u])[:, 0]
            if not len(b):
                continue
            sub = s.expand(b); v = self.threat_map(sub, wind[b])
            steps = (self.grid[None] - s.pos[b, u][:, None]).norm(dim=-1) * 100 / self.speed[u] / 10
            q = v * torch.exp(-steps / delay); best, cell = q.max(1); ok = best > 0
            self.order(s, u, b[ok], cell[ok])

    # ---- trained dispatch rule: same idea as threat_rule, with learned aim and triage (see train_rule.py) ------
    PAR = ("delay", "ahead", "lead", "team", "small")

    def trained_rule(self, s, wind, only=None, par=None):
        """par [B, 5] or None for the saved values.
        delay: patience with travel (steps); ahead: weight on unburnt cells about to ignite; lead: cells to aim
        downwind per hour of travel; team: pull towards places other crews are going; small: preference for
        fires with little burning ground nearby, so that one fire is finished before the next."""
        free = self.free(s) if only is None else self.free(s) & only[:, None]
        if not free.any():
            return
        if par is None:
            par = self.saved_par().expand(len(s.km), -1)
        W = wind / wind.norm(dim=1, keepdim=True).clamp_min(.1)
        for u in self.capacity.argsort(descending=True).tolist():
            b = torch.nonzero(free[:, u])[:, 0]
            if not len(b):
                continue
            sub, w, q = s.expand(b), wind[b], par[b]
            hz = self.e.hazard(sub.arrival, s.step, w, sub.burn) * ((sub.arrival == NEVER) & ~sub.blocked)
            m = self.emitted(sub, w) + q[:, 1, None, None] * hz
            v = F.conv2d(m[:, None], self.disc, padding=REACH)
            near = F.avg_pool2d(self.burning(sub)[:, None].float(), 17, 1, 8) * 289
            v = (v / (near + 5) ** q[:, 4, None, None, None]).flatten(1)
            pull = torch.zeros_like(v)
            for k in range(self.U):
                g = sub.target[:, k]; on = g >= 0
                d2 = ((self.grid[None] - self.grid[g.clamp_min(0)][:, None]) ** 2).sum(-1)
                v = torch.where(on[:, None] & (d2 <= (REACH + 1) ** 2), 0.0, v)
                pull += on[:, None] * torch.exp(-d2 / 128)
            v = v * (1 + q[:, 3, None] * pull)
            steps = (self.grid[None] - sub.pos[:, u][:, None]).norm(dim=-1) * 100 / self.speed[u] / 10
            best, cell = (v * torch.exp(-steps / q[:, 0, None])).max(1); ok = best > 0
            hours = steps.gather(1, cell[:, None])[:, 0] / 6
            aim = self.grid[cell] + W[b][:, [1, 0]] * (q[:, 2] * hours)[:, None]
            aim = aim.round().clamp(0, N - 1).long()
            self.order(s, u, b[ok], (aim[:, 0] * N + aim[:, 1])[ok])

    def saved_par(self):
        if self._par is None:
            import json
            f = MODELS / "dispatch_rule.json"
            x = json.loads(f.read_text())["par"] if f.exists() else [6.0, 0.0, 0.0, 0.0, 0.0]
            self._par = torch.tensor([x], dtype=torch.float32, device=self.e.device)
        return self._par

    # ---- crew safety ---------------------------------------------------------------------------------------
    def fire_clock(self, arrival, burn, step, wind, gen, horizon=CLOCK, blocked=None, beyond=30):
        """Arrival maps with no more firefighting, for each wind turn: [4, k, N, N] on the CPU.
        A slow crew on a long way round can need more than `horizon` steps, so the fires are followed to `beyond`.
        Those later steps draw from their own generator: every other random number stays the same."""
        k = len(arrival); a = arrival.repeat(len(TURNS), 1, 1); b = burn.repeat(len(TURNS), 1, 1)
        w = torch.cat([rotate(wind, deg).expand(k, 2) for deg in TURNS.values()])
        late = torch.Generator(self.e.device).manual_seed(31_000 + int(step))
        for h in range(max(horizon, beyond)):
            self.e.step(a, step + h, w, b, gen if h < horizon else late, blocked=blocked)
        return a.view(len(TURNS), k, N, N).cpu().numpy()

    def safe_route(self, u, start, cell, now, A, B, sides=False):
        """(way round, risk for each wind) of the shortest route that passes the safety test, or (None, risks of the straight route).
        sides (proposal, off): if every way round fails, also try working from eight other sides of the target."""
        mid, d = (start + rc(cell)) / 2, rc(cell) - start; L = max(float(np.hypot(*d)), 1e-9); side, first = np.array([-d[1], d[0]]) / L, None
        ways = [(k, np.round(mid + side * k)) for k in DETOURS if not k or L >= 4]
        if sides:
            ways += [(1, np.round(rc(cell) + REACH * np.array([np.sin(a), np.cos(a)]))) for a in np.arange(8) * np.pi / 4]
        for k, v in ways:
            if k and ((v < 0).any() or (v >= N).any()):
                continue
            via = int(v[0] * N + v[1]) if k else -1
            risk = in_danger(A, B, start, cell, via, now, float(self.speed[u]), float(self.capacity[u])).mean(-1)
            first = risk if first is None else first
            if risk.max() < MAX_RISK:
                return via, risk
        return None, first

    # ---- the optimiser ------------------------------------------------------------------------------------
    def candidates(self, s, u, wind, k=7):
        """Different places worth testing: high-threat areas, the same places moved downwind, nearest fire."""
        v = self.threat_map(s, wind)[0]
        steps = (self.grid - s.pos[0, u]).norm(dim=1) * 100 / self.speed[u] / 10
        q, out = v * torch.exp(-steps / 6), []
        while len(out) < k and q.max() > 0:
            c = int(q.argmax()); out.append(c)
            q = q * (((self.grid - self.grid[c]) ** 2).sum(1) > 9)
        w = wind[0] / wind[0].norm().clamp_min(.1)
        lead = [(self.grid[c] + torch.stack([w[1], w[0]]) * m).round().clamp(0, N - 1) for c in out[:3] for m in (2, 4)]
        fire = self.burning(s)[0].flatten()
        near = int(torch.where(fire, steps, 1e9).argmin())
        return list(dict.fromkeys(out + [int(x[0] * N + x[1]) for x in lead] + [near]))

    def optimise(self, s, wind, gen, futures=24, horizon=24, tail=.25, burn_choices=(4, 5, 6, 7), log=None,
                 bases=("threat_rule", "nearest_fire"), safe=True, sides=False):
        """One world.  Choose orders unit by unit; each candidate is judged on the same imagined futures."""
        free = self.free(s)[0]
        if not self.burning(s).any():
            return
        d = self.e.device
        luck = torch.rand(horizon, futures, N, N, device=d, generator=gen)
        life = torch.tensor(burn_choices, dtype=torch.int16, device=d)[torch.randint(len(burn_choices), (futures, N, N), device=d, generator=gen)]
        age, put_out = s.step - s.arrival[0], (s.arrival[0] <= s.step) & ~self.burning(s)[0]
        lives = torch.where(put_out, s.burn[0], torch.maximum(life, (age.clamp_min(0) + 1).to(torch.int16)))      # what burns now goes on burning
        again = age >= max(burn_choices)                                               # burning, yet older than any fire can be: it flared up
        again = self.burning(s)[0] & (again if self._flared is None else again | self._flared[0])      # a cell seen to flare up has a full spell to go
        lives = torch.where(again, (age + life).to(torch.int16), lives)
        if safe and free.any():
            A = self.fire_clock(s.arrival.repeat(futures, 1, 1), lives, s.step, wind[0], gen, blocked=s.blocked); B = lives.cpu().numpy()
        for u in torch.nonzero(free)[:, 0].tolist():
            cand, way, refused = self.candidates(s, u, wind, 12 if safe else 7), {}, []
            if safe:
                start = s.pos[0, u].cpu().numpy().astype(float)
                for c in cand:
                    v, _ = self.safe_route(u, start, c, s.step * 10.0, A, B, sides)
                    if v is None: refused.append(c)
                    else: way[c] = v
                cand = list(way)[:14]
            cand = cand + [-1]; C = len(cand)
            C1, C = C, C * len(bases)                                      # each place is tried with each follow-up rule
            r = s.expand(torch.zeros(C * futures, dtype=torch.long, device=d))
            r.burn = lives.repeat(C, 1, 1)
            for i, c in enumerate(cand * len(bases)):
                b = torch.arange(i * futures, (i + 1) * futures, device=d)
                if c >= 0:
                    self.order(r, u, b, torch.full((futures,), c, device=d), way.get(c, -1))
                else:
                    r.ready[b, u] = s.step * 10.0 + 10
            w = wind.expand(C * futures, 2)
            keep, self._treat, self._gen = self._treat, None, gen           # imagined futures draw their own treatment luck
            for h in range(horizon):
                if h:
                    self.finish_work(r, w)
                    for j, rule in enumerate(bases):
                        m = torch.arange(len(r.km), device=d) // (C1 * futures) == j
                        getattr(self, rule)(r, w, only=m)
                self.spread(r, w, luck[h].repeat(C, 1, 1))
            self._treat = keep
            loss = ((r.arrival < NEVER).sum((1, 2)) + 3.0 * self.burning(r).sum((1, 2))).float().view(C, futures)
            worst = loss.sort(1).values[:, -max(1, int(tail * futures)):].mean(1)
            score = .5 * loss.mean(1) + .5 * worst + .02 * r.km.sum(1).view(C, futures).mean(1)
            score = score.view(len(bases), C1).min(0).values
            best = int(score.argmin())
            if log is not None:
                log.append(dict(step=s.step, unit=self.names[u], cell=cand[best], via=way.get(cand[best], -1), refused_unsafe=refused, options=dict(zip(cand, score.tolist()))))
            if cand[best] >= 0:
                self.order(s, u, torch.zeros(1, dtype=torch.long, device=d), torch.tensor([cand[best]], device=d), way.get(cand[best], -1))
            else:
                s.ready[0, u] = s.step * 10.0 + 10

    # ---- fair experiment -------------------------------------------------------------------------------------
    def luck(self, world, steps, burn_choices=(4, 5, 6, 7)):
        g = torch.Generator(self.e.device).manual_seed(10_000 + world)
        x = torch.rand(steps, N, N, device=self.e.device, generator=g)
        life = torch.tensor(burn_choices, dtype=torch.int16, device=self.e.device)[torch.randint(len(burn_choices), (N, N), device=self.e.device, generator=g)]
        return x, life

    @staticmethod
    def spells(s, relit):
        """Every separate spell of burning, for the audit: (start step, steps it lasted), each [worlds, spells, N, N].
        A cell put out by a crew that flares up again has two spells; the time in between was not on fire."""
        on, end, layers = s.arrival.clone(), s.arrival + s.burn, []
        for step, m, old in relit:                                              # m: cells that flared up at `step`; old: burn time before that
            layers.append((torch.where(m, on, NEVER), torch.where(m, s.arrival + old - on, 0)))
            on = torch.where(m, step, on)
        layers.append((on, end - on))
        return tuple(torch.stack(x, 1) for x in zip(*layers))

    @staticmethod
    def check(strategy, worlds, start_cell, wind, steps):
        """Refuse a request that has no sensible answer, before anything is simulated."""
        worlds, cells, W = list(worlds), np.atleast_1d(start_cell), np.asarray(wind, float)
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        if not worlds or (strategy == "optimised" and len(worlds) > 1):
            raise ValueError("give at least one world, and exactly one for the optimised planner")
        if cells.size and (not np.isfinite(cells.astype(float)).all() or (cells != np.floor(cells)).any() or (cells < 0).any() or (cells >= N * N).any()):
            raise ValueError(f"start cells must be whole numbers from 0 to {N * N - 1}")
        if W.ndim != 2 or W.shape[1] != 2 or not len(W) or not np.isfinite(W[:steps]).all():
            raise ValueError("wind must be a list of (east, north) speeds with no missing numbers")
        if len(W) < steps:
            warnings.warn(f"wind covers {len(W)} of {steps} steps; the last wind is kept")
            W = np.concatenate([W, np.repeat(W[-1:], steps - len(W), 0)])
        return worlds, cells.astype(int), W

    def run(self, strategy, worlds, start_cell, wind, steps=72, log=None, record=None, dispatch_from=0, par=None, embers=0.0, flare=0.0, audit=False, **opt):
        worlds, start_cell, wind = self.check(strategy, worlds, start_cell, wind, steps)
        d = self.e.device; L, life = zip(*(self.luck(w, steps) for w in worlds)); L = torch.stack(L, 1)
        s = self.initial(len(worlds), start_cell, torch.stack(life))
        W = torch.tensor(wind, dtype=torch.float32, device=d)
        self._treat = torch.stack([torch.rand(steps, N, N, device=d, generator=torch.Generator(d).manual_seed(50_000 + w)) for w in worlds], 1) if self.success < 1 else None
        self._flared = torch.zeros_like(s.doused)
        end = torch.full((len(worlds),), float("nan"), device=d)
        gen = torch.Generator(d).manual_seed(77 + worlds[0]); spark = [torch.Generator(d).manual_seed(90_000 + w) for w in worlds]
        seen, sent, relit = torch.zeros(len(worlds), self.U, device=d), [], []
        for t in range(steps):
            w = W[t].expand(len(worlds), 2)
            self.finish_work(s, w)
            lit = self.burning(s).any(2).any(1)
            end[lit] = float("nan")                                              # a flare-up means it was not over
            end[~lit & end.isnan()] = t * 10.0
            if t < dispatch_from:
                pass
            elif strategy == "optimised":
                assert len(worlds) == 1
                self.optimise(s, w, gen, log=log, **opt)
            elif strategy == "trained_rule":
                self.trained_rule(s, w, par=par)
            elif strategy != "no_action":
                getattr(self, strategy)(s, w)
            if audit:                                                            # note every order as it is given
                for b, u in torch.nonzero(s.trips > seen).tolist():
                    sent.append((b, u, t * 10.0, s.pos[b, u].cpu().numpy().astype(float), int(s.target[b, u]), int(s.via[b, u])))
                seen = s.trips.clone()
            if record is not None:
                record.append(s.expand(torch.arange(len(worlds), device=d)))
            if embers or flare:
                old = s.burn.clone()
                self.surprises(s, w, embers, flare, spark)
                if audit and flare and (s.burn > old).any():
                    relit.append((s.step, s.burn > old, old))
            self.spread(s, w, L[t])
            if not end.isnan().any() and not flare:
                break
        end[~self.burning(s).any(2).any(1) & end.isnan()] = steps * 10.0
        extra, self._flared = {}, None
        if audit:                                                                # judged afterwards on the true fire
            A, B, bad = *(x.cpu().numpy().swapaxes(0, 1) for x in self.spells(s, relit)), np.zeros(len(worlds), int)      # [spells, worlds, N, N]
            for b, u, now, start, cell, via in sent:
                bad[b] += bool(in_danger(A[:, b], B[:, b], start, cell, via, now, float(self.speed[u]), float(self.capacity[u])).any())
            extra = {"orders_into_fire": bad}
        return pd.DataFrame({"world": worlds, "strategy": strategy, "burned_ha": (s.arrival < NEVER).sum((1, 2)).cpu().numpy(),
                             "contained_min": end.cpu().numpy(), "distance_km": s.km.sum(1).cpu().numpy(),
                             "deployments": s.trips.sum(1).cpu().numpy(), "cells_treated": s.treated.sum(1).cpu().numpy()} | extra)
