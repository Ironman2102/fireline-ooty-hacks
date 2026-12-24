"""Sensor on trial: is the ground really hot, or is this sensor wrong here?

A source is judged only against a belief built from the OTHER sources. For every rectangle, time
window and size of bias we compare two explanations of its readings:
    H0  the sensor is healthy          H1  it reads too hot / too cold by b in that region
The best rectangle must beat a penalty for the number of places searched. The result is a
probability, never a hard deletion: biased readings are corrected and still used.
No region, time or bias from CAL01 is stored here.
"""
import numpy as np

BIASES = (-.4, -.3, -.25, -.2, -.15, .15, .2, .25, .3, .4)
BLOCK, WINDOW = 8, 4                                   # search resolution: 800 m and 40 minutes
PENALTY = 14.0                                         # about log(number of regions x windows x biases)
MIN_PACKETS = 25


def scan(row, col, step, llr_by_bias, last_step):
    """Best space-time box per bias. llr_by_bias: [B, packets] log p(heat|bias b) - log p(heat|healthy)."""
    G, S = 64 // BLOCK, last_step // WINDOW + 1
    idx = (step // WINDOW, row // BLOCK, col // BLOCK)

    def cube(v):
        c = np.zeros((S + 1, G + 1, G + 1)); np.add.at(c, tuple(i + 1 for i in idx), v)
        return c.cumsum(0).cumsum(1).cumsum(2)

    lo, hi = np.triu_indices(G + 1, 1); s0, s1 = np.triu_indices(S + 1, 1)

    def boxes(c):
        d = c[s1] - c[s0]                                                      # [T, G+1, G+1]
        d = d[:, hi] - d[:, lo]                                                # [T, R, G+1]
        return d[:, :, hi] - d[:, :, lo]                                       # [T, R, C]

    count, best = boxes(cube(np.ones(len(row)))), None
    for b, v in zip(BIASES, llr_by_bias):
        x = np.where(count >= MIN_PACKETS, boxes(cube(v)), -np.inf)
        k = np.unravel_index(np.argmax(x), x.shape)
        if best is None or x[k] > best["llr"]:
            best = dict(llr=float(x[k]), bias=b, packets=int(count[k]),
                        steps=(int(s0[k[0]] * WINDOW), int(min(s1[k[0]] * WINDOW - 1, last_step))),
                        rows=(int(lo[k[1]] * BLOCK), int(hi[k[1]] * BLOCK - 1)),
                        cols=(int(lo[k[2]] * BLOCK), int(hi[k[2]] * BLOCK - 1)))
    if not np.isfinite(best["llr"]):                                                    # too few readings to accuse anyone
        best.update(llr=0.0, packets=0)
    best["probability"] = float(1 / (1 + np.exp(np.clip(PENALTY - best["llr"], -50, 50))))
    return best


def inside(f, row, col, step):
    return ((row >= f["rows"][0]) & (row <= f["rows"][1]) & (col >= f["cols"][0]) & (col <= f["cols"][1])
            & (step >= f["steps"][0]) & (step <= f["steps"][1]))
