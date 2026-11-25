"""
Validación del ambiente con Sarsa(λ) + tile coding (versión corregida).

Cambios respecto de la versión original:
  1. Desplazamientos de las grillas: fraccionarios (menos de una casilla) y con
     una casilla extra por dimensión. Antes llegaban a 8 casillas y la mayoría de
     las grillas quedaban recortadas contra el borde.
  2. 16 grillas (potencia de 2, coprima con los pasos impares 1,3,5,7,9), para que
     todos los desplazamientos sean distintos.
  3. Trazas de elegibilidad dispersas: solo se actualizan los pares (tile, acción)
     con traza activa, en vez de multiplicar toda la matriz de pesos en cada paso.

Uso:  python experiments/sarsa_tilecoding.py --episodes 2500 --max-seconds 200
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bicycle_env import BicycleEnv


class TileCoder:
    """Tile coding para [theta, theta_dot, omega, omega_dot, omega_ddot]."""

    def __init__(self, num_tilings=16, bins=(4, 4, 8, 5, 5)):
        self.n = num_tilings
        self.bins = np.array(bins, dtype=np.int64)
        self.low = np.array([-0.5, -2.5, -0.21, -0.8, -3.0])
        self.high = np.array([0.5, 2.5, 0.21, 0.8, 3.0])
        self.widths = (self.high - self.low) / self.bins
        base = np.array([1, 3, 5, 7, 9])
        # desplazamiento fraccionario (en anchos de casilla), siempre en [0, 1)
        frac = (np.arange(self.n)[:, None] * base[None, :] % self.n) / self.n
        self.offsets = frac * self.widths
        self.dims = self.bins + 1                       # casilla extra por el desplazamiento
        self.tiles_per_tiling = int(np.prod(self.dims))
        self.total_tiles = self.n * self.tiles_per_tiling
        self.strides = np.cumprod([1] + list(self.dims[::-1]))[:-1][::-1]
        self.base_idx = np.arange(self.n) * self.tiles_per_tiling

    def tiles(self, obs):
        x = np.clip(np.asarray(obs[:5], dtype=np.float64), self.low, self.high - 1e-9)
        coords = ((x - self.low + self.offsets) / self.widths).astype(np.int64)
        return coords @ self.strides + self.base_idx


def train(episodes, max_seconds, num_tilings, alpha_start, alpha_end, gamma, lam,
          eps_start, eps_end, frame_skip, seed, time_budget, log_every):
    env = BicycleEnv(task="balance", action_mode="discrete", dt=0.01,
                     frame_skip=frame_skip, max_seconds=max_seconds, noise_cm=2.0)
    coder = TileCoder(num_tilings)
    n_act = env.action_space.n
    w = np.zeros(coder.total_tiles * n_act)          # pesos (vista plana)
    w2 = w.reshape(-1, n_act)                        # misma memoria, forma (tiles, acciones)
    e = np.zeros_like(w)                             # trazas (planas)
    in_active = np.zeros(w.size, dtype=bool)
    arange_a = np.arange(n_act)
    rng = np.random.default_rng(seed)
    gl = gamma * lam
    durations, t0 = [], time.time()

    def choose(tiles, eps):
        if rng.random() < eps:
            return int(rng.integers(n_act))
        q = w2[tiles].sum(axis=0)
        return int(rng.choice(np.flatnonzero(np.isclose(q, q.max()))))

    for ep in range(episodes):
        if time_budget and time.time() - t0 > time_budget:
            print(f"[tope de tiempo: {time_budget:.0f} s] corté en el episodio {ep}")
            break
        obs, _ = env.reset(seed=seed + ep)
        tiles = coder.tiles(obs)
        frac = min(1.0, ep / (episodes * 0.75))
        eps = eps_end + (eps_start - eps_end) * (1 - frac)
        alpha = (alpha_end + (alpha_start - alpha_end) * (1 - frac)) / num_tilings
        a = choose(tiles, eps)
        active = np.empty(0, dtype=np.int64)
        steps = 0
        while True:
            obs2, r, term, trunc, _ = env.step(a)
            steps += 1
            q_cur = w2[tiles, a].sum()
            if term:
                delta = r - q_cur
            else:
                tiles2 = coder.tiles(obs2)
                a2 = choose(tiles2, eps)
                delta = r + gamma * w2[tiles2, a2].sum() - q_cur
            # trazas de reemplazo: se limpian las otras acciones de esos tiles y la elegida va a 1
            clear = (tiles[:, None] * n_act + arange_a[None, :]).ravel()
            e[clear] = 0.0
            cur = tiles * n_act + a
            e[cur] = 1.0
            new = cur[~in_active[cur]]
            in_active[new] = True
            active = np.concatenate([active, new])
            w[active] += alpha * delta * e[active]
            if term:
                break
            e[active] *= gl
            keep = e[active] > 1e-7
            drop = active[~keep]
            in_active[drop] = False
            e[drop] = 0.0
            active = active[keep]
            tiles, a = tiles2, a2
            if trunc:
                break
        e[active] = 0.0
        in_active[active] = False
        durations.append(steps * env.unwrapped.dt * frame_skip)
        if (ep + 1) % log_every == 0:
            last = durations[-log_every:]
            print(f"Episodio {ep+1:5d} | prom. últimos {log_every}: {np.mean(last):6.1f} s | "
                  f"máx: {np.max(last):6.1f} s | {time.time()-t0:5.0f} s de reloj", flush=True)
    return durations


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=2500)
    p.add_argument("--max-seconds", type=float, default=200.0)
    p.add_argument("--tilings", type=int, default=16)
    p.add_argument("--alpha-start", type=float, default=0.25)
    p.add_argument("--alpha-end", type=float, default=0.02)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--eps-start", type=float, default=0.05)
    p.add_argument("--eps-end", type=float, default=0.0)
    p.add_argument("--frame-skip", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time-budget", type=float, default=0.0, help="segundos de reloj máximos (0 = sin tope)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    a = p.parse_args()

    d = train(a.episodes, a.max_seconds, a.tilings, a.alpha_start, a.alpha_end, a.gamma, a.lam,
              a.eps_start, a.eps_end, a.frame_skip, a.seed, a.time_budget, a.log_every)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    np.savetxt(os.path.join(a.out, "sarsa_tilecoding_durations.csv"), d, fmt="%.2f", header="segundos_sin_caerse")
    w_ = 50
    plt.figure(figsize=(9, 4.5))
    plt.plot(d, alpha=0.25, color="gray", label="Duración por episodio")
    if len(d) > w_:
        plt.plot(range(w_ - 1, len(d)), np.convolve(d, np.ones(w_) / w_, mode="valid"),
                 color="#0077b6", lw=2, label=f"Media móvil ({w_} ep.)")
    plt.axhline(a.max_seconds, color="green", ls="--", lw=1, label=f"Tope ({a.max_seconds:.0f} s)")
    plt.xlabel("Episodio"); plt.ylabel("Segundos sin caerse")
    plt.title("Validación Sarsa(λ) + tile coding"); plt.grid(alpha=0.4); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "sarsa_tilecoding.png"), dpi=150)
    print("guardado en", a.out)