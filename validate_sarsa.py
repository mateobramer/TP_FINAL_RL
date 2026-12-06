"""
Validación del ambiente con Sarsa(λ) + tile coding (versión corregida)
y visualización de trayectorias espaciales por etapas de entrenamiento.

Uso:  python validate_sarsa.py --episodes 2500 --max-seconds 200
"""
import argparse
import os
import sys
import time

# Asegura que encuentre bicycle_env.py tanto si el script corre desde la raíz como desde una subcarpeta
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(ROOT_DIR, "bicycle_env.py")):
    ROOT_DIR = os.path.dirname(ROOT_DIR)
sys.path.insert(0, ROOT_DIR)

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

    # Rangos de episodios para guardar trayectorias (x, y)
    buckets = [(0, 100), (100, 200), (200, 500), (1500, 2500)]
    trajs = {b: [] for b in buckets}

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

        # Determinar si registramos la trayectoria espacial de este episodio
        active_bucket = next((b for b in buckets if b[0] <= ep < b[1]), None)
        record = active_bucket is not None and len(trajs[active_bucket]) < 20 and (ep % 5 == 0)
        path = [(env.unwrapped.xf, env.unwrapped.yf)] if record else None

        frac = min(1.0, ep / (episodes * 0.75))
        eps = eps_end + (eps_start - eps_end) * (1 - frac)
        alpha = (alpha_end + (alpha_start - alpha_end) * (1 - frac)) / num_tilings
        a = choose(tiles, eps)
        active = np.empty(0, dtype=np.int64)
        steps = 0

        while True:
            obs2, r, term, trunc, _ = env.step(a)
            steps += 1
            if record:
                path.append((env.unwrapped.xf, env.unwrapped.yf))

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
        if record:
            trajs[active_bucket].append(np.array(path))
        durations.append(steps * env.unwrapped.dt * frame_skip)

        if (ep + 1) % log_every == 0:
            last = durations[-log_every:]
            print(f"Episodio {ep+1:5d} | prom. últimos {log_every}: {np.mean(last):6.1f} s | "
                  f"máx: {np.max(last):6.1f} s | {time.time()-t0:5.0f} s de reloj", flush=True)

    return durations, trajs, buckets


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
    p.add_argument("--out", default=os.path.join(ROOT_DIR, "results"))
    a = p.parse_args()

    d, trajs, buckets = train(
        a.episodes, a.max_seconds, a.tilings, a.alpha_start, a.alpha_end,
        a.gamma, a.lam, a.eps_start, a.eps_end, a.frame_skip,
        a.seed, a.time_budget, a.log_every
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(a.out, exist_ok=True)

    # 1. Guardar CSV de duraciones
    np.savetxt(os.path.join(a.out, "sarsa_tilecoding_durations.csv"),
               d, fmt="%.2f", header="segundos_sin_caerse")

    # 2. Gráfico de curva de aprendizaje
    w_ = 50
    plt.figure(figsize=(9, 4.5))
    plt.plot(d, alpha=0.25, color="gray", label="Duración por episodio")
    if len(d) > w_:
        plt.plot(range(w_ - 1, len(d)), np.convolve(d, np.ones(w_) / w_, mode="valid"),
                 color="#0077b6", lw=2, label=f"Media móvil ({w_} ep.)")
    plt.axhline(a.max_seconds, color="green", ls="--", lw=1, label=f"Tope ({a.max_seconds:.0f} s)")
    plt.xlabel("Episodio")
    plt.ylabel("Segundos sin caerse")
    plt.title("Validación Sarsa(λ) + tile coding")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "sarsa_tilecoding.png"), dpi=150)
    plt.close()

    # 3. Gráfico de trayectorias (x, y) por etapas de entrenamiento
    fig, axes = plt.subplots(1, len(buckets), figsize=(16, 4.5), sharex=True, sharey=True)
    for ax, (lo, hi) in zip(axes, buckets):
        for p_xy in trajs[(lo, hi)]:
            ax.plot(p_xy[:, 0], p_xy[:, 1], lw=1.2, alpha=0.75)
        ax.scatter([0], [0], color="black", s=25, zorder=5, label="Inicio (0, 0)")
        ax.set_title(f"Episodios {lo}–{hi}")
        ax.set_xlabel("x (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("y (m)")
    axes[0].legend(loc="upper left", fontsize=8)
    plt.suptitle("Evolución de trayectorias espaciales — Sarsa(λ) (solo equilibrio)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "sarsa_trayectorias_etapas.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print("Archivos guardados en:", a.out)