"""
Navegación a metas aleatorias (task="goal") con PPO + MLP.

En cada episodio de entrenamiento la meta se sortea en un círculo de radio
--goal-radius (1000 m por defecto) alrededor del punto de partida, con ángulo
uniforme en [0, 2pi). Así la política no memoriza una meta fija (como en el
paper, que usa (1000, 0)) y se puede medir generalización: al final se evalúa
sobre --eval-goals metas equiespaciadas (y opcionalmente otros radios) y se
grafican las trayectorias (x, y).

Observación (--obs):
  full : estado completo [theta, theta_dot, omega, omega_dot, omega_ddot] + psi_goal
  b    : solo [theta, omega, psi_goal] retrasados --delay pasos (sin derivadas)
Algoritmo (--algo): ppo (MLP 64x64) o lstm (RecurrentPPO, MlpLstmPolicy 64). Recompensa del
paper: -1 si cae, +0.01 al llegar (radio 10 m), (4 - psi_g^2) * 4e-5 en el resto.

Uso:
  python train_goal.py --timesteps 5000000 --tag goal
  python train_goal.py --algo lstm --obs b --delay 2 --timesteps 6000000 --tag goal_lstm --early-stop
  python train_goal.py --eval-only results/goal/models/ppo_goal_s42 --eval-radii 500 1000 2000
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sweep_ppo import ROOT_DIR, BicycleEnv, SensorWrapper, linear_schedule

# índices en [theta, theta_dot, omega, omega_dot, omega_ddot, psi_goal]
OBS_KEEP = {"full": None, "b": [0, 2, 5]}


def algo_class(algo):
    if algo == "lstm":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO
    return PPO


class RandomGoalWrapper(gym.Wrapper):
    """
    Antes de cada reset ubica la meta en (R cos a, R sin a) respecto del
    punto de partida (neumático trasero en el origen; la bici mira hacia +y).
      - entrenamiento: a ~ U[0, 2pi)
      - evaluación: reset(options={"goal_angle": a, "goal_radius": R})
    """

    def __init__(self, env, radius=1000.0):
        super().__init__(env)
        self.radius = radius
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        ang = options.get("goal_angle")
        if ang is None:
            ang = self._rng.uniform(0.0, 2.0 * math.pi)
        rad = options.get("goal_radius", self.radius)
        self.env.unwrapped.goal = np.array(
            [rad * math.cos(ang), rad * math.sin(ang)], dtype=np.float64
        )
        return self.env.reset(seed=seed)


def make_base_env(args, delay=0):
    base = BicycleEnv(
        task="goal",
        action_mode="discrete",
        dt=0.01,
        frame_skip=args.frame_skip,
        max_seconds=args.max_seconds,
        noise_cm=2.0,
    )
    # keep=None conserva las 6 variables, incluido psi_goal
    sensed = SensorWrapper(base, delay=delay, keep=OBS_KEEP[args.obs])
    return RandomGoalWrapper(sensed, radius=args.goal_radius)


def make_env(args, seed):
    def _init():
        mon = Monitor(make_base_env(args, args.delay), info_keywords=("x", "y"))
        mon.reset(seed=seed)
        return mon
    return _init


# ----------------------------------------------------------------------
def run_episode(model, vecnorm, env, angle, radius, deterministic=True, traj_every=25):
    """Corre un episodio hacia una meta dada. Devuelve resultado + trayectoria."""
    obs, _ = env.reset(options={"goal_angle": angle, "goal_radius": radius})
    goal = env.unwrapped.goal.copy()
    xs, ys = [0.0], [0.0]
    min_dist = radius
    t = 0
    state = None  # estado oculto de la LSTM (ignorado por PPO MLP)
    ep_start = np.ones((1,), dtype=bool)
    while True:
        a, state = model.predict(vecnorm.normalize_obs(obs)[None], state=state,
                                 episode_start=ep_start, deterministic=deterministic)
        a = np.asarray(a).reshape(-1)[0]
        ep_start = np.zeros((1,), dtype=bool)
        obs, _, term, trunc, info = env.step(int(a))
        t += 1
        x, y = info["x"], info["y"]
        min_dist = min(min_dist, math.hypot(x - goal[0], y - goal[1]))
        if t % traj_every == 0:
            xs.append(x)
            ys.append(y)
        if term or trunc:
            xs.append(x)
            ys.append(y)
            if info.get("reached_goal"):
                outcome = "goal"
            elif info.get("fell"):
                outcome = "fell"
            else:
                outcome = "timeout"
            return dict(
                angle_deg=math.degrees(angle), radius=radius, outcome=outcome,
                seconds=t * env.unwrapped.dt * env.unwrapped.frame_skip,
                min_dist=min_dist, goal=goal, xs=np.array(xs), ys=np.array(ys),
            )


def evaluate_goals(model, vecnorm, args, angles, radius, seed=0):
    env = make_base_env(args, args.delay)
    env.reset(seed=seed)  # siembra el ruido del ambiente
    return [run_episode(model, vecnorm, env, a, radius) for a in angles]


def summarize(results):
    n = len(results)
    succ = sum(r["outcome"] == "goal" for r in results)
    fell = sum(r["outcome"] == "fell" for r in results)
    t_goal = [r["seconds"] for r in results if r["outcome"] == "goal"]
    return dict(
        success_pct=100.0 * succ / n,
        fell_pct=100.0 * fell / n,
        mean_time_goal=float(np.mean(t_goal)) if t_goal else float("nan"),
        mean_min_dist=float(np.mean([r["min_dist"] for r in results])),
    )


class GoalCurveCallback(BaseCallback):
    def __init__(self, args, train_env, angles, writer, fh, best_prefix):
        super().__init__()
        self.args, self.train_env, self.angles = args, train_env, angles
        self.writer, self.fh, self.best_prefix = writer, fh, best_prefix
        self.next_eval = args.curve_every
        self.best_key = None
        self.hits = 0
        self.converged_steps = None

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.args.curve_every
        res = evaluate_goals(self.model, self.train_env, self.args, self.angles,
                             self.args.goal_radius, seed=300_000)
        s = summarize(res)
        self.writer.writerow([self.num_timesteps, f"{s['success_pct']:.1f}", f"{s['fell_pct']:.1f}",
                              f"{s['mean_time_goal']:.1f}", f"{s['mean_min_dist']:.1f}"])
        self.fh.flush()
        # mejor = más éxito; desempate: menor distancia mínima media
        key = (s["success_pct"], -s["mean_min_dist"])
        if self.best_key is None or key >= self.best_key:
            self.best_key = key
            self.model.save(f"{self.best_prefix}_best")
            self.train_env.save(f"{self.best_prefix}_best_vecnorm.pkl")
        print(f"      curva: {self.num_timesteps:>10,} pasos -> éxito {s['success_pct']:5.1f}% | "
              f"cae {s['fell_pct']:5.1f}% | t_meta {s['mean_time_goal']:6.1f} s | "
              f"dist_min {s['mean_min_dist']:7.1f} m", flush=True)
        if s["success_pct"] >= 100.0:
            self.hits += 1
            if self.converged_steps is None:
                self.converged_steps = self.num_timesteps
        else:
            self.hits = 0
            self.converged_steps = None
        if self.args.early_stop and self.hits >= self.args.early_stop_hits:
            print(f"      [EarlyStop] 100% de metas en {self.hits} evaluaciones seguidas.", flush=True)
            return False
        return True


# ----------------------------------------------------------------------
def plot_trajectories(results, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"goal": "#2563eb", "fell": "#dc2626", "timeout": "#9ca3af"}
    fig, ax = plt.subplots(figsize=(8, 8))
    for rad in sorted({r["radius"] for r in results}):
        ax.add_patch(plt.Circle((0, 0), rad, fill=False, ls="--", lw=0.8, color="#9ca3af"))
    for r in results:
        c = colors[r["outcome"]]
        ax.plot(r["xs"], r["ys"], color=c, lw=1.0, alpha=0.85)
        ax.plot(*r["goal"], marker="o", ms=5, color=c, mfc="white" if r["outcome"] != "goal" else c)
    ax.plot(0, 0, marker="^", ms=9, color="black")
    for k, c in colors.items():
        n = sum(r["outcome"] == k for r in results)
        ax.plot([], [], color=c, label=f"{ {'goal': 'llegó', 'fell': 'cayó', 'timeout': 'sin tiempo'}[k]} ({n})")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def final_eval(model, vecnorm, args, out_dir, name):
    angles = np.linspace(0, 2 * math.pi, args.eval_goals, endpoint=False) + math.pi / args.eval_goals
    all_res = []
    rows = []
    for rad in args.eval_radii:
        res = evaluate_goals(model, vecnorm, args, angles, rad, seed=400_000)
        all_res += res
        s = summarize(res)
        print(f"  R={rad:6.0f} m: éxito {s['success_pct']:5.1f}% | cae {s['fell_pct']:5.1f}% | "
              f"t_meta {s['mean_time_goal']:6.1f} s | dist_min {s['mean_min_dist']:7.1f} m", flush=True)
        rows += [[name, r["radius"], f"{r['angle_deg']:.1f}", r["outcome"], f"{r['seconds']:.1f}",
                  f"{r['min_dist']:.1f}"] for r in res]
    with open(os.path.join(out_dir, f"eval_{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "radius", "goal_angle_deg", "outcome", "seconds", "min_dist"])
        w.writerows(rows)
    np.savez_compressed(
        os.path.join(out_dir, f"traj_{name}.npz"),
        **{f"r{int(r['radius'])}_a{r['angle_deg']:.0f}_{k}": r[k] for r in all_res for k in ("xs", "ys", "goal")},
    )
    s_all = summarize(all_res)
    plot_trajectories(
        all_res, os.path.join(out_dir, f"traj_{name}.png"),
        f"Navegación a metas no vistas — {name}\n"
        f"{len(all_res)} metas, éxito {s_all['success_pct']:.0f}%",
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--tag", default="goal")
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--algo", choices=["ppo", "lstm"], default="ppo")
    p.add_argument("--obs", choices=list(OBS_KEEP), default="full")
    p.add_argument("--delay", type=int, default=0, help="retardo de sensores en pasos (20 ms c/u)")
    p.add_argument("--goal-radius", type=float, default=1000.0)
    p.add_argument("--max-seconds", type=float, default=1000.0)
    p.add_argument("--frame-skip", type=int, default=2)
    p.add_argument("--curve-every", type=int, default=250_000)
    p.add_argument("--curve-goals", type=int, default=8, help="metas equiespaciadas en cada evaluación periódica")
    p.add_argument("--eval-goals", type=int, default=24, help="metas por radio en la evaluación final")
    p.add_argument("--eval-radii", nargs="+", type=float, default=[1000.0])
    p.add_argument("--early-stop", action="store_true")
    p.add_argument("--early-stop-hits", type=int, default=2)
    p.add_argument("--target-kl", type=float, default=0.015)
    p.add_argument("--eval-only", default=None, help="ruta a un modelo (sin .zip) para solo evaluar")
    p.add_argument("--out", default=os.path.join(ROOT_DIR, "results"))
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.join(args.out, args.tag)
    models_dir = os.path.join(out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    if args.eval_only:
        model = algo_class(args.algo).load(args.eval_only, device="cpu")
        vn_path = args.eval_only + "_vecnorm.pkl"
        vecnorm = VecNormalize.load(vn_path, DummyVecEnv([make_env(args, 0)]))
        vecnorm.training = False
        final_eval(model, vecnorm, args, out_dir, os.path.basename(args.eval_only))
        return

    dt_step = 0.01 * args.frame_skip
    angles_curve = np.linspace(0, 2 * math.pi, args.curve_goals, endpoint=False)
    print(f"[{args.algo} | obs={args.obs}] Metas aleatorias en R={args.goal_radius:.0f} m | delay={args.delay} ({args.delay * dt_step * 1000:.0f} ms) "
          f"| semillas={args.seeds} | {args.timesteps:,} pasos | {args.n_envs} envs\n", flush=True)

    for seed in args.seeds:
        if args.algo == "ppo" and args.obs == "full":
            name = f"ppo_goal_d{args.delay}_s{seed}"  # nombre histórico
        else:
            name = f"{args.algo}_goal_{args.obs}_d{args.delay}_s{seed}"
        prefix = os.path.join(models_dir, name)
        train_env = VecNormalize(
            DummyVecEnv([make_env(args, seed * 100 + i) for i in range(args.n_envs)]),
            norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.995,
        )
        common = dict(
            learning_rate=linear_schedule(3e-4, min_ratio=0.05),
            n_epochs=10, gamma=0.995, gae_lambda=0.95,
            clip_range=0.2, target_kl=args.target_kl if args.target_kl > 0 else None,
            ent_coef=0.003, seed=seed, device="cpu", verbose=0,
        )
        if args.algo == "lstm":
            model = algo_class("lstm")(
                "MlpLstmPolicy", train_env, n_steps=512, batch_size=256,
                policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1, shared_lstm=False,
                                   enable_critic_lstm=True, net_arch=[64]),
                **common,
            )
        else:
            model = PPO(
                "MlpPolicy", train_env, n_steps=max(64, 2048 // args.n_envs) * 2,
                batch_size=256, policy_kwargs=dict(net_arch=[64, 64]), **common,
            )
        curve_path = os.path.join(out_dir, f"curve_{name}.csv")
        with open(curve_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["timesteps", "success_pct", "fell_pct", "mean_time_goal", "mean_min_dist"])
            cb = GoalCurveCallback(args, train_env, angles_curve, w, fh, prefix)
            t0 = time.time()
            model.learn(total_timesteps=args.timesteps, callback=cb)
            train_sec = time.time() - t0

        if os.path.exists(f"{prefix}_best.zip"):
            model = algo_class(args.algo).load(f"{prefix}_best", device="cpu")
            vecnorm = VecNormalize.load(f"{prefix}_best_vecnorm.pkl", DummyVecEnv([make_env(args, 0)]))
        else:
            vecnorm = train_env
        vecnorm.training = False
        model.save(prefix)
        vecnorm.save(prefix + "_vecnorm.pkl")
        conv = f"{cb.converged_steps:,}" if cb.converged_steps else "no"
        print(f"[s={seed}] entrenamiento {train_sec / 60:.1f} min | convergencia (100% metas): {conv}", flush=True)
        final_eval(model, vecnorm, args, out_dir, name)
        train_env.close()

    print("\nListo. Resultados en:", out_dir)


if __name__ == "__main__":
    main()
