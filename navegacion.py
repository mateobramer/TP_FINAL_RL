"""
Navegación hacia una meta con transfer learning.

La meta es un círculo de 10 m de radio a 100 m de distancia, en una dirección
al azar en cada episodio. La política recibe el estado estimado con el modo
híbrido (retardo d al azar entre 0 y 15) más el ángulo a la meta, también atrasado.

--init transfer: arranca desde la política híbrida de equilibrio
                 (politica_unica.py --train-kind hibrido --train-delay 0 15).
--init cero:     arranca desde cero, para comparar.

Recompensa por defecto: 0.01 por metro que se acerca a la meta (--reward progreso);
--reward paper usa la del entorno.

Uso:  python navegacion.py --init transfer
      python navegacion.py --init cero
"""
import argparse
import csv
import os
import pickle

import gymnasium as gym
import joblib
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bicycle_env import GOAL_RADIUS, BicycleEnv
from ppo_con_modelo import ModelWrapper, make_ppo, numpy_predict


class RandomGoal(gym.Wrapper):
    """En cada episodio pone la meta a `dist` metros en una dirección al azar.
    reward="progreso": en cada paso, 0.01 por cada metro que se acercó a la meta
    (en lugar de la recompensa del paper). Caerse sigue dando -1 y llegar, +0.01."""

    def __init__(self, env, dist, reward):
        super().__init__(env)
        self.dist, self.reward = dist, reward

    def _goal_dist(self):
        u = self.unwrapped
        return np.hypot(u.xb - u.goal[0], u.yb - u.goal[1])

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        a = self.np_random.uniform(-np.pi, np.pi)
        self.unwrapped.goal = self.dist * np.array([np.cos(a), np.sin(a)])
        obs[5] = self.unwrapped._goal_angle()
        self.prev_dist = self._goal_dist()
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        dist = self._goal_dist()
        if self.reward == "progreso" and not term:
            r = 0.01 * (self.prev_dist - dist)
        self.prev_dist = dist
        return obs, r, term, trunc, info


def make_env(predict, delay, dist, reward, max_seconds, seed):
    def _init():
        env = BicycleEnv(task="goal", action_mode="discrete", dt=0.01,
                         frame_skip=2, max_seconds=max_seconds, noise_cm=2.0)
        mon = Monitor(ModelWrapper(RandomGoal(env, dist, reward), "hibrido", predict, delay))
        mon.reset(seed=seed)
        return mon
    return _init


def transfer(model, prefix):
    """Copia los pesos y la normalización de la política de equilibrio.
    La primera capa tiene una entrada más (el ángulo a la meta): sus pesos
    arrancan en 0, así que al principio la política hace lo mismo que antes."""
    old = PPO.load(f"{prefix}_best")
    sd = model.policy.state_dict()
    for k, w in old.policy.state_dict().items():
        if sd[k].shape == w.shape:
            sd[k] = w.clone()
        else:
            sd[k].zero_()
            sd[k][:, :w.shape[1]] = w
    model.policy.load_state_dict(sd)

    with open(f"{prefix}_best_vecnorm.pkl", "rb") as f:
        rms = pickle.load(f).obs_rms
    env_rms = model.get_env().obs_rms
    env_rms.mean[:5], env_rms.var[:5], env_rms.count = rms.mean, rms.var, rms.count
    env_rms.var[5] = np.pi ** 2 / 3                   # varianza de un ángulo uniforme


def run_episodes(model, env, seeds):
    """Devuelve por episodio: llegó, se cayó, segundos y trayectoria (x, y)."""
    out = []
    for s in seeds:
        env.seed(int(s))
        obs = env.reset()
        goal = env.envs[0].unwrapped.goal.copy()
        xs, ys = [0.0], [0.0]
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = env.step(action)
            xs.append(infos[0]["x"])
            ys.append(infos[0]["y"])
            if dones[0]:
                out.append((infos[0].get("reached_goal", False), infos[0].get("fell", False),
                            infos[0]["episode"]["l"] * 0.02, xs, ys, goal))
                break
    return out


class GoalCallback(BaseCallback):
    """Cada `every` pasos mide el % de llegadas y guarda el mejor checkpoint."""

    def __init__(self, train_env, eval_env, every, seeds, prefix, writer, fh):
        super().__init__()
        self.train_env, self.eval_env, self.every, self.seeds = train_env, eval_env, every, seeds
        self.prefix, self.writer, self.fh = prefix, writer, fh
        self.next_eval, self.best = every, -1.0

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self.eval_env.obs_rms = self.train_env.obs_rms
            eps = run_episodes(self.model, self.eval_env, self.seeds)
            succ = 100 * np.mean([e[0] for e in eps])
            self.writer.writerow([self.num_timesteps, f"{succ:.1f}"])
            self.fh.flush()
            print(f"  {self.num_timesteps:>8,} pasos -> llega {succ:5.1f}%", flush=True)
            if succ >= self.best:
                self.best = succ
                self.model.save(f"{self.prefix}_best")
                self.train_env.save(f"{self.prefix}_best_vecnorm.pkl")
        return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="transfer", choices=["transfer", "cero"])
    p.add_argument("--source", default="results/politica_unica_hibrido_d0-15_s42",
                   help="política de equilibrio de la que se parte (sin _best)")
    p.add_argument("--dist", type=float, default=100.0)
    p.add_argument("--reward", default="progreso", choices=["progreso", "paper"])
    p.add_argument("--train-delay", nargs=2, type=int, default=[0, 15])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--max-seconds", type=float, default=90.0)
    p.add_argument("--curve-every", type=int, default=25_000)
    p.add_argument("--delays", nargs="+", type=int, default=list(range(16)))
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    lo, hi = args.train_delay
    prefix = os.path.join(args.out, f"navegacion_{args.init}_{args.reward}_d{lo}-{hi}_s{args.seed}")
    predict = {k: numpy_predict(joblib.load(os.path.join(args.out, f"modelo_{k}_mlp.joblib")))
               for k in ["ventana", "completo"]}

    # 1. entrenamiento
    train_env = VecNormalize(DummyVecEnv(
        [make_env(predict, (lo, hi), args.dist, args.reward, args.max_seconds, args.seed + i) for i in range(4)]),
        norm_reward=False, clip_obs=10.0)
    eval_env = VecNormalize(DummyVecEnv(
        [make_env(predict, (lo, hi), args.dist, args.reward, args.max_seconds, args.seed + 10_000)]),
        norm_reward=False, clip_obs=10.0, training=False)
    model = make_ppo(train_env, args.seed)
    if args.init == "transfer":
        transfer(model, args.source)
    with open(f"{prefix}_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timesteps", "success_pct"])
        callback = GoalCallback(train_env, eval_env, args.curve_every,
                                [200_000 + i for i in range(5)], prefix, w, f)
        model.learn(total_timesteps=args.timesteps, callback=callback)

    # 2. evaluación del mejor checkpoint con cada retardo
    model = PPO.load(f"{prefix}_best")
    seeds = [100_000 + i for i in range(args.eval_episodes)]
    rows, trajs = [], {}
    for d in args.delays:
        env = VecNormalize.load(f"{prefix}_best_vecnorm.pkl", DummyVecEnv(
            [make_env(predict, d, args.dist, args.reward, args.max_seconds, args.seed + 20_000)]))
        eps = run_episodes(model, env, seeds)
        trajs[d] = eps
        succ = 100 * np.mean([e[0] for e in eps])
        fell = 100 * np.mean([e[1] for e in eps])
        t_ok = np.mean([e[2] for e in eps if e[0]]) if succ > 0 else float("nan")
        rows.append([d, f"{succ:.1f}", f"{fell:.1f}", f"{t_ok:.1f}"])
        print(f"d={d:2d} | llega {succ:5.1f}%, se cae {fell:5.1f}%, tarda {t_ok:5.1f} s", flush=True)
        env.close()

    with open(f"{prefix}_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delay_steps", "success_pct", "fell_pct", "seconds_to_goal"])
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [d for d in (0, 8, 12) if d in trajs]
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 5))
    for ax, d in zip(np.atleast_1d(axes), show):
        for ok, _, _, xs, ys, goal in trajs[d]:
            line, = ax.plot(xs, ys, lw=1, color="tab:green" if ok else "tab:red")
            ax.add_patch(plt.Circle(goal, GOAL_RADIUS, fill=False, color=line.get_color()))
        ax.plot(0, 0, "ko")
        ax.set_aspect("equal")
        ax.set_title(f"d = {d} ({d * 20} ms)")
        ax.grid(alpha=0.4)
    fig.suptitle(f"Navegación ({args.init}, recompensa {args.reward}): verde llega, rojo no")
    plt.tight_layout()
    plt.savefig(f"{prefix}_trayectorias.png", dpi=150)
    print("guardado en", args.out)
