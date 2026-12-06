"""
Etapa 2 de PLAN_MODELO.md: PPO + MLP desde cero sobre el estado estimado.

El agente recibe la información con `delay` pasos de atraso. ModelWrapper
toma la lectura atrasada, le aplica el modelo de dinámica d veces con las
acciones del hueco y le pasa a la política el estado completo estimado de t.

Requiere haber corrido antes modelo_dinamica.py (usa results/modelo_*_mlp.joblib).
Uso:  python ppo_con_modelo.py
"""
import argparse
import csv
import os
import time
from collections import deque

import gymnasium as gym
import joblib
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bicycle_env import BicycleEnv
from modelo_dinamica import ACTIONS, advance, base
from sweep_ppo import CSV_HEADER, CurveCallback, evaluate_policy, linear_schedule


def numpy_predict(model):
    """Misma cuenta que model.predict (MLP con ReLU), sin la sobrecarga de
    sklearn: predecir de a una muestra es ~30 veces más rápido."""
    x_sc, mlp, y_sc = model.regressor_[0], model.regressor_[1], model.transformer_

    def f(x):
        h = (x - x_sc.mean_) / x_sc.scale_
        for W, b in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1]):
            h = np.maximum(h @ W + b, 0.0)
        return (h @ mlp.coefs_[-1] + mlp.intercepts_[-1]) * y_sc.scale_ + y_sc.mean_
    return f


class ModelWrapper(gym.Wrapper):
    """kind: "ventana", "completo", "hibrido" (primer paso ventana, el resto completo)
    o "sin_modelo" (lectura atrasada tal cual).
    predict: {"ventana": f, "completo": f}.
    delay: entero, o (min, max) para sortear un retardo distinto en cada episodio.
    Si la observación trae algo más después de los 5 valores (el ángulo a la
    meta en task="goal"), se pasa tal cual, con el mismo atraso."""

    def __init__(self, env, kind, predict, delay):
        super().__init__(env)
        self.kind, self.predict = kind, predict
        self.delay_range = tuple(delay) if isinstance(delay, (tuple, list)) else (delay, delay)
        self.observation_space = spaces.Box(-np.inf, np.inf, env.observation_space.shape, np.float32)

    def _estimate(self):
        S = np.array(self.states)
        extra = S[2, 5:]                         # ángulo a la meta atrasado (vacío en "balance")
        S = S[:, :5]
        if self.kind == "sin_modelo":            # la política ve directamente la lectura atrasada
            return np.concatenate([S[2], extra]).astype(np.float32)
        s = S[2:3]                               # lectura atrasada (t-d), estado completo
        h = S[:3, [0, 2]].reshape(1, 6)          # ventana [θ, ω] x3
        kinds = [self.kind] * len(self.actions)
        if self.kind == "hibrido":
            kinds = ["ventana"] + ["completo"] * (len(self.actions) - 1)
        for kind, a in zip(kinds, self.actions):
            x = s if kind == "completo" else h
            s = base(kind, x) + self.predict[kind](np.hstack([x, a[None]]))
            h = advance("ventana", h, s)
        return np.concatenate([s[0], extra]).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        lo, hi = self.delay_range
        d = int(self.np_random.integers(lo, hi + 1))
        self.states = deque([obs] * (d + 3), maxlen=d + 3)          # estados de t-d-2 a t
        self.actions = deque([np.zeros(2)] * d, maxlen=d)           # acciones [T, d] de t-d a t-1
        return self._estimate(), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.states.append(obs)
        self.actions.append(ACTIONS[int(action)])
        return self._estimate(), r, term, trunc, info


def make_env(kind, predict, delay, max_seconds, seed):
    def _init():
        env = BicycleEnv(task="balance", action_mode="discrete", dt=0.01,
                         frame_skip=2, max_seconds=max_seconds, noise_cm=2.0)
        mon = Monitor(ModelWrapper(env, kind, predict, delay))
        mon.reset(seed=seed)
        return mon
    return _init


def make_ppo(env, seed):
    """Mismos hiperparámetros que sweep_ppo.py."""
    return PPO("MlpPolicy", env, learning_rate=linear_schedule(3e-4),
               n_steps=2048 // env.num_envs, batch_size=128, n_epochs=10, gamma=0.995,
               gae_lambda=0.95, clip_range=0.2, target_kl=0.015, ent_coef=0.003,
               policy_kwargs=dict(net_arch=[64, 64]), seed=seed, verbose=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["ventana", "completo"],
                   choices=["ventana", "completo", "hibrido"])
    p.add_argument("--delays", nargs="+", type=int, default=[2, 3, 4, 5])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999])
    p.add_argument("--timesteps", type=int, default=400_000)
    p.add_argument("--max-seconds", type=float, default=200.0)
    p.add_argument("--curve-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="", help="sufijo para no pisar resultados anteriores")
    args = p.parse_args()

    n_envs, dt_step = 4, 0.02
    suffix = f"_{args.tag}" if args.tag else ""
    models_dir = os.path.join(args.out, f"models_ppo_con_modelo{suffix}")
    os.makedirs(models_dir, exist_ok=True)
    csv_f = open(os.path.join(args.out, f"ppo_con_modelo_results{suffix}.csv"), "w", newline="")
    curve_f = open(os.path.join(args.out, f"ppo_con_modelo_curve{suffix}.csv"), "w", newline="")
    writer, curve_w = csv.writer(csv_f), csv.writer(curve_f)
    writer.writerow(CSV_HEADER)
    curve_w.writerow(["variant", "delay_steps", "seed", "timesteps", "mean_seconds"])

    predict = {k: numpy_predict(joblib.load(os.path.join(args.out, f"modelo_{k}_mlp.joblib")))
               for k in ["ventana", "completo"]}
    for kind in args.models:
        for delay in args.delays:
            for seed in args.seeds:
                run_tag = os.path.join(models_dir, f"ppo_{kind}_d{delay}_s{seed}")
                train_env = VecNormalize(DummyVecEnv(
                    [make_env(kind, predict, delay, args.max_seconds, seed + i) for i in range(n_envs)]),
                    norm_reward=False, clip_obs=10.0)
                eval_env = VecNormalize(DummyVecEnv(
                    [make_env(kind, predict, delay, args.max_seconds, seed + 10_000)]),
                    norm_reward=False, clip_obs=10.0, training=False)

                model = make_ppo(train_env, seed)
                callback = CurveCallback(
                    train_env, eval_env, args.curve_every, 5, dt_step, curve_w, curve_f,
                    [kind, delay, seed], run_tag, [200_000 + i for i in range(5)],
                    max_seconds=args.max_seconds, early_stop=True)

                t0 = time.time()
                model.learn(total_timesteps=args.timesteps, callback=callback)
                train_sec = time.time() - t0

                # evaluación final con el mejor checkpoint
                model = PPO.load(f"{run_tag}_best")
                eval_env = VecNormalize.load(f"{run_tag}_best_vecnorm.pkl", eval_env.venv)
                durs = np.array(evaluate_policy(model, eval_env, args.eval_episodes, dt_step,
                                                [100_000 + i for i in range(args.eval_episodes)]))
                succ = np.mean(durs >= args.max_seconds - 1e-3) * 100
                conv = callback.converged_steps
                writer.writerow([kind, delay, f"{delay * dt_step * 1000:.1f}", seed,
                                 f"{durs.mean():.2f}", f"{durs.std():.2f}", f"{np.median(durs):.2f}",
                                 f"{succ:.1f}", f"{callback.best_mean_s:.2f}",
                                 conv if conv is not None else "", f"{train_sec:.1f}"])
                csv_f.flush()
                print(f"({kind}) d={delay} seed={seed} | {durs.mean():6.1f} s, éxito {succ:5.1f}%, "
                      f"conv {conv if conv is not None else 'no'} | {train_sec / 60:.1f} min", flush=True)
                train_env.close()
                eval_env.close()

    csv_f.close()
    curve_f.close()
