"""
Una sola política para todos los retardos.

1. Entrena PPO en un modo (--train-kind) sorteando en cada episodio un retardo
   dentro de --train-delay. Por defecto: estado verdadero sin retardo (d = 0).
2. Sin reentrenar, la evalúa con d = 0 a 15 en cuatro modos:
   sin_modelo (lectura atrasada tal cual), ventana, completo e hibrido.

Requiere haber corrido antes modelo_dinamica.py.
Uso:  python politica_unica.py
      python politica_unica.py --train-kind hibrido --train-delay 0 15
"""
import argparse
import csv
import os

import joblib
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ppo_con_modelo import make_env, make_ppo, numpy_predict
from sweep_ppo import CurveCallback, evaluate_policy

KINDS = ["sin_modelo", "ventana", "completo", "hibrido"]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-kind", default="sin_modelo", choices=KINDS)
    p.add_argument("--train-delay", nargs=2, type=int, default=[0, 0],
                   help="rango de retardos (min max) sorteados en cada episodio de entrenamiento")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timesteps", type=int, default=400_000)
    p.add_argument("--max-seconds", type=float, default=200.0)
    p.add_argument("--delays", nargs="+", type=int, default=list(range(16)))
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    dt_step = 0.02
    lo, hi = args.train_delay
    prefix = os.path.join(args.out, f"politica_unica_{args.train_kind}_d{lo}-{hi}_s{args.seed}")
    predict = {k: numpy_predict(joblib.load(os.path.join(args.out, f"modelo_{k}_mlp.joblib")))
               for k in ["ventana", "completo"]}

    # 1. entrenamiento (con d = 0 el wrapper devuelve el estado verdadero)
    train_env = VecNormalize(DummyVecEnv(
        [make_env(args.train_kind, predict, (lo, hi), args.max_seconds, args.seed + i)
         for i in range(4)]),
        norm_reward=False, clip_obs=10.0)
    eval_env = VecNormalize(DummyVecEnv(
        [make_env(args.train_kind, predict, (lo, hi), args.max_seconds, args.seed + 10_000)]),
        norm_reward=False, clip_obs=10.0, training=False)
    with open(f"{prefix}_curve.csv", "w", newline="") as f:
        callback = CurveCallback(train_env, eval_env, 5000, 5, dt_step, csv.writer(f), f,
                                 [args.train_kind, f"{lo}-{hi}", args.seed], prefix, [200_000 + i for i in range(5)],
                                 max_seconds=args.max_seconds, early_stop=True)
        make_ppo(train_env, args.seed).learn(total_timesteps=args.timesteps, callback=callback)
    print(f"entrenada: convergió en {callback.converged_steps} pasos", flush=True)

    # 2. evaluación sin reentrenar en cada modo y retardo
    model = PPO.load(f"{prefix}_best")
    seeds = [100_000 + i for i in range(args.eval_episodes)]
    rows = []
    for kind in KINDS:
        for d in args.delays:
            if kind == "hibrido" and d == 0:     # el híbrido necesita d >= 1
                continue
            env = VecNormalize.load(f"{prefix}_best_vecnorm.pkl", DummyVecEnv(
                [make_env(kind, predict, d, args.max_seconds, args.seed + 20_000)]))
            durs = np.array(evaluate_policy(model, env, args.eval_episodes, dt_step, seeds))
            succ = np.mean(durs >= args.max_seconds - 1e-3) * 100
            rows.append([kind, d, f"{durs.mean():.2f}", f"{succ:.1f}"])
            print(f"{kind:10s} d={d:2d} | {durs.mean():6.1f} s, éxito {succ:5.1f}%", flush=True)
            env.close()

    with open(f"{prefix}_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modo", "delay_steps", "mean_seconds", "success_pct"])
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4.5))
    for kind in KINDS:
        pts = [(r[1] * dt_step * 1000, float(r[3])) for r in rows if r[0] == kind]
        plt.plot(*zip(*pts), marker="o", label=kind)
    plt.xlabel("retardo (ms)")
    plt.ylabel("éxito (%)")
    plt.title(f"Una política ({args.train_kind}, d entre {lo} y {hi}), seed {args.seed}")
    plt.grid(alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{prefix}_eval.png", dpi=150)
    print("guardado en", args.out)
