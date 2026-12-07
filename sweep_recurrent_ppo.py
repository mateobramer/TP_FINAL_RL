"""
Barrido PPO recurrente (RecurrentPPO + MlpLstmPolicy, sb3-contrib) sobre
BicycleEnv (task="balance", acciones discretas).

Contraparte de sweep_ppo.py: mismas protecciones (VecNormalize, target_kl,
decaimiento lineal de lr, guardado de _best, registro de converged_steps,
--resume, --early-stop, --skip-after-fail) y mismo formato de CSV, para poder
comparar directamente MLP vs. LSTM.

Variantes:
  b    : parcial [theta, omega] retrasado d pasos, sin ventana (k=1).
         La memoria temporal queda a cargo de la LSTM.
  bact : igual que b + la acción anterior a_{t-1} (one-hot de 9 acciones).
         Con memoria recurrente alcanza con la última acción: la LSTM puede
         acumular por sí misma las acciones del lapso de retardo.
  a, c, d : las mismas de sweep_ppo.py (controles opcionales).

Uso:
  pip install sb3-contrib
  python sweep_recurrent_ppo.py --variants b bact --delays 0 2 3 4 5 \
      --tag lstm --curve-every 50000 --early-stop
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

try:
    from sb3_contrib import RecurrentPPO
except ImportError:
    sys.exit("Falta sb3-contrib: pip install sb3-contrib")

from sweep_ppo import (
    CFG as MLP_CFG,
    CSV_HEADER,
    LABELS as MLP_LABELS,
    ROOT_DIR,
    BicycleEnv,
    CurveCallback,
    SensorWrapper,
    evaluate_policy,
    linear_schedule,
    load_completed,
    plot_heatmap,
)


CFG = {
    **MLP_CFG,
    "bact": dict(keep=[0, 2], window=1),
}
PREV_ACTION = {"bact"}

LABELS = {
    "a": "(a) Completo + LSTM",
    "b": "(b) Parcial [theta, omega] + LSTM",
    "bact": "(b) Parcial + a(t-1) + LSTM",
    "c": "(c) Parcial k=3 + LSTM",
    "d": "(d) Parcial k=3 + acciones + LSTM",
}
assert set(LABELS) == set(CFG)


class PrevActionWrapper(gym.Wrapper):
    """Concatena a la observación la acción anterior en one-hot (ceros al inicio)."""

    def __init__(self, env):
        super().__init__(env)
        assert isinstance(env.action_space, spaces.Discrete)
        self.n_act = int(env.action_space.n)
        size = env.observation_space.shape[0] + self.n_act
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), np.float32)

    def _with(self, obs, action):
        onehot = np.zeros(self.n_act, dtype=np.float32)
        if action is not None:
            onehot[int(action)] = 1.0
        return np.concatenate([obs, onehot]).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._with(obs, None), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._with(obs, action), r, term, trunc, info


def make_env(variant, delay, frame_skip, max_seconds, seed):
    def _init():
        base = BicycleEnv(
            task="balance",
            action_mode="discrete",
            dt=0.01,
            frame_skip=frame_skip,
            max_seconds=max_seconds,
            noise_cm=2.0,
        )
        env = SensorWrapper(base, delay=delay, **CFG[variant])
        if variant in PREV_ACTION:
            env = PrevActionWrapper(env)
        mon = Monitor(env)
        mon.reset(seed=seed)
        return mon
    return _init


def build_envs(var, dly, args, seed):
    train_env = DummyVecEnv([
        make_env(var, dly, args.frame_skip, args.max_seconds, seed + i)
        for i in range(args.n_envs)
    ])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env = DummyVecEnv([
        make_env(var, dly, args.frame_skip, args.max_seconds, seed + 10_000)
    ])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    return train_env, eval_env


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["b"], choices=list(CFG))
    p.add_argument(
        "--delays", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5],
        help="delays en pasos de decisión (20 ms c/u con frame_skip=2)",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999])
    p.add_argument("--tag", default="", help="sufijo para separar resultados")
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=200.0)
    p.add_argument("--frame-skip", type=int, default=2)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--curve-every", type=int, default=50_000)
    p.add_argument("--curve-episodes", type=int, default=5)
    p.add_argument("--early-stop", action="store_true")
    p.add_argument("--early-stop-hits", type=int, default=2)
    p.add_argument("--skip-after-fail", action="store_true")
    p.add_argument("--fail-threshold", type=float, default=50.0)
    p.add_argument("--target-kl", type=float, default=0.015,
                   help="límite KL por update (0 para desactivar)")
    p.add_argument("--lr-schedule", choices=["linear", "constant"], default="linear",
                   help="linear: decae con el presupuesto total; constant: 3e-4 fijo")
    p.add_argument("--lstm-hidden", type=int, default=64)
    p.add_argument("--n-steps", type=int, default=512,
                   help="pasos por env por rollout (secuencia de BPTT)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto",
                   help="cpu | mps | cuda | auto (auto = cuda si hay, si no cpu). "
                        "Ojo: con una LSTM chica y 4 envs, mps resultó ~5x más lento que cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", default=os.path.join(ROOT_DIR, "results"))
    args = p.parse_args()

    if args.n_envs < 1 or args.frame_skip < 1:
        p.error("--n-envs y --frame-skip deben ser >= 1")
    if args.eval_episodes < 1 or args.curve_episodes < 1:
        p.error("la cantidad de episodios de evaluación debe ser >= 1")
    if any(d < 0 for d in args.delays):
        p.error("los delays deben ser >= 0")
    if args.early_stop and args.curve_every <= 0:
        args.curve_every = 50_000
    args.delays = sorted(args.delays)
    return args


def main():
    args = parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.out, exist_ok=True)
    models_dir = os.path.join(args.out, f"models_sweep_rppo{suffix}")
    os.makedirs(models_dir, exist_ok=True)
    csv_path = os.path.join(args.out, f"sweep_rppo_results{suffix}.csv")
    curve_path = os.path.join(args.out, f"learning_curve_rppo{suffix}.csv")

    if os.path.exists(csv_path) and not args.resume:
        sys.exit(
            f"Ya existe {csv_path}. Usá --resume para saltear "
            "corridas completas o --tag NOMBRE para guardar aparte."
        )

    completed = load_completed(csv_path) if args.resume else {}
    new_file = not os.path.exists(csv_path)

    dt_step = 0.01 * args.frame_skip
    total_runs = len(args.variants) * len(args.delays) * len(args.seeds)
    run_idx = 0
    t_global = time.time()
    final_eval_seeds = [100_000 + i for i in range(args.eval_episodes)]
    curve_eval_seeds = [200_000 + i for i in range(args.curve_episodes)]
    target_kl = args.target_kl if args.target_kl > 0 else None

    csv_f = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    if new_file:
        writer.writerow(CSV_HEADER)
        csv_f.flush()

    curve_f = curve_w = None
    if args.curve_every > 0:
        curve_new = not os.path.exists(curve_path)
        curve_f = open(curve_path, "a", newline="", encoding="utf-8")
        curve_w = csv.writer(curve_f)
        if curve_new:
            curve_w.writerow(["variant", "delay_steps", "seed", "timesteps", "mean_seconds"])
            curve_f.flush()

    print(
        f"RecurrentPPO (LSTM {args.lstm_hidden}, device={args.device}) | variantes={args.variants} "
        f"delays={args.delays} semillas={args.seeds} -> hasta {total_runs} corridas "
        f"de {args.timesteps:,} pasos | early_stop={args.early_stop} | tag='{args.tag}'\n",
        flush=True,
    )

    try:
        for var in args.variants:
            for dly_idx, dly in enumerate(args.delays):
                delay_scores = []
                for seed in args.seeds:
                    run_idx += 1
                    if (var, dly, seed) in completed:
                        prev = completed[(var, dly, seed)]
                        prev_best = max(
                            float(prev["mean_seconds"]),
                            float(prev["best_curve_seconds"]) if prev.get("best_curve_seconds") else 0.0,
                        )
                        delay_scores.append(prev_best)
                        print(f"[{run_idx:2d}/{total_runs}] ({var}) d={dly} seed={seed} "
                              f"-> YA COMPLETADA ({prev_best:.1f} s)", flush=True)
                        continue

                    delay_ms = dly * dt_step * 1000.0
                    run_tag = f"rppo_{var}_d{dly}_s{seed}"
                    best_prefix = os.path.join(models_dir, run_tag)
                    train_env, eval_env = build_envs(var, dly, args, seed)

                    model = RecurrentPPO(
                        "MlpLstmPolicy",
                        train_env,
                        learning_rate=(linear_schedule(3e-4, min_ratio=0.05)
                                       if args.lr_schedule == "linear" else 3e-4),
                        n_steps=args.n_steps,
                        batch_size=args.batch_size,
                        n_epochs=10,
                        gamma=0.995,
                        gae_lambda=0.95,
                        clip_range=0.2,
                        target_kl=target_kl,
                        ent_coef=0.003,
                        policy_kwargs=dict(
                            lstm_hidden_size=args.lstm_hidden,
                            n_lstm_layers=1,
                            shared_lstm=False,
                            enable_critic_lstm=True,
                            net_arch=[64],
                        ),
                        seed=seed,
                        device=args.device,
                        verbose=0,
                    )

                    callback = None
                    if curve_w is not None:
                        callback = CurveCallback(
                            train_env, eval_env, args.curve_every, args.curve_episodes,
                            dt_step, curve_w, curve_f, [var, dly, seed], best_prefix,
                            curve_eval_seeds, max_seconds=args.max_seconds,
                            early_stop=args.early_stop, early_stop_hits=args.early_stop_hits,
                        )

                    t_train = time.time()
                    model.learn(total_timesteps=args.timesteps, callback=callback)
                    train_sec = time.time() - t_train

                    has_best = (
                        callback is not None
                        and callback.best_mean_s >= 0
                        and os.path.exists(f"{best_prefix}_best.zip")
                        and os.path.exists(f"{best_prefix}_best_vecnorm.pkl")
                    )
                    vecnorm_path = os.path.join(models_dir, f"vecnorm_{run_tag}.pkl")
                    if has_best:
                        model = RecurrentPPO.load(f"{best_prefix}_best", device=args.device)
                        eval_env = VecNormalize.load(f"{best_prefix}_best_vecnorm.pkl", eval_env.venv)
                        eval_env.training = False
                        eval_env.norm_reward = False
                        best_curve_s = callback.best_mean_s
                        model.save(best_prefix)
                        eval_env.save(vecnorm_path)
                    else:
                        eval_env.obs_rms = train_env.obs_rms
                        best_curve_s = (
                            callback.best_mean_s
                            if callback and callback.best_mean_s >= 0 else float("nan")
                        )
                        model.save(best_prefix)
                        train_env.save(vecnorm_path)

                    durs = evaluate_policy(
                        model, eval_env, n_episodes=args.eval_episodes,
                        dt_step=dt_step, eval_seeds=final_eval_seeds,
                    )
                    mean_s, std_s, med_s = float(np.mean(durs)), float(np.std(durs)), float(np.median(durs))
                    succ = float(np.mean(np.array(durs) >= args.max_seconds - 1e-3) * 100.0)
                    conv = callback.converged_steps if callback else None
                    conv_str = str(conv) if conv is not None else ""

                    train_env.close()
                    eval_env.close()

                    delay_scores.append(max(mean_s, best_curve_s if np.isfinite(best_curve_s) else 0.0))
                    writer.writerow([
                        var, dly, f"{delay_ms:.1f}", seed,
                        f"{mean_s:.2f}", f"{std_s:.2f}", f"{med_s:.2f}", f"{succ:.1f}",
                        f"{best_curve_s:.2f}" if np.isfinite(best_curve_s) else "",
                        conv_str, f"{train_sec:.1f}",
                    ])
                    csv_f.flush()

                    elapsed_min = (time.time() - t_global) / 60.0
                    conv_disp = f"{conv:,}" if conv is not None else "no"
                    print(
                        f"[{run_idx:2d}/{total_runs}] ({var}) d={dly} ({delay_ms:3.0f} ms) "
                        f"s={seed:3d} | {mean_s:6.1f} ± {std_s:5.1f} s "
                        f"(éxito {succ:5.1f}%, conv {conv_disp}) | {train_sec:5.1f} s de train "
                        f"(total {elapsed_min:5.1f} min)",
                        flush=True,
                    )

                if (
                    args.skip_after_fail
                    and len(delay_scores) == len(args.seeds)
                    and max(delay_scores) < args.fail_threshold
                ):
                    remaining = args.delays[dly_idx + 1:]
                    if remaining:
                        run_idx += len(remaining) * len(args.seeds)
                        print(f"\n>>> [Corte por tope] ({var}) no superó {args.fail_threshold:.0f} s "
                              f"con d={dly}. Salteando delays {remaining}.\n", flush=True)
                    break
    finally:
        csv_f.close()
        if curve_f:
            curve_f.close()

    plot_heatmap(
        csv_path,
        os.path.join(args.out, f"sweep_rppo_heatmap{suffix}.png"),
        args.timesteps,
        dt_step,
        labels=LABELS,
        title="RecurrentPPO + LSTM — Eficiencia muestral (pasos hasta equilibrar 200 s)",
    )
    print("\nListo. CSV y mapa de calor guardados en:", args.out)


if __name__ == "__main__":
    main()
