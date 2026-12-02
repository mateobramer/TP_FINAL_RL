"""
Barrido PPO + MLP sobre BicycleEnv (task="balance", acciones discretas).

Variantes:
  a: estado completo, una observación.
  b: estado parcial [theta, omega], una observación.
  c: estado parcial [theta, omega], ventana de 3 observaciones.
  d: igual que c + historial de acciones físicas [T, d].

--resume saltea corridas completas que ya figuran en el CSV.
--early-stop detiene el entrenamiento apenas la política determinista
alcanza max_seconds en todos los episodios de evaluación periódica.
--skip-after-fail corta los delays superiores de una variante si todas
las semillas de un delay quedan por debajo de --fail-threshold (50 s).
"""
import argparse
import csv
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if (
    not os.path.exists(os.path.join(ROOT_DIR, "bicycle_env.py"))
    and not os.path.exists(os.path.join(ROOT_DIR, "bicycle.py"))
    and not os.path.exists(os.path.join(ROOT_DIR, "bicycle_env_modificado.py"))
):
    ROOT_DIR = os.path.dirname(ROOT_DIR)
sys.path.insert(0, ROOT_DIR)

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

try:
    from bicycle import BicycleEnv, SensorWrapper
except ImportError:
    try:
        from bicycle_env_modificado import BicycleEnv, SensorWrapper
    except ImportError:
        from bicycle_env import BicycleEnv, SensorWrapper


CFG = {
    "a": dict(keep=None, window=1),
    "b": dict(keep=[0, 2], window=1),
    "c": dict(keep=[0, 2], window=3),
    "d": dict(keep=[0, 2], window=3, with_actions=True),
}

LABELS = {
    "a": "(a) Completo [theta, theta_dot, omega, omega_dot, omega_ddot]",
    "b": "(b) Parcial [theta, omega] (k=1)",
    "c": "(c) Parcial [theta, omega] (k=3)",
    "d": "(d) Parcial + acciones fisicas (k=3)",
}

CSV_HEADER = [
    "variant", "delay_steps", "delay_ms", "seed",
    "mean_seconds", "std_seconds", "median_seconds",
    "success_pct", "best_curve_seconds", "converged_steps", "train_sec"
]


def linear_schedule(initial_value: float, min_ratio: float = 0.05):
    def func(progress_remaining: float) -> float:
        return initial_value * max(min_ratio, progress_remaining)
    return func


def make_env(
    variant: str, delay: int, frame_skip: int,
    max_seconds: float, seed: int
):
    def _init():
        base = BicycleEnv(
            task="balance",
            action_mode="discrete",
            dt=0.01,
            frame_skip=frame_skip,
            max_seconds=max_seconds,
            noise_cm=2.0,
        )
        wrapped = SensorWrapper(base, delay=delay, **CFG[variant])
        mon = Monitor(wrapped)
        mon.reset(seed=seed)
        return mon
    return _init


def evaluate_policy(
    model: PPO,
    eval_env: VecNormalize,
    n_episodes: int,
    dt_step: float,
    eval_seeds=None,
) -> list[float]:
    eval_env.training = False
    eval_env.norm_reward = False

    if eval_seeds is None:
        eval_seeds = [100_000 + i for i in range(n_episodes)]

    durations = []
    for i in range(n_episodes):
        eval_env.seed(int(eval_seeds[i]))
        obs = eval_env.reset()
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = eval_env.step(action)
            if dones[0]:
                info = infos[0]
                duration = info.get("elapsed_seconds")
                if duration is None:
                    duration = info.get("episode", {}).get("l", 0) * dt_step
                durations.append(float(duration))
                break

    return durations


class CurveCallback(BaseCallback):
    """Evalúa periódicamente, guarda la curva, conserva el mejor checkpoint y aplica early stopping."""

    def __init__(
        self, train_env, eval_env, every, n_episodes, dt_step,
        writer, file_handle, meta, best_prefix, eval_seeds,
        max_seconds, early_stop=False, early_stop_hits=2
    ):
        super().__init__()
        self.train_env = train_env
        self.eval_env = eval_env
        self.every = every
        self.n_episodes = n_episodes
        self.dt_step = dt_step
        self.writer = writer
        self.fh = file_handle
        self.meta = meta
        self.best_prefix = best_prefix
        self.eval_seeds = eval_seeds
        self.max_seconds = max_seconds
        self.early_stop = early_stop
        self.early_stop_hits = early_stop_hits

        self.best_mean_s = -1.0
        self.next_eval = every
        self.consecutive_solved = 0
        self.converged_steps = None

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.eval_env.obs_rms = self.train_env.obs_rms
            durs = evaluate_policy(
                self.model,
                self.eval_env,
                self.n_episodes,
                self.dt_step,
                self.eval_seeds,
            )
            mean_s = float(np.mean(durs))
            min_s = float(np.min(durs))
            self.writer.writerow([
                *self.meta, self.num_timesteps, f"{mean_s:.2f}"
            ])
            self.fh.flush()

            if mean_s >= self.best_mean_s:
                self.best_mean_s = mean_s
                self.model.save(f"{self.best_prefix}_best")
                self.train_env.save(
                    f"{self.best_prefix}_best_vecnorm.pkl"
                )

            solved_now = min_s >= (self.max_seconds - 1e-3)
            if solved_now:
                self.consecutive_solved += 1
                if self.converged_steps is None:
                    self.converged_steps = self.num_timesteps
            else:
                self.consecutive_solved = 0
                self.converged_steps = None

            print(
                f"      curva: {self.num_timesteps:>9,} pasos -> "
                f"{mean_s:6.1f} s (min: {min_s:6.1f} s, mejor: {self.best_mean_s:6.1f} s)",
                flush=True,
            )
            self.next_eval += self.every

            if self.early_stop and self.consecutive_solved >= self.early_stop_hits:
                print(
                    f"      [EarlyStop] Resuelto ({self.consecutive_solved}/{self.early_stop_hits} "
                    f"evaluaciones seguidas en {self.max_seconds:.0f} s). "
                    f"Convergencia en {self.converged_steps:,} pasos.",
                    flush=True,
                )
                return False

        return True


def load_completed(csv_path: str) -> dict[tuple[str, int, int], dict]:
    done = {}
    if not os.path.exists(csv_path):
        return done
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[(
                row["variant"],
                int(row["delay_steps"]),
                int(row["seed"]),
            )] = row
    return done


def _fmt_steps(steps: float) -> str:
    if steps >= 1_000_000:
        return f"{steps / 1_000_000:.2f}M"
    return f"{steps / 1_000:.0f}k"


def plot_heatmap(csv_path: str, out_png: str, max_timesteps: int, dt_step: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    variants = [
        v for v in "abcd"
        if any(r["variant"] == v for r in rows)
    ]
    delays = sorted({int(r["delay_steps"]) for r in rows})
    ms_of = {
        d: d * dt_step * 1000.0 for d in delays
    }

    mean_k = np.full((len(variants), len(delays)), np.nan)
    std_k = np.full_like(mean_k, np.nan)
    conv_counts = np.zeros((len(variants), len(delays)), dtype=int)
    total_counts = np.zeros((len(variants), len(delays)), dtype=int)

    for i, variant in enumerate(variants):
        for j, delay in enumerate(delays):
            cell_rows = [
                r for r in rows
                if r["variant"] == variant
                and int(r["delay_steps"]) == delay
            ]
            total_counts[i, j] = len(cell_rows)
            conv_vals = [
                float(r["converged_steps"])
                for r in cell_rows
                if r.get("converged_steps") and r["converged_steps"].strip() != ""
            ]
            conv_counts[i, j] = len(conv_vals)
            if conv_vals:
                mean_k[i, j] = np.mean(conv_vals) / 1000.0
                std_k[i, j] = np.std(conv_vals) / 1000.0

    fig, ax = plt.subplots(
        figsize=(
            max(7.0, 1.45 * len(delays) + 4.5),
            max(3.2, 1.05 * len(variants) + 2.2),
        )
    )

    cmap = plt.get_cmap("YlGnBu_r").copy()
    cmap.set_bad(color="#e5e7eb")  # Gris claro para celdas sin convergencia

    vmax_k = (
        np.nanmax(mean_k) * 1.15
        if np.any(~np.isnan(mean_k))
        else max_timesteps / 1000.0
    )
    im = ax.imshow(
        mean_k, cmap=cmap, vmin=0,
        vmax=vmax_k, aspect="auto"
    )

    ax.set_xticks(range(len(delays)))
    ax.set_xticklabels([
        f"{d}\n({ms_of[d]:.0f} ms)" for d in delays
    ])
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels([LABELS[v] for v in variants])

    for i in range(len(variants)):
        for j in range(len(delays)):
            tot = total_counts[i, j]
            conv = conv_counts[i, j]
            if not np.isnan(mean_k[i, j]):
                m_steps = mean_k[i, j] * 1000.0
                s_steps = std_k[i, j] * 1000.0
                # Con YlGnBu_r, valores bajos son oscuros y valores altos son claros
                color = "white" if mean_k[i, j] < vmax_k * 0.45 else "black"
                sub = f"\n({conv}/{tot} seeds)" if conv < tot else ""
                ax.text(
                    j, i,
                    f"{_fmt_steps(m_steps)}\n(±{_fmt_steps(s_steps)}){sub}",
                    ha="center", va="center",
                    color=color, fontsize=8.5, fontweight="bold",
                )
            else:
                label_txt = "No conv." if tot > 0 else "Omitido\n(> tope)"
                ax.text(
                    j, i,
                    label_txt,
                    ha="center", va="center",
                    color="#4b5563", fontsize=8.5, style="italic",
                )

    plt.colorbar(im, ax=ax, label="Pasos hasta converger (miles de pasos)")
    ax.set_xlabel("Retardo de sensores (pasos / ms)")
    ax.set_title("PPO + MLP — Eficiencia muestral (pasos hasta equilibrar 200 s)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--variants", nargs="+", default=["a", "c", "d"],
        choices=["a", "b", "c", "d"]
    )
    p.add_argument(
        "--delays", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 8, 10, 12],
        help="delays en pasos de decisión (ordenados de menor a mayor)"
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 123, 999]
    )
    p.add_argument(
        "--tag", default="",
        help="sufijo para separar resultados (CSV, modelos y gráfico)"
    )
    p.add_argument("--timesteps", type=int, default=7_500_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=200.0)
    p.add_argument("--frame-skip", type=int, default=2)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument(
        "--curve-every", type=int, default=25_000,
        help="evalúa cada tantos pasos y guarda la curva"
    )
    p.add_argument("--curve-episodes", type=int, default=5)
    p.add_argument(
        "--early-stop", action="store_true",
        help="detiene la corrida al resolver --early-stop-hits evaluaciones seguidas"
    )
    p.add_argument(
        "--early-stop-hits", type=int, default=2,
        help="cantidad de evaluaciones consecutivas en max_seconds para cortar"
    )
    p.add_argument(
        "--skip-after-fail", action="store_true",
        help="corta los delays mayores de una variante si todas las semillas de un delay quedan < --fail-threshold"
    )
    p.add_argument(
        "--fail-threshold", type=float, default=50.0,
        help="umbral mínimo (s) en mejor curva o media final para considerar que un delay aprendió"
    )
    p.add_argument(
        "--target-kl", type=float, default=0.015,
        help="límite de divergencia KL por update (0 para desactivar)"
    )
    p.add_argument(
        "--resume", action="store_true",
        help="saltea corridas completas ya registradas en el CSV"
    )
    p.add_argument(
        "--out", default=os.path.join(ROOT_DIR, "results")
    )
    args = p.parse_args()

    if args.n_envs < 1:
        p.error("--n-envs debe ser >= 1")
    if args.frame_skip < 1:
        p.error("--frame-skip debe ser >= 1")
    if args.eval_episodes < 1 or args.curve_episodes < 1:
        p.error("la cantidad de episodios de evaluación debe ser >= 1")
    if any(d < 0 for d in args.delays):
        p.error("los delays deben ser >= 0")
    if args.early_stop and args.curve_every <= 0:
        args.curve_every = 25_000
    if args.early_stop_hits < 1:
        p.error("--early-stop-hits debe ser >= 1")

    args.delays = sorted(args.delays)

    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.out, exist_ok=True)
    models_dir = os.path.join(
        args.out, f"models_sweep_ppo{suffix}"
    )
    os.makedirs(models_dir, exist_ok=True)

    csv_path = os.path.join(
        args.out, f"sweep_ppo_results{suffix}.csv"
    )
    curve_path = os.path.join(
        args.out, f"learning_curve{suffix}.csv"
    )

    if os.path.exists(csv_path) and not args.resume:
        sys.exit(
            f"Ya existe {csv_path}. Usá --resume para saltear "
            "corridas completas o --tag NOMBRE para guardar aparte."
        )

    completed = load_completed(csv_path) if args.resume else {}
    new_file = not os.path.exists(csv_path)

    dt_step = 0.01 * args.frame_skip
    n_steps_per_env = max(64, 2048 // args.n_envs)
    total_runs = (
        len(args.variants) * len(args.delays) * len(args.seeds)
    )
    run_idx = 0
    t_global = time.time()

    final_eval_seeds = [100_000 + i for i in range(args.eval_episodes)]
    curve_eval_seeds = [
        200_000 + i for i in range(args.curve_episodes)
    ]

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
            curve_w.writerow([
                "variant", "delay_steps", "seed",
                "timesteps", "mean_seconds"
            ])
            curve_f.flush()

    print(
        f"Grilla: variantes={args.variants} delays={args.delays} "
        f"semillas={args.seeds} -> hasta {total_runs} corridas de "
        f"{args.timesteps:,} pasos | early_stop={args.early_stop} | "
        f"skip_after_fail={args.skip_after_fail} (<{args.fail_threshold}s) | "
        f"tag='{args.tag}'\n",
        flush=True,
    )

    target_kl = args.target_kl if args.target_kl > 0 else None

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
                        print(
                            f"[{run_idx:2d}/{total_runs}] ({var}) "
                            f"d={dly} seed={seed} -> YA COMPLETADA ({prev_best:.1f} s)",
                            flush=True,
                        )
                        continue

                    delay_ms = dly * dt_step * 1000.0
                    run_tag = f"ppo_{var}_d{dly}_s{seed}"
                    best_prefix = os.path.join(models_dir, run_tag)

                    train_env = DummyVecEnv([
                        make_env(
                            var, dly, args.frame_skip,
                            args.max_seconds, seed + i
                        )
                        for i in range(args.n_envs)
                    ])
                    train_env = VecNormalize(
                        train_env,
                        norm_obs=True,
                        norm_reward=False,
                        clip_obs=10.0,
                    )

                    eval_env = DummyVecEnv([
                        make_env(
                            var, dly, args.frame_skip,
                            args.max_seconds, seed + 10_000
                        )
                    ])
                    eval_env = VecNormalize(
                        eval_env,
                        norm_obs=True,
                        norm_reward=False,
                        clip_obs=10.0,
                    )
                    eval_env.training = False

                    model = PPO(
                        "MlpPolicy",
                        train_env,
                        learning_rate=linear_schedule(3e-4, min_ratio=0.05),
                        n_steps=n_steps_per_env,
                        batch_size=128,
                        n_epochs=10,
                        gamma=0.995,
                        gae_lambda=0.95,
                        clip_range=0.2,
                        target_kl=target_kl,
                        ent_coef=0.003,
                        policy_kwargs=dict(net_arch=[64, 64]),
                        seed=seed,
                        verbose=0,
                    )

                    callback = None
                    if curve_w is not None:
                        callback = CurveCallback(
                            train_env,
                            eval_env,
                            args.curve_every,
                            args.curve_episodes,
                            dt_step,
                            curve_w,
                            curve_f,
                            [var, dly, seed],
                            best_prefix,
                            curve_eval_seeds,
                            max_seconds=args.max_seconds,
                            early_stop=args.early_stop,
                            early_stop_hits=args.early_stop_hits,
                        )

                    t_train = time.time()
                    model.learn(
                        total_timesteps=args.timesteps,
                        callback=callback,
                    )
                    train_sec = time.time() - t_train

                    has_best = (
                        callback is not None
                        and callback.best_mean_s >= 0
                        and os.path.exists(f"{best_prefix}_best.zip")
                        and os.path.exists(
                            f"{best_prefix}_best_vecnorm.pkl"
                        )
                    )

                    if has_best:
                        model = PPO.load(f"{best_prefix}_best")
                        eval_env = VecNormalize.load(
                            f"{best_prefix}_best_vecnorm.pkl",
                            eval_env.venv,
                        )
                        eval_env.training = False
                        eval_env.norm_reward = False
                        best_curve_s = callback.best_mean_s
                        model.save(best_prefix)
                        eval_env.save(
                            os.path.join(
                                models_dir, f"vecnorm_{run_tag}.pkl"
                            )
                        )
                    else:
                        eval_env.obs_rms = train_env.obs_rms
                        best_curve_s = (
                            callback.best_mean_s
                            if callback and callback.best_mean_s >= 0
                            else float("nan")
                        )
                        model.save(best_prefix)
                        train_env.save(
                            os.path.join(
                                models_dir, f"vecnorm_{run_tag}.pkl"
                            )
                        )

                    durs = evaluate_policy(
                        model,
                        eval_env,
                        n_episodes=args.eval_episodes,
                        dt_step=dt_step,
                        eval_seeds=final_eval_seeds,
                    )

                    mean_s = float(np.mean(durs))
                    std_s = float(np.std(durs))
                    med_s = float(np.median(durs))
                    succ = float(
                        np.mean(
                            np.array(durs) >= args.max_seconds - 1e-3
                        ) * 100.0
                    )
                    conv_str = (
                        str(callback.converged_steps)
                        if (callback and callback.converged_steps is not None)
                        else ""
                    )

                    train_env.close()
                    eval_env.close()

                    best_achieved = max(
                        mean_s,
                        best_curve_s if np.isfinite(best_curve_s) else 0.0,
                    )
                    delay_scores.append(best_achieved)

                    writer.writerow([
                        var, dly, f"{delay_ms:.1f}", seed,
                        f"{mean_s:.2f}", f"{std_s:.2f}",
                        f"{med_s:.2f}", f"{succ:.1f}",
                        (
                            f"{best_curve_s:.2f}"
                            if np.isfinite(best_curve_s) else ""
                        ),
                        conv_str,
                        f"{train_sec:.1f}",
                    ])
                    csv_f.flush()

                    elapsed_min = (time.time() - t_global) / 60.0
                    conv_disp = f"{callback.converged_steps:,}" if conv_str else "no"
                    print(
                        f"[{run_idx:2d}/{total_runs}] ({var}) "
                        f"d={dly} ({delay_ms:3.0f} ms) s={seed:3d} | "
                        f"{mean_s:6.1f} ± {std_s:5.1f} s "
                        f"(éxito {succ:5.1f}%, conv {conv_disp}) | "
                        f"{train_sec:5.1f} s de train "
                        f"(total {elapsed_min:5.1f} min)",
                        flush=True,
                    )

                # Chequeo de corte por variante si todas las semillas fallaron (< fail_threshold)
                if (
                    args.skip_after_fail
                    and len(delay_scores) == len(args.seeds)
                    and max(delay_scores) < args.fail_threshold
                ):
                    remaining_delays = args.delays[dly_idx + 1:]
                    if remaining_delays:
                        skipped_runs = len(remaining_delays) * len(args.seeds)
                        run_idx += skipped_runs
                        print(
                            f"\n>>> [Corte por tope] Variante ({var}) no superó "
                            f"{args.fail_threshold:.0f} s en ninguna semilla con d={dly} "
                            f"(max={max(delay_scores):.1f} s). "
                            f"Salteando delays {remaining_delays} ({skipped_runs} corridas).\n",
                            flush=True,
                        )
                    break
    finally:
        csv_f.close()
        if curve_f:
            curve_f.close()

    plot_heatmap(
        csv_path,
        os.path.join(
            args.out, f"sweep_ppo_heatmap{suffix}.png"
        ),
        args.timesteps,
        dt_step,
    )
    print("\nListo. CSV y mapa de calor guardados en:", args.out)