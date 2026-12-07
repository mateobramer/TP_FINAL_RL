"""
Figuras del informe para el modelo de dinámica y la navegación con el estimador híbrido.

  figuras/equilibrio_modelo_vs_d.pdf : éxito y pasos hasta converger, D vs. estimadores.
  figuras/navegacion_hibrido.pdf     : navegación transfer vs. desde cero.

Usa los CSV y las políticas de results/ y el barrido definitivo de mateo/results/.
Uso:  python figuras_informe.py
"""
import csv
import os

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bicycle_env import GOAL_RADIUS
from navegacion import make_env, run_episodes
from ppo_con_modelo import numpy_predict

R, OUT = "results", "figuras"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.35})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def per_delay(rows, variant, col):
    """Media por retardo (en ms) de una columna, sobre las semillas."""
    out = {}
    for r in rows:
        if r["variant"] == variant and r[col] != "":
            out.setdefault(int(r["delay_steps"]) * 20, []).append(float(r[col]))
    return {d: np.mean(v) for d, v in sorted(out.items())}


def single_policy(prefix, mode="hibrido"):
    return {int(r["delay_steps"]) * 20: float(r["success_pct"])
            for r in read(f"{R}/{prefix}_eval.csv") if r["modo"] == mode}


# --- 1. equilibrio: D contra los estimadores con los mismos sensores ----------
sweep = read("mateo/results/sweep_ppo_results_definitivo.csv")
model = sum((read(f"{R}/ppo_con_modelo_results{s}.csv")
             for s in ["", "_delays_largos", "_ventana_extra"]), [])
curves = [
    ("D (sin modelo, una política por retardo)", per_delay(sweep, "d", "success_pct"), "k", "s"),
    ("Ventana (una política por retardo)", per_delay(model, "ventana", "success_pct"), "tab:orange", "^"),
    ("Híbrido, política entrenada con $d=0$", single_policy("politica_unica_sin_modelo_d0-0_s42"), "tab:blue", "o"),
    ("Híbrido, política entrenada con $d$ al azar", single_policy("politica_unica_hibrido_d0-15_s42"), "tab:green", "o"),
]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
for label, pts, c, m in curves:
    a.plot(list(pts), list(pts.values()), marker=m, ms=4, color=c, label=label)
a.set(xlabel="retardo (ms)", ylabel="éxito (%)", ylim=(-5, 105), title="(a) Éxito en equilibrio (200 s)")
a.legend(fontsize=7, loc="lower left")

for label, variant, rows, c, m in [("D", "d", sweep, "k", "s"), ("Ventana", "ventana", model, "tab:orange", "^")]:
    pts = per_delay(rows, variant, "converged_steps")
    b.plot(list(pts), list(pts.values()), marker=m, ms=4, color=c, label=label)
with open(f"{R}/politica_unica_hibrido_d0-15_s42_curve.csv") as f:   # sin encabezado
    conv = [(int(r[3]), float(r[4])) for r in csv.reader(f)]
conv_steps = next(s for (s, m), (_, m2) in zip(conv, conv[1:]) if m >= 200 and m2 >= 200)
b.axhline(conv_steps, color="tab:green", ls="--",
          label="Híbrido, una sola política para todos los retardos")
b.set(xlabel="retardo (ms)", ylabel="pasos de PPO hasta converger", yscale="log",
      title="(b) Costo en muestras")
b.legend(fontsize=7, loc="upper left")
plt.tight_layout()
os.makedirs(OUT, exist_ok=True)
plt.savefig(f"{OUT}/equilibrio_modelo_vs_d.pdf")
plt.close()

# --- 2. navegación: transfer vs. desde cero ---------------------------------
name = {"transfer": "Transfer", "cero": "Desde cero"}
fig = plt.figure(figsize=(10, 7.2))
a, b = fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2)
for init, c in [("transfer", "tab:purple"), ("cero", "tab:green")]:
    p = f"{R}/navegacion_{init}_progreso_d0-15_s42"
    ev = read(f"{p}_eval.csv")
    a.plot([int(r["delay_steps"]) * 20 for r in ev], [float(r["success_pct"]) for r in ev],
           marker="o", ms=3, color=c, label=name[init])
    cu = read(f"{p}_curve.csv")
    b.plot([int(r["timesteps"]) for r in cu], [float(r["success_pct"]) for r in cu],
           color=c, label=name[init])
a.set(xlabel="retardo (ms)", ylabel="llega a la meta (%)", ylim=(-5, 105),
      title="(a) Evaluación final (10 metas por retardo)")
a.legend(fontsize=7)
b.set(xlabel="pasos de entrenamiento", ylabel="llega a la meta (%)", ylim=(-5, 105),
      title="(b) Durante el entrenamiento (5 metas)")

predict = {k: numpy_predict(joblib.load(f"{R}/modelo_{k}_mlp.joblib")) for k in ["ventana", "completo"]}
d = 8
for i, init in enumerate(["transfer", "cero"]):
    p = f"{R}/navegacion_{init}_progreso_d0-15_s42"
    env = VecNormalize.load(f"{p}_best_vecnorm.pkl", DummyVecEnv(
        [make_env(predict, d, 100.0, "progreso", 90.0, 42 + 20_000)]))
    eps = run_episodes(PPO.load(f"{p}_best"), env, [100_000 + j for j in range(10)])
    ax = fig.add_subplot(2, 2, 3 + i)
    for ok, _, _, xs, ys, goal in eps:
        c = "tab:green" if ok else "tab:red"
        ax.plot(xs, ys, lw=1, color=c)
        ax.add_patch(plt.Circle(goal, GOAL_RADIUS, fill=False, color=c))
    ax.plot(0, 0, "ko", ms=4)
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)",
           title=f"({'cd'[i]}) {name[init]}, {d * 20} ms: llega a {sum(e[0] for e in eps)}/10")
plt.tight_layout()
plt.savefig(f"{OUT}/navegacion_hibrido.pdf")
print("guardado en", OUT)
