"""
Etapa 1 de PLAN_MODELO.md: modelo de dinámica de un paso, iterado d veces
para estimar el estado completo del presente a partir de lecturas atrasadas.

Dos modelos, los dos predicen el estado completo siguiente [θ, θ̇, ω, ω̇, ω̈]:
  ventana : 3 lecturas [θ, ω] + acción [T, d]
  completo: 1 lectura [θ, θ̇, ω, ω̇, ω̈] + acción [T, d]
Cada uno se entrena con regresión lineal y con un MLP.
Además se evalúa el híbrido: primer paso con ventana, el resto con completo.

Uso:  python modelo_dinamica.py
"""
import argparse
import csv
import os

import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bicycle_env import BicycleEnv

VARS = ["theta", "theta_dot", "omega", "omega_dot", "omega_ddot"]
# acción discreta i -> [T, d], mismo orden que BicycleEnv._decode
ACTIONS = np.array([[T, d] for T in (-2.0, 0.0, 2.0) for d in (-0.02, 0.0, 0.02)])


def collect(n_steps, seed):
    """Trayectorias con acciones aleatorias.
    S: estados, A: acción [T, d] tomada en cada estado, E: episodio de cada fila.
    El estado final de cada episodio se guarda con acción [0, 0] (no se usa)."""
    env = BicycleEnv(task="balance", frame_skip=2, max_seconds=200.0)
    rng = np.random.default_rng(seed)
    S, A, E = [], [], []
    ep = 0
    obs, _ = env.reset(seed=seed)
    while len(S) < n_steps:
        a = int(rng.integers(9))
        S.append(obs)
        A.append(ACTIONS[a])
        E.append(ep)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            S.append(obs)
            A.append([0.0, 0.0])
            E.append(ep)
            ep += 1
            obs, _ = env.reset(seed=seed + ep)
    return np.array(S, dtype=np.float64), np.array(A), np.array(E)


# --- lo que ve cada modelo ------------------------------------------------
def history(kind, S, k):
    """Entrada del modelo en el paso k (sin la acción)."""
    if kind == "completo":
        return S[k]
    return np.hstack([S[k - 2][:, [0, 2]], S[k - 1][:, [0, 2]], S[k][:, [0, 2]]])


def base(kind, h):
    """Valor al que se le suma el cambio predicho.
    completo: el estado actual. ventana: θ y ω de la última lectura, 0 en el resto."""
    if kind == "completo":
        return h
    b = np.zeros((len(h), 5))
    b[:, 0], b[:, 2] = h[:, 4], h[:, 5]
    return b


def advance(kind, h, s_next):
    """Nueva entrada a partir del estado predicho."""
    if kind == "completo":
        return s_next
    return np.hstack([h[:, 2:], s_next[:, [0, 2]]])


def make_regressor(name):
    reg = Ridge() if name == "lineal" else MLPRegressor(
        hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=300, random_state=0)
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), reg),
                                      transformer=StandardScaler())


def train(kind, name, S, A, E):
    k = np.arange(2, len(S) - 1)
    k = k[E[k - 2] == E[k + 1]]                 # las 4 filas del mismo episodio
    h = history(kind, S, k)
    model = make_regressor(name)
    model.fit(np.hstack([h, A[k]]), S[k + 1] - base(kind, h))
    return model


def rollout(kind, model, S, A, E, d):
    """Arranca en la lectura atrasada k0 = t - d y aplica el modelo d veces."""
    k0 = np.arange(2, len(S) - d)
    k0 = k0[E[k0 - 2] == E[k0 + d]]
    h = history(kind, S, k0)
    for j in range(d):
        s = base(kind, h) + model.predict(np.hstack([h, A[k0 + j]]))
        h = advance(kind, h, s)
    return s, S[k0 + d], S[k0]


def rollout_hibrido(m_ventana, m_completo, S, A, E, d):
    """Primer paso con el modelo ventana (3 lecturas [θ, ω] -> estado completo),
    los d-1 pasos restantes con el modelo completo. Necesita d >= 1."""
    k0 = np.arange(2, len(S) - d)
    k0 = k0[E[k0 - 2] == E[k0 + d]]
    h = history("ventana", S, k0)
    s = base("ventana", h) + m_ventana.predict(np.hstack([h, A[k0]]))
    for j in range(1, d):
        s = s + m_completo.predict(np.hstack([s, A[k0 + j]]))
    return s, S[k0 + d]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-steps", type=int, default=200_000)
    p.add_argument("--test-steps", type=int, default=50_000)
    p.add_argument("--delays", nargs="+", type=int, default=[1, 2, 3, 4, 5, 8, 10, 15])
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train_data = collect(args.train_steps, seed=0)
    test_data = collect(args.test_steps, seed=1)
    print(f"datos: {len(train_data[0])} pasos de entrenamiento, {len(test_data[0])} de test "
          f"({train_data[2][-1] + 1} y {test_data[2][-1] + 1} episodios)")

    rows, models = [], {}
    for kind in ["ventana", "completo"]:
        for name in ["lineal", "mlp"]:
            model = models[kind, name] = train(kind, name, *train_data)
            joblib.dump(model, os.path.join(args.out, f"modelo_{kind}_{name}.joblib"))
            for d in args.delays:
                pred, true, delayed = rollout(kind, model, *test_data, d)
                for i, v in enumerate(VARS):
                    rows.append([d, kind, name, v, r2_score(true[:, i], pred[:, i])])
                    if kind == "ventana" and name == "lineal":   # referencia: usar la lectura atrasada
                        rows.append([d, "sin_modelo", "-", v, r2_score(true[:, i], delayed[:, i])])
            r2_d1 = [r[4] for r in rows if r[0] == args.delays[0] and r[1] == kind and r[2] == name]
            print(f"{kind:8s} {name:6s} R² con d={args.delays[0]}: "
                  + "  ".join(f"{v}={r:.3f}" for v, r in zip(VARS, r2_d1)))

    for name in ["lineal", "mlp"]:
        for d in args.delays:
            pred, true = rollout_hibrido(models["ventana", name], models["completo", name], *test_data, d)
            for i, v in enumerate(VARS):
                rows.append([d, "hibrido", name, v, r2_score(true[:, i], pred[:, i])])

    csv_path = os.path.join(args.out, "modelo_r2.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "modelo", "regresor", "variable", "r2"])
        w.writerows([[d, k, n, v, f"{r:.4f}"] for d, k, n, v, r in rows])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    for ax, v in zip(axes, VARS):
        for kind, name in [("ventana", "lineal"), ("ventana", "mlp"),
                           ("completo", "lineal"), ("completo", "mlp"),
                           ("hibrido", "lineal"), ("hibrido", "mlp"), ("sin_modelo", "-")]:
            pts = [(r[0], r[4]) for r in rows if r[1] == kind and r[2] == name and r[3] == v]
            ls = "--" if kind == "sin_modelo" else "-"
            ax.plot(*zip(*pts), ls, marker="o", label=kind if name == "-" else f"{kind} {name}")
        ax.set_title(v)
        ax.set_xlabel("retardo d (pasos de 20 ms)")
        ax.set_ylim(-1, 1.02)
        ax.grid(alpha=0.4)
    axes[0].set_ylabel("R² del estado estimado en t")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "modelo_r2.png"), dpi=150)
    print("guardado en", args.out)
