"""
Bicicleta de Randløv & Alstrøm (apéndice A) como ambiente Gymnasium,
más un wrapper de sensor con delay, ventana, ruido y máscara.

Convenciones (como el código original del paper):
  - la bici arranca en equilibrio, el neumático trasero en (0, 0) y el
    delantero en (0, l), mirando hacia +y.
  - psi = rumbo (0 = +y). Un psi positivo gira hacia -x.
  - la meta es un círculo de 10 m de radio. Por defecto está a 1000 m a la
    derecha del rumbo inicial (+x), que equivale a "arrancar rumbo oeste y
    meta al norte" del paper.
"""
import math
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --- Tabla 1 del paper -------------------------------------------------
C = 0.66
D_CM = 0.30
H = 0.94
L = 1.11
M_C = 15.0
M_D = 1.7
M_P = 60.0
R = 0.34
V = 10.0 / 3.6
G = 9.82
M = M_C + M_P
SIGMA_DOT = V / R

I_BC = (13.0 / 3.0) * M_C * H**2 + M_P * (H + D_CM) ** 2
I_DC = M_D * R**2
I_DV = 1.5 * M_D * R**2
I_DL = 0.5 * M_D * R**2

OMEGA_FALL = math.pi / 15
THETA_MAX = 1.3963
GOAL_RADIUS = 10.0


def _sign(x):
    return (x > 0) - (x < 0)


class BicycleEnv(gym.Env):
    """
    Observación (float32): [theta, theta_dot, omega, omega_dot, omega_ddot, psi_goal]
    task = "balance": recompensa -1 si cae, 0 en otro caso.
    task = "goal": recompensa del paper.
    action_mode = "discrete": 9 acciones = {T} x {d}, T en {-2,0,2} N,
                              d en {-2,0,2} cm (+ ruido de 2 cm).
    action_mode = "continuous": Box([-1,1]^2) escalado a T en [-2,2], d en [-2,2] cm.
    dt es el paso de simulación; frame_skip repite la acción varios pasos.
    """

    metadata = {"render_modes": []}

    def __init__(
        self, task="goal", action_mode="discrete", dt=0.01,
        frame_skip=1, max_seconds=1000.0, goal=(1000.0, 0.0),
        noise_cm=2.0, reward_scale=0.00004
    ):
        super().__init__()
        self.task = task
        self.action_mode = action_mode
        self.dt = dt
        self.frame_skip = frame_skip
        self.max_steps = int(max_seconds / (dt * frame_skip))
        self.goal = np.array(goal, dtype=np.float64)
        self.noise = noise_cm / 100.0
        self.reward_scale = reward_scale

        n_obs = 6 if task == "goal" else 5
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        if action_mode == "discrete":
            self.action_space = spaces.Discrete(9)
        else:
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        # Controles físicos efectivamente aplicados en el último step.
        # Se usan para construir el historial de acciones de SensorWrapper.
        self.last_action_physical = np.zeros(2, dtype=np.float32)
        self.elapsed_seconds = 0.0

    def _decode(self, action):
        if self.action_mode == "discrete":
            T = (-2.0, 0.0, 2.0)[int(action) // 3]
            d = (-0.02, 0.0, 0.02)[int(action) % 3]
        else:
            a = np.clip(action, -1, 1)
            T, d = 2.0 * float(a[0]), 0.02 * float(a[1])

        # d incluye el ruido de actuación: esto es lo que realmente recibe la física.
        d += self.noise * self.np_random.uniform(-1.0, 1.0)
        return T, d

    def _goal_angle(self):
        hx, hy = self.xf - self.xb, self.yf - self.yb
        gx, gy = self.goal[0] - self.xb, self.goal[1] - self.yb
        return math.atan2(hx * gy - hy * gx, hx * gx + hy * gy)

    def _obs(self):
        o = [
            self.theta, self.theta_dot, self.omega,
            self.omega_dot, self.omega_ddot
        ]
        if self.task == "goal":
            o.append(self._goal_angle())
        return np.array(o, dtype=np.float32)

    def _physics(self, T, d):
        th = self.theta
        phi = self.omega + math.atan(d / H)
        if abs(th) < 1e-9:
            inv_rf = inv_rb = inv_rcm = 0.0
            cross = 0.0
        else:
            inv_rf = abs(math.sin(th)) / L
            inv_rb = abs(math.tan(th)) / L
            rcm = math.sqrt((L - C) ** 2 + L**2 / math.tan(th) ** 2)
            inv_rcm = 1.0 / rcm
            cross = _sign(th)

        self.omega_ddot = (1.0 / I_BC) * (
            M * H * G * math.sin(phi)
            - math.cos(phi) * (
                I_DC * SIGMA_DOT * self.theta_dot
                + cross * V**2 * (
                    M_D * R * (inv_rf + inv_rb) + M * H * inv_rcm
                )
            )
        )
        theta_ddot = (T - I_DV * SIGMA_DOT * self.omega_dot) / I_DL

        dt = self.dt
        self.omega += self.omega_dot * dt
        self.omega_dot += self.omega_ddot * dt
        self.theta += self.theta_dot * dt
        self.theta_dot += theta_ddot * dt
        if abs(self.theta) > THETA_MAX:
            self.theta = _sign(self.theta) * THETA_MAX
            self.theta_dot = 0.0

        # Posición de los neumáticos.
        psi = self.psi
        tf = max(
            -1.0, min(
                1.0,
                V * dt / (2 * L / max(abs(math.sin(self.theta)), 1e-12))
            )
        )
        tb = max(
            -1.0, min(
                1.0,
                V * dt / (2 * L / max(abs(math.tan(self.theta)), 1e-12))
            )
        )
        if abs(self.theta) < 1e-9:
            tf = tb = 0.0
        af = psi + self.theta
        self.xf += V * dt * (-math.sin(af + _sign(af) * math.asin(tf)))
        self.yf += V * dt * math.cos(af + _sign(af) * math.asin(tf))
        self.xb += V * dt * (-math.sin(psi + _sign(psi) * math.asin(tb)))
        self.yb += V * dt * math.cos(psi + _sign(psi) * math.asin(tb))

        # Nuevo rumbo a partir de los dos neumáticos.
        if self.yf == self.yb:
            self.psi = math.pi / 2 if self.xf < self.xb else -math.pi / 2
        else:
            ang = math.atan((self.xb - self.xf) / (self.yf - self.yb))
            self.psi = math.pi + ang if self.yb > self.yf else ang
        self.psi = (self.psi + math.pi) % (2 * math.pi) - math.pi

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.theta = self.theta_dot = 0.0
        self.omega = self.omega_dot = self.omega_ddot = 0.0
        self.xb, self.yb = 0.0, 0.0
        self.xf, self.yf = 0.0, L
        self.psi = 0.0
        self.t = 0
        self.prev_goal_dist = None
        self.elapsed_seconds = 0.0
        self.last_action_physical = np.zeros(2, dtype=np.float32)
        return self._obs(), {}

    def step(self, action):
        T, d = self._decode(action)
        self.last_action_physical = np.array([T, d], dtype=np.float32)

        # Contar subpasos reales: si se cae en el primero, no sumar todo frame_skip.
        elapsed_substeps = 0
        for _ in range(self.frame_skip):
            self._physics(T, d)
            elapsed_substeps += 1
            if abs(self.omega) > OMEGA_FALL:
                break

        self.elapsed_seconds += elapsed_substeps * self.dt
        self.t += 1

        terminated = truncated = False
        info = {
            "x": self.xb,
            "y": self.yb,
            "xf": self.xf,
            "yf": self.yf,
            "elapsed_seconds": self.elapsed_seconds,
            "elapsed_substeps": elapsed_substeps,
            "applied_T": float(T),
            "applied_d": float(d),
        }

        if abs(self.omega) > OMEGA_FALL:
            reward, terminated = -1.0, True
            info["fell"] = True
        elif self.task == "goal" and math.hypot(
            self.xb - self.goal[0], self.yb - self.goal[1]
        ) < GOAL_RADIUS:
            reward, terminated = 0.01, True
            info["reached_goal"] = True
        elif self.task == "goal":
            pg = self._goal_angle()
            reward = (4.0 - pg**2) * self.reward_scale
        else:
            reward = 0.0

        if not terminated and self.t >= self.max_steps:
            truncated = True

        return self._obs(), reward, terminated, truncated, info


class SensorWrapper(gym.Wrapper):
    """
    Capa entre el estado verdadero y el agente:
      delay       : el agente ve la observación de hace `delay` decisiones.
      window      : cuántas observaciones consecutivas ve (terminan en t-delay).
      noise       : desvío estándar de ruido gaussiano sobre cada variable observada.
      keep        : índices de variables que se ven (None = todas).
      with_actions: agrega las últimas `window + delay` acciones físicas [T, d].
    Al inicio del episodio las colas se rellenan con observación inicial y acción cero.
    """

    def __init__(
        self, env, delay=0, window=1, noise=0.0,
        keep=None, with_actions=False
    ):
        super().__init__(env)
        if delay < 0 or window < 1:
            raise ValueError("delay debe ser >= 0 y window debe ser >= 1")

        self.delay = int(delay)
        self.window = int(window)
        self.noise = float(noise)
        self.keep = (
            list(range(env.observation_space.shape[0]))
            if keep is None else list(keep)
        )
        self.with_actions = with_actions

        # Para acciones discretas también guardamos los dos controles físicos,
        # no el índice categórico 0..8.
        self.n_act = 2
        n_hist = self.window + self.delay
        size = self.window * len(self.keep) + (
            n_hist * self.n_act if with_actions else 0
        )
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (size,), np.float32
        )
        self._obs_q = deque(maxlen=n_hist)
        self._act_q = deque(maxlen=n_hist)

    def _sense(self):
        q = list(self._obs_q)
        shown = q[: self.window]  # observaciones más antiguas: terminan en t-delay
        parts = [o[self.keep] for o in shown]

        if self.with_actions:
            parts += [
                np.asarray(a, dtype=np.float32).reshape(-1)
                for a in self._act_q
            ]

        out = np.concatenate(parts).astype(np.float32)
        if self.noise > 0:
            n = self.window * len(self.keep)
            out[:n] += self.np_random.normal(
                0, self.noise, n
            ).astype(np.float32)
        return out

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._obs_q.clear()
        self._act_q.clear()
        n_hist = self.window + self.delay
        for _ in range(n_hist):
            self._obs_q.append(obs.copy())
            self._act_q.append(np.zeros(2, dtype=np.float32))
        return self._sense(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._obs_q.append(obs)

        # BicycleEnv guarda el control físico ya decodificado, incluyendo
        # el ruido de actuación. No volvemos a llamar _decode (evita otro ruido).
        applied = self.env.unwrapped.last_action_physical
        self._act_q.append(np.asarray(applied, dtype=np.float32).copy())

        return (
            self._sense(), reward, terminated, truncated, info
        )
