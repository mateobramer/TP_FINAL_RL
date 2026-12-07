# Control de Equilibrio en Bicicleta con Observabilidad Parcial y Retardos Sensoriales (RL)

Este proyecto estudia el impacto de la **observabilidad parcial** y los **retardos sensoriales** en el control de equilibrio y navegación de una bicicleta (`BicycleEnv`, acciones discretas, $\Delta t_{\text{paso}} = 20\text{ ms}$, ruido de sensor `noise_cm = 2.0`), comparando arquitecturas basadas en **MLP** (`PPO`) frente a memoria recurrente **LSTM** (`RecurrentPPO`).

---

## 1. Escenarios de Observabilidad Evaluados (`SensorWrapper`)

Para aislar cómo el agente compensa la pérdida de sensores y la latencia, definimos 4 variantes de observación:

* **(A) Estado completo (Baseline):** $[\theta, \dot{\theta}, \omega, \dot{\omega}, \ddot{\omega}]$. Acceso directo a posiciones, velocidades y aceleraciones angulares.
* **(B) Observación parcial instantánea ($k=1$):** $[\theta_{t-d}, \omega_{t-d}]$. Solo posiciones angulares retrasadas $d$ pasos, sin derivadas ni memoria.
* **(C) Ventana temporal fija ($k=3$):** apilado de las últimas $3$ lecturas de $[\theta, \omega]$ retrasadas $d$ pasos para permitir inferir velocidades por diferencias finitas.
* **(D) Ventana temporal ($k=3$) + Copia eferente:** igual a **(C)**, pero concatenando las $d$ acciones propias ejecutadas durante el lapso de retardo $[a_{t-d}, \dots, a_{t-1}]$, permitiendo anticipar el estado actual a partir de los comandos recientes.

---

## 2. Lo que ya hicimos

1. **Entorno y pipeline modular (`sweep_ppo.py`):**
   * Implementación de `SensorWrapper` con soporte para selección de variables (`keep`), ventanas temporales (`window`), historial de acciones (`with_actions`) y retardos configurables.
   * Entrenamiento vectorizado con `DummyVecEnv` + `VecNormalize`, decaimiento lineal de *learning rate* y ejecución reproducible mediante `--variants`, `--delays`, `--seeds`, `--tag` y `--resume`.
2. **Barrido base PPO + MLP (60 corridas):**
   * Evaluación completa de las 4 variantes $\times$ 5 retardos ($0, 40, 60, 80, 100\text{ ms}$) $\times$ 3 semillas (`42, 123, 999`) con presupuesto de $400\,000$ pasos y evaluación sobre $30$ episodios de hasta $200\text{ s}$.
   * **Hallazgos clave:**
     * **(A)** logra $100\%$ de éxito en todo el rango hasta $100\text{ ms}$.
     * **(B)** falla sistemáticamente ($0\%$, caídas en $\sim 2\text{–}5\text{ s}$) incluso a $0\text{ ms}$, confirmando la naturaleza no-markoviana del problema sin velocidades.
     * **(C)** resuelve $0\text{ ms}$ ($200\text{ s}$), pero sufre una caída abrupta a partir de $40\text{ ms}$ dentro del presupuesto de $400\text{k}$ pasos; **(D)** presenta mayor costo muestral por el aumento de dimensionalidad.
3. **Diagnóstico de fronteras y estabilización post-convergencia:**
   * Implementación de `CurveCallback` para monitorear el progreso durante el entrenamiento.
   * Detección y solución del colapso tardío (*policy collapse*) en corridas largas ($1\text{M}$ pasos): se incorporó `target_kl=0.015` y guardado automático de los mejores checkpoints intermedios (`_best.zip` y `_best_vecnorm.pkl`).
4. **Replanteo de métricas y visualización:**
   * Dado que la duración final y el *reward* en `task="balance"` tienen un comportamiento binario ("todo o nada": o cae rápido o llega al límite de $200\text{ s}$), reorientamos el análisis principal hacia **eficiencia muestral: cantidad de pasos de entrenamiento necesarios para alcanzar estabilidad sostenida** (complementado con la tasa de éxito final).

---

## 3. Resultados posteriores (hoja de ruta completada)

1. **Límite de retardo con estado completo (A):** converge hasta $160\text{ ms}$ en las tres semillas (con $2{,}5\text{–}7\text{M}$ pasos); a $200\text{ ms}$ solo 1 de 3 y a $240\text{ ms}$ ninguna.
2. **Heatmaps de pasos hasta converger (MLP):** **(C)** llega hasta $\sim 100\text{ ms}$ con un costo en muestras que crece muy rápido; **(D)** (copia eferente) llega a $200\text{ ms}$.
3. **RecurrentPPO + LSTM (`sweep_recurrent_ppo.py`):** con **(B)** converge hasta $80\text{ ms}$ (1 de 3 a $100\text{ ms}$), donde el MLP con (B) no aprende; no supera a **(C)** y es más cara. **(B) + acción anterior** es 3–8 veces más lenta.
4. **Modelo de dinámica (`modelo_dinamica.py`, `ppo_con_modelo.py`):** reduce en un orden de magnitud los pasos de PPO; con sensores de estado completo extiende el equilibrio hasta $300\text{ ms}$.
5. **Navegación (`train_goal.py`):** PPO con estado completo llega al $100\%$ de 24 metas a $1000\text{ m}$; la LSTM con $[\theta, \omega, \psi]$ llega al $92\text{–}100\%$ sin retardo y a $40\text{ ms}$.
6. **Caso de estudio: ¿frontera real o presupuesto corto?** (LSTM (B) a $60\text{ ms}$). Con $1\text{M}$ pasos y *learning rate* lineal no convergía ninguna semilla. Con el mismo presupuesto y *learning rate* constante (`--lr-schedule constant`, commit `66ffc79`) convergen 2 de 3; con schedule lineal a $6\text{M}$, 1 de 3 antes de $1\text{M}$. La falsa frontera se debía sobre todo al decaimiento del *learning rate* ligado al presupuesto total.

---

## 4. Comandos de Referencia Rápida

```bash
# 1. Barrido PPO + MLP (variantes a b c d)
python sweep_ppo.py --variants a --delays 8 10 15 20 30 --seeds 42 123 999 --tag a_delays_largos --curve-every 50000

# 2. Barrido RecurrentPPO + LSTM (requiere: pip install sb3-contrib)
#    b = [theta, omega] retrasado, k=1 ; bact = b + acción anterior (one-hot)
python sweep_recurrent_ppo.py --variants b bact --delays 0 1 2 3 4 5 --seeds 42 123 999 --tag lstm --curve-every 50000 --early-stop

# 3. Caso de estudio: misma corrida con learning rate constante (default: linear)
python sweep_recurrent_ppo.py --variants b --delays 3 --seeds 42 --timesteps 1000000 --lr-schedule constant --curve-every 25000 --early-stop --tag lstm1Mconst_b_d3_s42

# 4. PPO con modelo de dinámica
python ppo_con_modelo.py --models ventana completo --delays 2 3 4 5 --seeds 42 123 999

# 5. Navegación a metas aleatorias en un círculo (ppo o lstm)
python train_goal.py --algo ppo --obs full --delay 0 --seeds 42 --tag goal
```
