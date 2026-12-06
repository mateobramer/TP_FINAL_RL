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

## 3. Lo que falta hacer (Hoja de Ruta)

### Paso 1: Encontrar el límite máximo de retardo de (A) (Techo del sistema)
* Extender los retardos de la variante **(A)** (`--variants a --delays 8 10 15 20 30 --tag a_delays_largos`) hasta encontrar en qué latencia (en ms) quiebra incluso el estado completo.
* **Objetivo:** fijar ese valor como el **tope máximo de la grilla** para evaluar comparativamente el resto de las arquitecturas.

### Paso 2: Cerrar controles de frontera y regenerar heatmaps de MLP (Tiempo hasta converger)
* Correr el punto fino de **$20\text{ ms}$ (`delay=1`)** para **(C)** y **(D)** (`--variants c d --delays 1 --tag delay1`).
* Correr controles extendidos a **$1\,000\,000$ de pasos** con `target_kl=0.015` y curva frecuente (`--curve-every 50000`) en las fronteras críticas (`(C)` y `(D)` en $d=0, 2, 3, 4, 5$) para medir con precisión el `steps_to_200s`.
* Extraer de los logs `Monitor` del barrido de 60 corridas (y de las nuevas corridas) el **timestep exacto de convergencia** para generar el nuevo **Heatmap de Eficiencia Muestral (pasos hasta estabilizar)** junto con el de tasa de éxito.

### Paso 3: Implementar y ejecutar el barrido con PPO Recurrente (`sweep_recurrent_ppo.py`)
* Crear el script equivalente usando `RecurrentPPO` (`MlpLstmPolicy` de `sb3-contrib`) con las mismas protecciones (`VecNormalize`, `target_kl`, guardado de `_best` y registro de `steps_to_200s`).
* Evaluar principalmente la variante **(B)** ($[\theta_{t-d}, \omega_{t-d}]$ sin ventana manual) —y opcionalmente **(B) + acción anterior**— en toda la grilla de delays (hasta el tope definido en el Paso 1) $\times$ 3 semillas.
* **Objetivo:** contrastar si la memoria recurrente interna aprende una representación temporal más eficiente y tolerante a retardos que la ventana fija **(C)** y la copia eferente explícita **(D)**.

### Paso 4: Evaluación de navegación (`task="goal"`) y cierre del informe
* Seleccionar los mejores checkpoints guardados (`_best.zip`) de cada familia (**A**, **C/D** y **LSTM**) y evaluarlos en la tarea de navegación hacia objetivo (`(1000, 0)`).
* Generar las figuras finales para el informe:
  1. Heatmaps comparativos de **pasos hasta converger** y **tasa de éxito** (MLP vs. LSTM).
  2. Curvas de aprendizaje en zonas de frontera ($40\text{–}100\text{ ms}$).
  3. Trayectorias $(x, y)$ de navegación en `task="goal"`.

---

## 4. Comandos de Referencia Rápida

```bash
# 1. Buscar el delay máximo de (A)
python sweep_ppo.py --variants a --delays 8 10 15 20 30 --seeds 42 123 999 --tag a_delays_largos --curve-every 50000

# 2. Evaluar frontera fina de 20 ms (delay=1) en (C) y (D)
python sweep_ppo.py --variants c d --delays 1 --tag delay1 --curve-every 50000

# 3. Controles extendidos a 1M pasos con registro fino de convergencia
python sweep_ppo.py --variants c d --delays 0 2 3 4 --timesteps 1000000 --tag control_1M --curve-every 50000

# 4. Barrido RecurrentPPO + LSTM (requiere: pip install sb3-contrib)
#    b = [theta, omega] retrasado, k=1 ; bact = b + acción anterior (one-hot)
python sweep_recurrent_ppo.py --variants b bact --delays 0 1 2 3 4 5 --seeds 42 123 999 --tag lstm --curve-every 50000 --early-stop
```
