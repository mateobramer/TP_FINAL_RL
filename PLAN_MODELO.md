# Plan: modelo de dinámica para compensar el retardo

Base teórica: Clase 18-20, "Aprendizaje de modelo".

## Idea

El agente recibe la información con d pasos de atraso, pero conoce las acciones
que tomó en ese hueco. Se aprende un **modelo de un paso** (estado + acción ->
estado siguiente) y se aplica **d veces** con esas acciones para estimar el
**estado completo del presente**: [θ, θ̇, ω, ω̇, ω̈] en t.

```
lectura atrasada (t-d) --[modelo + a(t-d)]--> (t-d+1) --[modelo + a(t-d+1)]--> ... --> estado estimado en t
```

## Dos modelos a comparar

Los dos predicen el **estado completo siguiente** (5 valores). Lo que cambia es qué reciben.

| Modelo | Entrada | Tamaño | Sensores que asume |
|---|---|:---:|---|
| **M-ventana** | 3 lecturas [θ, ω] + acción [T, d] | 8 | solo ángulos (como C) |
| **M-completo** | 1 lectura [θ, θ̇, ω, ω̇, ω̈] + acción [T, d] | 7 | estado completo (como A) |

Cómo se itera cada uno:
- **M-ventana:** de cada predicción se toman θ y ω, se agregan a la ventana y se
  descarta la lectura más vieja. Las velocidades y la aceleración solo se usan
  del último paso.
- **M-completo:** la predicción completa se vuelve la entrada del paso siguiente.

Nota: el resultado compara modelo y sensores a la vez, porque M-completo asume
que se pueden medir velocidades y aceleración.

## Detalles comunes

- Acciones como `[T, d]`, usando lo que el agente eligió (sin el ruido de ±2 cm).
- Entradas y salidas estandarizadas (`StandardScaler`, ajustado con entrenamiento).
- Se predice el **cambio** (siguiente - actual), no el valor siguiente directo.
- Para cada modelo: primero regresión lineal (`Ridge`) y después MLP (`MLPRegressor(64, 64)`).
- Un solo modelo sirve para todos los d.

## Etapa 1: aprender el modelo y evaluarlo offline (`modelo_dinamica.py`)

1. **Datos:** `BicycleEnv(task="balance", frame_skip=2)` con acciones aleatorias.
   Se guarda estado completo, acción [T, d] y número de episodio en cada paso.
   Entrenamiento ~200k pasos; test ~50k pasos con otra semilla.
2. **Entrenar** 4 modelos: {M-ventana, M-completo} x {lineal, MLP}.
3. **Evaluar en test** para d = 1, 2, 3, 4, 5, 8, 10, 15: iterar el modelo d
   veces desde la lectura atrasada y comparar con el estado real en t.
   Métrica: R² por variable.
4. **Salidas:**
   - `results/modelo_r2.csv` (d, modelo, regresor, variable, r2)
   - `results/modelo_r2.png` (R² vs d, un panel por variable, una línea por modelo)
   - los 4 modelos con `joblib`

## Etapa 2: PPO desde cero con el modelo (`ppo_con_modelo.py`)

1. **`ModelWrapper`:** toma el ambiente con retardo d, guarda las lecturas y las
   acciones, aplica el modelo d veces y le pasa a la política el estado completo
   estimado del presente (5 valores).
2. **Entrenar PPO + MLP desde cero** sobre ese wrapper, con los mismos
   hiperparámetros de `sweep_ppo.py`.
3. **Grilla:** el mejor regresor de cada modelo (M-ventana y M-completo) x
   d = 2, 3, 4, 5 (40-100 ms) x semillas 42, 123, 999 = 24 corridas de 400k pasos.
4. **Salidas:** CSV con éxito, duración media y pasos hasta converger, y un
   heatmap comparable con el barrido de A, B, C y D.

## Pendiente (no se hace ahora)

1. **Corrimiento de distribución** (Clase 18-20, diap. 5-6): juntar datos con la
   política entrenada + el modelo y reentrenar el modelo con esos datos (estilo DAgger).
2. **Ensemble de ~5 redes** (diap. 15-16): entrenar varias MLP con muestreo con
   reemplazo y usar la dispersión de sus predicciones para medir la incerteza a
   medida que crece d.
