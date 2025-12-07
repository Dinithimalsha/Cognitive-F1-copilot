# Research: Hybrid Tire Model

## Abstract
The tire model is a critical component of the F1 simulation, determining grip levels, lap times, and strategic decisions. We employ a **Hybrid Model** that combines physics-based thermal dynamics with a data-driven wear estimator.

## 1. Physics-Based Thermal Model
We model the tire surface temperature ($T_s$) and core temperature ($T_c$) using heat transfer equations.

$$ \frac{dT_s}{dt} = \frac{1}{C_s} (Q_{fric} + Q_{def} - Q_{conv} - Q_{cond}) $$

Where:
*   $Q_{fric}$: Heat generation from friction (sliding).
*   $Q_{def}$: Heat generation from deformation (rolling).
*   $Q_{conv}$: Convective cooling (air speed).
*   $Q_{cond}$: Conduction to track surface.

## 2. Data-Driven Wear Model (LSTM)
While thermal dynamics are well-captured by physics, wear is highly non-linear and track-dependent. We use an **LSTM (Long Short-Term Memory)** network to predict wear progression.

*   **Input**: Sequence of (Speed, Lateral G, Temp, Surface Roughness).
*   **Output**: Wear Rate ($\Delta W$).

## 3. Hybrid Fusion
The final tire performance factor ($P$) is a function of both temperature and wear:

$$ P = f_{grip}(T_s) \times (1 - W) $$

Where $f_{grip}(T_s)$ is a Gaussian curve centered at the optimal operating window (e.g., 100°C for Softs).
