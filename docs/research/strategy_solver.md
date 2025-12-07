# Research: Strategy Solver

## Abstract
Race strategy is solved using **Dynamic Programming (DP)** to find the optimal sequence of pit stops and tire compounds that minimizes total race time.

## 1. Problem Formulation
We define the race as a sequential decision process.
*   **State**: $(Lap, TireAge, CurrentCompound)$
*   **Action**: $\{Continue, Pit(Soft), Pit(Medium), Pit(Hard)\}$
*   **Cost**: Lap Time + Pit Loss (if pitting).

## 2. Bellman Equation
The value of a state $V(s)$ is the minimum cost to finish the race from that state.

$$ V(s) = \min_{a} [ C(s, a) + V(s') ] $$

Where:
*   $C(s, a)$ is the time taken for the current lap given action $a$.
*   $s'$ is the next state.

## 3. Overtake Probability
To account for traffic, we adjust the cost function using an **Overtake Probability Model**.
*   If rejoining in traffic, we add a "Traffic Penalty" proportional to the difficulty of overtaking.
*   $P(overtake)$ is estimated using logistic regression based on Speed Delta, DRS, and Corner Difficulty.

## 4. Plan Generation
The solver generates three distinct plans:
*   **Plan A (Optimal)**: Pure minimization of race time.
*   **Plan B (Conservative)**: Higher penalty for pit stops (favors track position).
*   **Plan C (Aggressive)**: Lower penalty for pit stops (favors fresh tires).
