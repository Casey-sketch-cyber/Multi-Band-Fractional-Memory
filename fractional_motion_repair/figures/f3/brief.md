# F3 brief

## Scope

Illustrate the endpoint projection of a synthetic scalar residual. The two-sided gap shows the project-and-accumulate endpoint constraint in P2, using the equivalent formula for output residuals. The one-sided example shows the policy for a gap ending at the window boundary.

## Components and roles

| Element | Encoding |
|---|---|
| Raw residual | Dark gray dashed curve shared by both panels |
| Removed endpoint term | Gray dotted line joining both anchor values or passing through the single anchor |
| Projected residual | Solid teal curve |
| Observed endpoints | Solid teal dots on the zero line |
| Unobserved window edge | Vertical guide and a label |

## Reading order

Follow the two-sided example at left, where the chord through the observed endpoints is removed. Compare the one-sided example at right, where the residual is translated by the constant at the observed endpoint.

## Working assumptions

- The same synthetic cubic and vertical scale are used in both panels.
- The right panel illustrates a left anchor. A right anchor gives the analogous constant subtraction.
- Projection is defined on the residual added to the linear interpolant. An exact zero residual at an observed endpoint preserves the interpolant there.
- The curves serve as a schematic of the operator and do not use checkpoints or evaluation data.

## Caption draft

Endpoint projection of a synthetic scalar residual $R_t$ subtracts the chord through the observed endpoints $a$ and $b$ for a two-sided gap or the constant $R_a$ when only the left endpoint $a$ is observed, giving a projected residual $\widetilde{R}_t$ that is exactly zero at each observed endpoint (teal dots).
