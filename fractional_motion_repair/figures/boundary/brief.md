# Figure 1 · One joint through an eight-frame gap

## Purpose

For the Mathematics article, explain how the first hidden prediction determines a local correction and how pooling limits its propagation. This is a mathematical mechanism figure with a scalar example.

## Ingredients

A frozen imputer supplies the eight open circles. Four exterior observations determine two forecasts. The new operation transports their offsets and applies the four gains in the central table. No training example, patient or human image appears.

## Reading path

1. Continue the two visible segments by one step and compare each forecast with its hidden prediction.
2. Read the free levels and caps. Pool depths two and three, then enforce the common cap.
3. Trace the fitted positions. The two known segments are unchanged.

## Point

A large error at the edge can call for a large change at depth one and a small change at depth four.

## Style

Use two aligned trajectories with a shared visual key, separated by a compact gain calculation. Follow the restraint of nsdi25-047_fig5 and the located weights in sosp25-001_fig12. All marks are original.

## Assumptions reviewed internally

The example uses one coordinate, a velocity multiplier of one, and equal quadratic weights. Its four caps are inputs from a hypothetical calibration population. It illustrates the definition in the methods and uses no empirical measurements. The author delegated figure decisions to the execution pass.

## Caption

Two one-step forecasts define shifts at the hidden ends. Pooling the middle depths and imposing the tighter cap gives both depths a gain of 0.30. The correction leaves the observed points fixed.
