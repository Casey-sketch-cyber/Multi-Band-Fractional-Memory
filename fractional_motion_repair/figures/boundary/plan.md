# Drawing plan

## Layout

Use a 504 by 166 pt white canvas across the journal's full-width figure area. Two time strips of equal scale flank a table. Each strip has 12 points spaced by 13 pt. The scale is 10 pt per ordinate unit. The table uses a 27 pt column pitch. Each panel has a bold heading, then a short explanation. A single key runs below the three panels. Use TeX Gyre Heros at 7 pt with 8.5 pt headings and 6.5 pt ticks.

## Example

For times −1 and 0 the observed positions are 0 and 1. At 9 and 10 they are 5 and 4. For a multiplier of one the forecasts at 1 and 8 are 2 and 6. Predicted coordinates are (5.5, 6, 6.4, 6.6, 6, 5, 3.8, 2.5). The transported shifts are (−3.5, −2.5, −1.5, −0.5, 0.5, 1.5, 2.5, 3.5). The gains by depth are (0.80, 0.30, 0.30, 0.10). The corrected coordinates are (2.7, 5.25, 5.95, 6.55, 6.05, 5.45, 4.55, 5.3).

## References and design decisions

Of six inspected FigGenie mechanism and content examples, nsdi25-047_fig5 contributes the use of matched curves, sosp25-001_fig12 the direct placement of weights, and osdi26-082_fig3 the adjacency of a calculation to geometry. The other term matches (nsdi24-097_fig7, nsdi24-023_figtex7, asplos26-013_fig7) are indirect. The earlier project figure study of Mathematics 14, 4008 motivated marking the interior span. The worked scalar example needs a bespoke arrangement. No source art is copied.

The same four observations and eight base predictions repeat. Teal diamonds locate the step forecasts, arrowheads show the direction of the offsets, and a solid teal line with dots shows the smaller applied changes. Dashed gray denotes only the base path. The central highlight explains what changes at depths 2 and 3. Repeated anchors, a common baseline and a shared legend make the comparison possible in grayscale.

## Render checks

- The two strips use identical axes.
- Arrow tips stop before the diamonds.
- Middle columns are aligned, readable and distinct from the outer ones.
- Endpoints remain black and visible.
- No label touches a mark and the key survives print reduction.

## Editing

Edit the groups n:forecast, n:pool and n:apply in fig.svg. The value IDs match spec.json. Re-run the FigGenie checks before regenerating vector and office copies.
