# F3 drawing plan

## Exemplars

- [Improving Rectified Flow with Boundary Conditions, ICCV 2025, Figure 1](https://openaccess.thecvf.com/content/ICCV2025/papers/Hu_Improving_Rectified_Flow_with_Boundary_Conditions_ICCV_2025_paper.pdf) places boundary conditions beside trajectory illustrations so readers can see the constraint and its effect together.
- [Robust Motion In-betweening, ACM Transactions on Graphics, Figure 1](https://arxiv.org/abs/2102.04942) distinguishes the observed endpoints and uses matching time sequences to make the conditioning visible.
- [Physics-Informed Patchwork, Mathematics, Figure 1](https://www.mdpi.com/2227-7390/14/21/4008) uses local intervals to show where interface data constrain a construction.

The examples informed the composition. Both trajectories and all diagram elements are original.

## Mathematical source

Use Proposition P2 and section 5.2 of the Mathematics revision plan. On a bounded gap with increments r, subtract the mean increment over the interval and cumulatively sum. For the raw output residual R_t this is equivalent to subtracting its chord through R_a and R_b. With only a left anchor, apply the constant shift R_t − R_a. The one-sided rule matches the output-residual argument of endpoint_constrained_bridge in fractional_models.py.

Draw both panels from the same scalar cubic in normalized time s, namely 9/20 + (8/25)s + (18/5)s(1−s)(1−2s) on [0,1]. Convert the cubic and its corrected forms into exact Bézier segments. Source checks use rational arithmetic to compare them to the discrete project-and-accumulate form, verify idempotence and check the open window edge. The plotted synthetic profile has arbitrary residual units. Both curves were also checked against the PyTorch implementation in main at 17 samples with an absolute tolerance of 1e-15.

## Layout and verification

Use the 523.559 pt (184.7 mm) MDPI full-span width established for F1 and reused for F2. The figure height is 174 pt. Use identical axes in both panels, an unobtrusive zero reference and the F1 style for raw and projected residuals. Center a shared line key above the panels. Use a dotted line for the removed term. Check the exact endpoints and the offset geometry, text fit and grayscale readability after each render.

## Rebuild

Run draw_endpoint_projection.py, fill the TeX placeholders with FigGenie c136a6a and MathJax 3.2.2 and run the FigGenie check against the spec. Export the filled SVG with embedded typefaces to PDF, render the PDF at 300 dpi and convert the SVG to native PowerPoint shapes and equations.
