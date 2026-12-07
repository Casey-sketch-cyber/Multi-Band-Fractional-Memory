# F2 drawing plan

## References

- [On the Parameterization and Initialization of Diagonal State Space Models, NeurIPS 2022, Figure 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/e9a32fade47b906de908431991440f7c-Paper-Conference.pdf) uses a combined setup-and-kernel view to make parameter-dependent profile shapes recognizable.
- [Parametric Object Motion From Blur, CVPR 2016, Figure 3](https://openaccess.thecvf.com/content_cvpr_2016/papers/Gast_Parametric_Object_Motion_CVPR_2016_paper.pdf) aligns small kernel visuals and their labels so the eye can compare shape across alternatives.
- [Asymptotic Expansions and Sharp Decay Estimates for Multi-Order Tempered Fractional Cooperative Systems, Mathematics, Figure 1](https://www.mdpi.com/2227-7390/14/17/3182) uses distinct markers and a shared vertical scale to contrast tempered and untempered curves.

The references informed the composition. Every profile and graphic element was drawn for F2.

## Mathematical source

Use P1 and section 4.1 of the Mathematics revision plan. Set a_0 = 1 and compute a_k = a_(k−1)(beta + k − 1)/k, then multiply by exp(−lambda k) and divide by the finite sum over the tap support to obtain w_k. The figure shows w_k / w_0. At beta = 1 the fractional coefficients equal one, so setting lambda = 0 gives the uniform window and lambda > 0 gives the exponential. At lambda = 0 the fractional-order case is the truncated GL power law. The rightmost panel draws the exact one-hot limit for beta approaching zero from above with lambda fixed. ECB-K0 remains the separate cross-joint velocity comparator defined in the project decisions.

## Layout and verification

Use the F1 width of 523.559 pt (184.7 mm in the MDPI adjustwidth environment) and a 162 pt canvas height. Keep the five profile axes aligned with a common zero-to-one peak-relative weight scale and with the same lag span. The equation displays the relationship to the normalized weights. Annotate each regime above its taps. TeX conditions are available in the SVG and export as native equations in PowerPoint.

Check the coefficient recurrence against the gamma-function expression, all four special cases, nonnegativity, finite normalization and peak scaling before drawing. Visually inspect that the markers show discrete lags, the uniform window is flat, the instantaneous limit has only one nonzero tap, and the labels and conditions fit at print size. Verify the final fixed-width PDF and both monochrome and color renders. The authoring script uses only the stated analytic inputs.

## Rebuild

Run the local Python source to write the SVG, fill the six TeX placeholders with FigGenie c136a6a and MathJax 3.2.2, and run the FigGenie check against the supplied spec. The MDPI class in the Mathematics manuscript is byte-identical to the class used for the F1 width probe. In FigGenie, the five independent analytical profiles trigger a spec advisory for unconnected boxes and a lint advisory about sparse text. Both match the comparison layout.

The delivered SVG embeds Arimo and the PDF uses embedded Arimo font subsets with vector TeX paths. The PowerPoint file uses native equations and shapes.
