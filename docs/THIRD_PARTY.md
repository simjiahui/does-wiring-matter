# Attribution and scientific provenance

This is an independent Python implementation of mathematical definitions, not a
translation of Julia source. No third-party implementation source is vendored.
Upstream licenses were checked before inspection:

* Martinuzzi, F. (2025), *Minimal deterministic echo state networks outperform
  random reservoirs in learning chaotic dynamics*. Chaos 35, 091108.
  DOI: https://doi.org/10.1063/5.0288751. Article: CC BY 4.0.
* Reference experiment repository: https://github.com/MartinuzziFrancesco/mesncd.jl,
  MIT, copyright © 2025 Francesco Martinuzzi; inspected commit
  `79160ecebf67c2e8101b7e0d0f8312d608c47cc9`.
* ReservoirComputing.jl: https://github.com/SciML/ReservoirComputing.jl,
  MIT, copyright © 2020 Francesco Martinuzzi, Julia Computing.
  Inspected v0.11.2, full commit `934acff15b2d0e174155595d61a69b4d40fec03e` prefix (see audit for functions).
  Its stride placement and digit traversal informed our explicitly documented conventions.

The paper credits the original topology constructions to Rodan & Tino (2011,
2012), Elsarraj et al. (2019), and Fu et al. (2023). See paper references 42,
54–56. Our SLDB and SLFB entries prioritize the PDF over the library.

NumPy, SciPy, NetworkX, scikit-learn, Streamlit, Plotly and mpmath remain
separately licensed dependencies. Plotly's interactive HTML exports include
its JavaScript bundle and bundled license information. Playwright, pytest,
Ruff and Matplotlib are development tools.

The fonts in `static/` (Cormorant Garamond and DM Sans) are licensed under the
SIL Open Font License 1.1; the license texts are beside them.
