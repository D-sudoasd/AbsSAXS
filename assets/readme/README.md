# README asset provenance

These assets support the GitHub repository homepage. Conceptual artwork,
architecture diagrams, UI captures, and synthetic calibration figures are not
experimental beamline validation.

| Asset | Source and regeneration |
| --- | --- |
| `saxsabs-overview.png` | Conceptual cover illustration generated with the built-in OpenAI image-generation tool on 2026-09-26. The prompt is preserved in `overview-prompt.txt`. It contains no experimental data, measured values, or software screenshot. |
| `principle.png` | Project-specific conceptual schematic of reference-based SAXS absolute-intensity calibration (added in commit `722d606`). Curves are conceptual and contain no experimental beamline measurements. |
| `system-architecture.svg` | Hand-authored vector architecture diagram of the 1D and 2D reusable `saxsabs` calibration system, interfaces, safety gates, and outputs. Contains no measured data. |
| `workflow.svg` | Legacy package-workflow schematic generated from `paper/generate_figures.py` with `python paper/generate_figures.py --demo`; retained for paper/figure parity and contains no measured data. |
| `kfactor-demo.png` | Synthetic calibration figure generated from `paper/generate_figures.py` with `python paper/generate_figures.py --demo` (planted `K = 0.035`); it demonstrates estimator behavior and is not beamline validation. |
| `workbench.png` | Redesigned SAXSAbs Workbench Tab 1 (K-Factor Calibration, 1280×800, English, Light theme) captured via `scripts/check_workbench_ui.py` from the current source tree. Contains no measurement data. |
| `workbench-batch.png` | Redesigned SAXSAbs Workbench Tab 2 (2D Detector Processing, 1280×800, English, Light theme) captured via `scripts/check_workbench_ui.py` from the current source tree. Contains no measurement data. |
| `workbench-dark.png` | Redesigned SAXSAbs Workbench Tab 1 (K-Factor Calibration, 1280×800, English, Dark theme) captured via `scripts/check_workbench_ui.py` from the current source tree. Contains no measurement data. |
| `hero.svg` | Legacy hand-authored calibration-path diagram retained in this folder; no longer used as the root README cover. Contains no measured data. |

When a source figure or UI capture is regenerated, update its README copy and
provenance entry in the same change.
