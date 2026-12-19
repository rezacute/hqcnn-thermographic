# Paper Package: Bilateral Data-Reuploading PQC for Medical Thermography

This folder is a self-contained manuscript package ready for journal submission (e.g., *IEEE Transactions on Medical Imaging*, *Computers in Biology and Medicine*, *Medical Image Analysis*, or *Quantum Machine Intelligence*) or direct upload to **Overleaf**.

## Folder Structure

- [`main.tex`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/main.tex) — Complete LaTeX manuscript (two-column IEEE/article format) with full mathematical formulation, Propositions 1–3 with proofs, 3-way ablation tables, and quantum entanglement analysis.
- [`manuscript.md`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/manuscript.md) — Complete Markdown edition of the manuscript with KaTeX/LaTeX equations, embedded figures, and 34 numbered references with DOIs.
- [`references.bib`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/references.bib) — BibTeX bibliography containing **34 verified peer-reviewed references** across breast thermography, Parameterized Quantum Circuits (PQCs), data re-uploading, Fourier expressivity, barren plateaus, and geometric QML.
- `figures/` — High-resolution (300 DPI `.png` and vector/PDF `.pdf`) publication figures:
  - [`fig1_roc_and_fold_stability.png`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/figures/fig1_roc_and_fold_stability.png) / `.pdf`
  - [`fig2_quantum_entanglement_analysis.png`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/figures/fig2_quantum_entanglement_analysis.png) / `.pdf`
  - [`fig3_confusion_matrices.png`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/figures/fig3_confusion_matrices.png) / `.pdf`
  - [`fig4_clinical_asymmetry_and_observables.png`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/figures/fig4_clinical_asymmetry_and_observables.png) / `.pdf`
- `data/` — Raw JSON and CSV tables backing all manuscript numbers:
  - [`paper_metrics_summary.json`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/data/paper_metrics_summary.json)
  - [`table1_single_model_ablation.csv`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/data/table1_single_model_ablation.csv)
  - [`table2_ensemble_and_fold_stability.csv`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/data/table2_ensemble_and_fold_stability.csv)
  - [`table3_quantum_observables_stats.csv`](file:///Users/syahriza/data/kubitto/hqcnn-thermographic/paper/data/table3_quantum_observables_stats.csv)

## Compiling the LaTeX Manuscript

### Option 1: Overleaf
Zip the `paper/` folder (`zip -r paper_submission.zip paper/`) and upload directly to Overleaf as a New Project. Set the main document to `main.tex`.

### Option 2: Local `pdflatex` + `bibtex`
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
