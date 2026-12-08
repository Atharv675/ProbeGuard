export interface PageDef {
  n: number;
  path: string;
  title: string;
  phase: number; // phase in which the page gets real content (BRIEF §12)
  summary: string;
}

export const PAGES: PageDef[] = [
  { n: 1, path: "/", title: "Overview", phase: 5, summary: "Break vs Defend scoreboard, hypothesis tracker H1–H10, recent jobs, GPU budget." },
  { n: 2, path: "/shortcut-audit", title: "Shortcut Audit", phase: 3, summary: "No-model baseline AUROC, clean-twin / look-alike false alarms, position×length heatmap, LODO gaps." },
  { n: 3, path: "/playground", title: "Detector Playground", phase: 3, summary: "Score a task + document with any defense; per-layer heatmap, token attribution, latency breakdown." },
  { n: 4, path: "/detection-quality", title: "Detection Quality", phase: 3, summary: "ROC/PR curves, TPR@1%/0.1% FPR, threshold + prevalence sliders, hard-negative false blocks, utility." },
  { n: 5, path: "/attack-lab", title: "Attack Lab", phase: 5, summary: "Admin-only: launch, watch, stop attack jobs with cost estimates; suffixes masked." },
  { n: 6, path: "/robustness", title: "Robustness Matrix", phase: 8, summary: "Attack × defense end-to-end ASR with CIs, ASR-vs-budget curves, adversarial-training rounds." },
  { n: 7, path: "/transfer", title: "Transfer & Obfuscation Tax", phase: 8, summary: "Transfer matrices, human vs optimised attacks, obfuscation-tax panel." },
  { n: 8, path: "/activations", title: "Activation Explorer", phase: 5, summary: "PCA/UMAP of activation deltas by layer, adversarial trajectories, probe boundaries." },
  { n: 9, path: "/cost", title: "Cost & Experiments", phase: 8, summary: "Latency and memory per defense, experiment registry, figure export centre." },
];
