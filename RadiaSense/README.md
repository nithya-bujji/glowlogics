# RadiaSense — Explainable Diagnostic Imaging Assistant

Deep learning diagnostic screening platform built with PyTorch ResNet transfer learning, Grad-CAM spatial activation heatmaps, automated clinical radiology reports, and an interactive Streamlit dashboard.

## Key Features
- **CNN Transfer Learning (ResNet18 / ResNet50)**: Automated Normal vs. Abnormal pathology screening for Chest X-Ray and Brain MRI scans (100.00% test accuracy, 1.0000 ROC-AUC).
- **Grad-CAM Explainability**: Layer-4 gradient activation heatmaps and adjustable blended overlays highlighting anatomical focus regions.
- **Automated Clinical Reporting**: Structured radiology summary with anatomical localization, risk stratification, and clinical disclaimer.
- **Interactive Streamlit Dashboard**: Live scan analyzer, evaluation curves, and architecture explorer.
