# Enhanced Forecast Skill in Dendritic Catchment Through Streamflow Imputation: Application of Physics-Informed Graph Neural Network

**Bhuvnesh Upadhyay¹, Nanditha J. S.¹, Anukesh Krishnan Kutty Ambika², Aabila Tharzeen³, Forrest M. Hoffman²**

¹ Kotak School of Sustainability, Indian Institute of Technology Kanpur, Kanpur, Uttar Pradesh, India – 208016

² Oak Ridge National Laboratory, Oak Ridge, Tennessee, USA

³ College of Medicine, Pennsylvania State University, Hershey, Pennsylvania, USA

---

Physics-informed graph neural networks for streamflow imputation and probabilistic multi-step flood forecasting across the Godavari River Basin, India.

The study presents a two-stage framework to improve streamflow forecasting in data-scarce river basins by addressing missing and inconsistent streamflow observations.The framework is evaluated across 25 gauge stations in the Godavari River Basin (GRB), India.

## Repository Overview

The framework consists of two interconnected modelling stages:

**1. Streamflow imputation:** A physics-informed spatial-temporal graph neural network (STGNN) combining GraphSAGE convolutional layers and a bidirectional LSTM to reconstruct missing streamflow observations.

**2. Probabilistic streamflow forecasting:** A graph-based encoder–decoder LSTM with Luong multiplicative attention and a Continuous Monotone Asymmetric Laplacian (CMAL) distribution to generate multi-step probabilistic forecasts.

The repository also includes notebooks used to generate the figures presented in the main manuscript and supplementary material.

## Repository Structure

```text
repository/
│
├── 01_Imputation/
│   ├── Imputation_model.py
│   └── README.md
│
├── 02_Forecasting/
│   ├── Flood_forecast_model.py
│   └── README.md
│
├── 03_manuscript_figures/
│   ├── manuscript_plot.ipynb
│   └── README.md
│
├── 04_Supplementary_Figures/
│   ├── supplementary_plot.ipynb
│   └── README.md
│
└── README.md
```
