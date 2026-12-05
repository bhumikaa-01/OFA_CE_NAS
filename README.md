# OFA_CE_NAS: Compute Efficiency (OFA) & Carbon-Aware Scheduling (CE-NAS) Analysis

This repository contains the data, notebooks, and visualization scripts used to analyze operational carbon emissions ($\text{CO}_2\text{e}$) in Neural Architecture Search (NAS), comparing **Once-for-All (OFA)** supernet reuse against **Carbon-Efficient NAS (CE-NAS)** across grid carbon intensity, data center Power Usage Effectiveness (PUE), and energy-measurement methods.

## Overview & Motivation

Treating **GPU-hours** alone as a proxy for environmental impact overlooks critical factors in the ML and data science lifecycle:
- **Architectural efficiency vs. timing:** OFA reduces total GPU-hours by training a supernet once and specializing sub-networks for target hardware without retraining from scratch per device, whereas CE-NAS schedules search and training during lower-carbon electricity windows.
- **Grid location & temporal swings:** Electricity carbon intensity ($\text{g CO}_2\text{e}/\text{kWh}$) varies both across regions and within a single day, meaning intra-day timing can rival cross-region shifts while peak hours cause sharp emission spikes.
- **Infrastructure & measurement granularity:** Total $\text{CO}_2\text{e}$ is sensitive to data center **PUE** and how energy is measured (assumed GPU power vs. sensor/CodeCarbon vs. whole-server wall metering, plus server and facility overheads).

## Repository Contents

- `carbon_grid_intensity.ipynb` — Notebook exploring grid carbon intensity variations across regions and intra-day windows alongside GPU-hours and $\text{CO}_2$ comparisons for OFA and CE-NAS models.
- `PUE_analysis_updated.ipynb` — Notebook analyzing PUE sensitivity (e.g., sweeps across PUE values, cloud vs. baseline/inefficient infrastructure regimes, and slope/variance comparisons between OFA and CE-NAS).
- `authentic_ofa_cenas_carbon_data.csv` — Dataset of metrics and parameters used for the OFA and CE-NAS carbon comparisons.
- `Energy Measurement Methods, Overheads, and...` — Script generating the stacked energy-measurement and effective PUE breakdown figure (`power_overheads_pue.png`) across `GPU-hours eq.`, `CodeCarbon`, and `Wall meter` methods.

## What Has Been Done

1. **Multi-Scenario Compute & Carbon Comparison:** Evaluated GPU-hours against reported carbon emissions across OFA and CE-NAS models to show why higher GPU-hours do not automatically translate into proportional emissions when run during cleaner grid intervals.
2. **Spatial & Temporal Grid Analysis:** Compared grid carbon intensity peaks, troughs, intra-day swings, and relative multipliers across regions (such as CISO, DE, and PJM).
3. **PUE Sensitivity & Infrastructure Modelling:** Swept PUE values and compared cloud averages, baseline assumptions, and high-PUE facilities to quantify how facility overhead scales total $\text{CO}_2\text{e}$ for OFA and CE-NAS.
4. **Measurement Overhead Visualisation:** Modeled how measured energy and unaccounted server/facility overheads affect total job energy ($\text{kWh}$) and effective PUE across measurement approaches.

## Key References

- Cai, H., Gan, C., Wang, T., Zhang, Z., & Han, S. (2020). *Once-for-All: Train One Network and Specialize it for Efficient Deployment*. ICLR.
- Zhao, Y., Jiang, B., Liu, Y., & Guo, T. (2024). *CE-NAS: An End-to-End Carbon-Efficient Neural Architecture Search Framework*. arXiv:2406.01414.
- Strubell, E., Ganesh, A., & McCallum, A. (2019). *Energy and Policy Considerations for Deep Learning in NLP*. ACL.
- Google Data Centers Efficiency (PUE): https://datacenters.google/efficiency/
