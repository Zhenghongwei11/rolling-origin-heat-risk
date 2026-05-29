# Compute plan

## Expected hardware
- CPU: 4 cores recommended.
- RAM: 8 GB recommended.
- Disk: <2 GB for the included snapshot workflow.

## Expected runtime
- `stage_preprocess.py`: seconds.
- `stage_analysis.py`: approximately 1 minute on a typical laptop.
- `stage_figures.py`: seconds to 1 minute depending on graphics backend.

## Data refresh
The default reproduction path uses included public-data snapshots. Optional `make fetch` refreshes NOAA data programmatically and uses included CDC WONDER snapshots when present.
