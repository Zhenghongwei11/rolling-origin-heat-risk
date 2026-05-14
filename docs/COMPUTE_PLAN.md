# Compute plan

## Expected hardware
- CPU: 4 cores (8 recommended)
- RAM: 8 GB (16 recommended)
- Disk: ~2 GB free

## Expected runtime (typical laptop)
- `stage_preprocess.py`: seconds
- `stage_analysis.py`: ~1 minute (bootstrap dominates)
- `stage_figures.py`: seconds to ~1 minute (PDF/PNG export)

## Notes
- This repo ships snapshot inputs under `data/raw/` to allow offline reproduction of analysis and figures.
- Optional refresh via `make fetch` depends on outbound HTTPS access and (for CDC WONDER) may require interactive export depending on access constraints.

