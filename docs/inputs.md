# Regional inputs

The offline analysis uses two files in data/.

- regional_weeks.tsv contains 352 region-weeks for 2018–2025. Deaths include any mention of X30 or T67 among people aged 65 or older. The w92 column counts co-mentions of W92. Empty mortality cells are suppressed. Temperatures in degrees Celsius are regional means weighted by 2019 state populations aged 65 or older. obs covers the target week, prior the preceding Sunday through Wednesday and fc the forecast for the target week, available from 2021.
- coverage.tsv contains 220 region-weeks for 2021–2025. den is the 2020 Census population aged 65 or older. original and local count people covered under the UTC and local calendars. sevoriginal and sevlocal code none (0), advisory (1) or warning (2). watch_local is separate and unavailable in 2021. boundary_cases.tsv lists expiration times requiring a time-zone check.

## Optional upstream reconstruction

The two preparation scripts record the upstream calculations. They require separate source archives and intermediate files. The repository excludes raw mortality exports, weather grids, bulletin archives, polygons and block-level Census data. Source links are in data_sources.tsv. Paths below are relative to the repository root.

- scripts/pipeline/regional_inputs.py reads regional mortality and population exports in raw/ and raw/heldout_2025/, daily state Tmax CSV files in raw/noaa/ and state forecast summaries in inputs/{as_issued,heldout_2025}/nbm_weeks/. The summaries are dated JSON files with target_week, temperature_unit and state_means indexed by state FIPS. docs/provenance/forecast_provenance.tsv identifies the forecast records.
- scripts/pipeline/local_alert_coverage.py requires the additional packages in scripts/pipeline/requirements-geography.txt. It reads original bulletin ZIPs under raw/{outreach_2021,as_issued,heldout_2025}/nws_original/, zone files in raw/{outreach_2021,as_issued}/nws_geometry/ and raw/nws_zone_versions/, block counts in raw/as_issued/census_2020_p12/ and the block point Parquet file and state coverage index in inputs/as_issued/. The matching code specifies the exact file names and fields. The UTC notice and population ledgers in data/nws/ serve as independent checks. The archived provenance files describe those source checks.
- Each preparation script writes to run/. Compare these files with data/ before using alternative inputs. The main reproduction command reads the versioned inputs in data/ and does not rely on a prior preparation run.
