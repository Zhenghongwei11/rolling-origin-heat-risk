# Harmonization Notes

- Source climate data: NOAA daily-summaries endpoint (station-level TMAX/TMIN).
- Temporal alignment: CDC MMWR week definition (weeks start Sunday; week #1 has >=4 days in the calendar year).
- Weighted aggregation: station-level values weighted by fixed city proxy weights.
- Signal construction: heat-index proxy, hot-day accumulation (>=90°F), non-cooling nights (TMIN>=75°F), advisory proxy (TMAX>=95°F days).
- Outcome: CDC WONDER weekly mortality rates for adults 65+ (snapshot file in data/raw/).
