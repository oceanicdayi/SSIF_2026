# Observation-data split

- Source JSON files: 1040
- Unique physical events retained: 966
- Training events: 672 (≈70%)
- Validation events: 147 (≈15%)
- Testing events: 147 (≈15%)
- Random seed: 20260803
- Stratification: 0.5-magnitude bins
- Duplicate/revision files excluded: 73

## Cleaning (post-split)

- Removed incomplete event `20240815_233553` (missing `eq_info` / `epicenter_distance`)
- Replaced intensity sentinel `-99` with JSON `null`
- Normalized `times` and `eq_info.origin_time` to `YYYY-MM-DDTHH:MM:SS` (no milliseconds)

The source directory was not modified. Physical events are identified by the
`YYYYMMDD_HHMMSS` filename stem so alternate metadata timestamps for the same
earthquake cannot cross splits. See `manifests/split_summary.json` and the CSV
manifests for full provenance and magnitude distributions.
