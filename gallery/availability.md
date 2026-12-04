# Cross-dataset derived-variable availability matrix

One combined figure per variable (`gallery/fig_<product>.png`);
`✓` = rendered, `E` = compute error, `·` = inputs not available.

| product | WeatherBench 2005 (5.625°) | ERA5 (pressure-level, 1°) (2005-12) | CMIP5 ACCESS1-3 (2005-12) | CMIP5 BNU-ESM (2005-12) | CMIP6 AWI-CM-1-1-MR (2005-12) | CMIP6 ACCESS-CM2 (2005-12) | BARRA-C2 AUST-04 mon (2005-12) | BARPA-C NorESM2-MM historical (2005-12) | CCAM NorESM2-MM historical (2005-12) |
|---|---|---|---|---|---|---|---|---|---|
| wind_speed | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| wind_vector | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| wind_direction | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| relative_humidity | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| dewpoint | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| potential_temperature | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| virtual_temperature | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| mixing_ratio | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| wind_divergence | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| relative_vorticity | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| absolute_vorticity | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| coriolis_parameter | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| wind_shear | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| geostrophic_wind | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| moisture_flux | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| moisture_flux_magnitude | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| moisture_flux_divergence | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ivt | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ivt_u | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ivt_v | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ivt_magnitude | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| precipitable_water | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| geopotential_height | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| layer_thickness | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| pressure_thickness | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| lapse_rate | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| brunt_vaisala_frequency | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| freezing_level | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| precipitation_rate | ✓ | · | · | · | · | · | · | · | · |
| precipitation_accumulation | ✓ | · | · | · | · | · | · | · | · |
| precipitation_anomaly | ✓ | · | · | · | · | · | · | · | · |
| precipitation_percent_anomaly | ✓ | · | · | · | · | · | · | · | · |
| climatology | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| anomaly | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| standardized_anomaly | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| seasonal_mean | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| annual_mean | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| rolling_mean | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| linear_trend | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| percentile | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| extreme_frequency | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| cape | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| cin | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| lifted_index | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| surface_cape | · | · | · | · | · | · | ✓ | · | · |
| equivalent_potential_temperature | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| wet_bulb_temperature | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Not available anywhere: the daily temperature range (no tasmax/tasmin
in any gallery source) and the ocean/generic vector products (no such
roles in any gallery source). The four precipitation products render
on wb00 only (its tp is per-step hourly totals in metres -- verified
empirically 2026-10-04, superseding the accumulate hypothesis; the
other collections either store a flux, deliberately unmapped, or do
not load a precipitation stem). The surface-CAPE product renders on
barra2 only (the sole gallery source binding the screen-level roles
ps/tas/huss).

Conventions: identical plot kind + colormap per variable across
datasets, per-panel colour scales, per-level products at the level
nearest 850 hPa of each dataset's own axis, first time step rendered
(last for the rolling mean). Panel titles carry the dataset label,
level and time stamp.

