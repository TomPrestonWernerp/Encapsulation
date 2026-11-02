# Quzhou 1026 model bundle

Runtime adapter: `quzhou_1026`; model ID: `quzhou-pretrain-20261026`.

The manifest, calibration JSON, normalization JSON, blocked-angle JSON and
`density_radial_profile.json` are
tracked. `pretrained_combined.pth` is intentionally excluded from Git and must
be copied from the algorithm delivery into this directory before deployment.
The 1026 weight SHA256 is `67924ef86fd43cd8319cd68bfe412d9e3b1695ce2ffb8b4e5a72b9c3cb1335da`.
Normalization comes from `processed_data.pkl:metadata.normalization`, not
`pretrain_stats.json` (which contains training metrics). `provenance.json`
records the delivered asset hashes. Do not combine the 0920 weights/config
with this bundle. The old adapter and sources remain available for rollback;
only one bundle per LidarSN may be placed under the active registry directory.

The source enables frame-wise 2D PM density debiasing. Its 2D builder returns
unity for unsupported angles; the supplied static fallback branch is retained
but is not reached by the current builder, despite older source comments.
Physical alpha is retained. The response exposes
`algorithm.density_debiased`, `density_debias_mode` and `alpha_policy`.

The public API does not accept a region selector. The registry selects this
bundle when every radar ray contains `LidarSN=ZJQZKC_330803_06_01`.

The five training anchors use the platform's real equipment IDs as `AirSN`:
`02260800003`, `02260800012`, `02260800014`, `02260800016`, and
`02260800020`. The 14-Huayou weather record uses `WeatherSN=02260800014`
in the separate `weather` section. The former `QZ_*` identifiers remain
accepted as legacy aliases. Other station records are optional and ignored by
this trained model, with a warning. The five station records remain required.
For the currently reported equipment, PM1_0/TSP are optional and the delivered
feature builder fills their missing positions with zero. Only temperature and
relative_humidity are required from station 14's weather record; missing
pressure/wind_speed/wind_direction use the source builder's fixed defaults
(101.3/2.0/180.0). These substitutions are reported as response warnings and
need scientific acceptance. Station 16's measured weather is not silently
substituted for the model's station-14 source. Station-to-radar distances and
azimuths are fixed in the manifest, not supplied through the public request.
