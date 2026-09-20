# Quzhou 0920 model bundle

Runtime adapter: `quzhou_0920`

The manifest, calibration JSON, normalization JSON, and blocked-angle JSON are
tracked. `pretrained_combined.pth` is intentionally excluded from Git and must
be copied from the algorithm delivery into this directory before deployment.

The public API does not accept a region selector. The registry selects this
bundle when every radar ray contains `LidarSN=ZJQZKC_330803_06_01`.

The English `AirSN` and `WeatherSN` values are deployment mappings stored in
`manifest.json`. They can be updated there, followed by updating the manifest
asset hashes only when an asset actually changes.
