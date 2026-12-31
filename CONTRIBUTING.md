# Contributing to Earth Nightlights

Start with [installation](docs/generation.md#installation) and [offline tests](tests/README.md). Keep example data synthetic or provide instructions for obtaining permitted inputs. Follow the [source terms](CREDITS.md).

## Rendering changes

Run the same command in both revisions with identical inputs, options and dependency versions, each with a new output directory. Report the command, the revisions and the pixel differences. Describe visual quality and agreement with observations separately. Include a shoreline and a shared cell boundary when relevant.

Lamp placement uses deterministic random streams. If the draw order changes, compare neighborhood brightness as well as individual pixels.

## Maintainer tools

The tools need extra packages that the generator does not use.

```sh
python -m pip install shapely pyshp
```

To rebuild the city labels of the web map, download the Natural Earth ZIP named in [src/sources.toml](src/sources.toml) and run

```sh
python tools/map_cities.py ne_10m_populated_places.zip > docs/map/cities.js
```

To refresh the airport aprons:

1. Update the dates in `[aprons]` and the date and URL in `[airports]` in [src/sources.toml](src/sources.toml).
2. Send `[aprons].query`, with `{snapshot}` replaced by its date, to `[aprons].url` and save the response.
3. Download the OurAirports CSV from `[airports].url`.
4. Run the tool with a new output path. Replace `src/aprons.zip` with the result and update the dates in [CREDITS.md](CREDITS.md).

```sh
python tools/update_aprons.py response.json airports.csv aprons.zip
```

## Stage a distributed build

[tools/distribute.py](tools/distribute.py) splits the VIIRS workload into Z5 blocks, runs the standard generation and merge commands and stages both output layers. Use the same checkout, dependencies and settings on every machine. Install rclone separately and configure a named S3 remote for a **private** R2 bucket. Keep credentials in the rclone configuration or environment. Choose a fresh prefix for each run. A local directory also works for testing.

On the machine with complete local inputs, run

```sh
store=r2:private-bucket/nightlights/run-01
python tools/distribute.py plan "$store" --parts 4 \
  --protomaps earth-z12.pmtiles --ghsl ./data/ghsl --viirs ./data/annual.tif
```

Keep the original VIIRS filename in place of `annual.tif`. The planner uploads all five inputs and writes the plan with their SHA-256 digests last. The plan balances counts of lit cells. Dense cities can take longer.

Set the same `store` on each worker. Give each its own part number from 1 through the requested count.

```sh
python tools/distribute.py render "$store" 1 -w 3
```

Each worker downloads the inputs once and checks their SHA-256 digests, including when it reuses local copies. It keeps local results and uploads each Z12 pair before its manifest. Repeat the command to skip uploaded blocks and resume interrupted local work. Use `--work DIR` to place the default `dist/` workspace on a disk with space for the inputs, checkpoints and regional outputs.

After all parts finish, run on a machine with room for the regions, intermediate atlas and final pair

```sh
python tools/distribute.py collect "$store" -w 3
```

Collection fetches missing regional files and VIIRS, runs [merge](docs/generation.md#merge-regions) to verify regional SHA-256 digests and combine the tiles, then stages `earth.pmtiles`, `earth-dawn.pmtiles` and `SHA256SUMS` under `final/v1/` in the private prefix. Repeat the same command after interruption. The tool checks existing objects and stops on conflicting uploads. Keep one writer per part. Staging leaves the live map unchanged.

### Limit storage and request costs

The tool lists objects in batches and uses 64 MiB parts for multipart uploads. It checks the size and MD5 reported by rclone after each upload without downloading the object. Multipart objects require the MD5 metadata written by rclone. A missing or conflicting checksum stops the transfer. This checks metadata only. Verify the final files with `sha256sum -c SHA256SUMS` when downloading them for publication.

Keep the local workspace across retries. The tool never deletes remote files. After verifying the release, expire the run's `inputs/` and `regions/` prefixes according to your retention policy. Exclude `final/` from temporary storage rules.

## Web map

<https://earth-nightlights.chizumon.dev/> serves the files of `docs/map/` at its root and both PMTiles archives under `/v1/`. The host must answer byte range requests with status 206. After publishing, check the Midnight and Dawn switch and both label languages.
