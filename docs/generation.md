# Generate night tiles

## Installation

Follow [Generate your own tiles](../README.md#generate-your-own-tiles) to clone and install. A CPU is sufficient. The first run needs internet access. `earth-nightlights --help` lists every option. The installer reads [requirements.txt](../requirements.txt) for NumPy, Pillow, SciPy, Rasterio, PMTiles, OpenCV and threadpoolctl. You can use the [published atlas](../README.md#world-atlas) without installing Python.

## Generate a region

Start with one tile around Tokyo Station. Open `tokyo/night.png` to see the result.

```sh
earth-nightlights --point 35.6812 139.7671 -z 11 -f png -o tokyo
```

For a map of Tokyo Bay, generate all tiles intersecting a bounding box.

```sh
earth-nightlights --bbox 139.6 35.4 140.1 35.8 -z 8-11 -w 2 -o bay
```

For a new build, choose exactly one of `--point`, `--bbox` and `--world`. Use a new output directory for each result. The command fetches missing inputs, renders the highest requested zoom once, checks shared edges in both layers and derives lower zooms.

| Option | Meaning |
| --- | --- |
| `--point LAT LON` | One tile at the highest requested zoom. Use decimal degrees, latitude first. |
| `--bbox WEST SOUTH EAST NORTH` | Longitude and latitude of the southwest and northeast corners, in degrees. Split a box crossing the date line into two requests. |
| `--world` | Build a resumable world atlas. See the storage requirements below. |
| `--protomaps FILE_OR_URL` | Local path or HTTP(S) URL of a Protomaps basemap. |
| `--ghsl DIR_OR_URL` | Directory or HTTP(S) base URL containing the three GHSL building rasters. |
| `--viirs FILE_OR_URL` | Local path or HTTP(S) URL of the annual VIIRS raster. |
| `--resume` | Continue an interrupted build using its original output path. |
| `-o, --output DIR` | Required destination for the finished files. |
| `-z, --zoom Z` | One zoom or an inclusive range. Regions support Z8–12 and default to Z10. The world defaults to Z0–12 and the highest level must be 11 or 12. |
| `-w, --workers N` | Maximum parallel workers, default 1. Each additional worker needs more memory. |
| `-f, --format FORMAT` | `pmtiles` (default), `xyz` or regional `png`. |
| `-v, --verbose` | Print progress and save regional diagnostics in `audit.json`. |

Coordinates use WGS84. Web Mercator ends at about 85.0511° north and south. A point exactly on an interior tile boundary selects the tile to the east or south. Lower zooms cover the selected footprint. A partially covered parent tile has transparent night pixels and a zero mask outside the selection.

Regional and world builds use the same renderer. Each lit cell reads its neighbors even when they lie outside the requested area. This also applies to points and boxes beside the date line. Regional PMTiles keep the requested tile bounds, including dark tiles. A box with no lights produces a complete background and a zero dawn mask.

For large regions, request one PMTiles zoom to keep memory use low. Other regional exports assemble the selected image in memory. Large PNGs can exceed the limits of image viewers.

`-v` adds progress messages and, for regions, a separate audit of the highest zoom. It does not change which cells are rendered or the night and dawn files. The audit reads the cached inputs and finished tiles in small sections.

## Supply raster inputs

By default, regional builds request just the byte ranges they need and cache them in `.earth-nightlights/regional/` beside the output. World builds fetch the complete GHSL files automatically.

The cache uses sparse files. A file can appear larger than 100 GB in `ls` even when only a few blocks are stored. Check actual disk use with `du -sh .earth-nightlights/`. Copying the cache to a filesystem without sparse file support can expand it to its full size.

To use local copies, put the three GHSL files in one directory and specify the VIIRS file separately. Use the products named in [sources.toml](../src/sources.toml). Keep the original GHSL filenames listed under `[ghsl.url]`.

```sh
earth-nightlights --bbox 139.6 35.4 140.1 35.8 -z 11 -o bay-local \
  --ghsl ./data/ghsl --viirs ./data/viirs.tif
```

Each option works independently for a region or the world. Local files are read in place. For an HTTP(S) address the generator downloads the full input before preparing cells, including all three files for a GHSL base URL (about 5.20 GB). It verifies and reuses complete downloads for the same URL. Use a new URL for a new file. A Protomaps URL is read in byte ranges instead.

## Use newer source data

Each input can be replaced on its own. Use a new output directory, because a started build keeps its inputs.

- **OpenStreetMap.** Choose a build from the [Protomaps downloads](https://docs.protomaps.com/basemaps/downloads) and pass its address or a local copy with `--protomaps`, with the build date in place of `YYYYMMDD`.

  ```sh
  earth-nightlights --point 35.6812 139.7671 -z 11 -f png -o tokyo-new \
    --protomaps https://build.protomaps.com/YYYYMMDD.pmtiles
  ```

- **VIIRS.** Pass a newer annual raster of the same OpenGeoHub product with `--viirs`. Keep its original filename, which identifies the year in the output metadata. A raster with a different grid is rejected until you update `[night_lights]` in [sources.toml](../src/sources.toml).
- **GHSL.** For another release or epoch, update `[ghsl]` in [sources.toml](../src/sources.toml).
- **Airport aprons.** Follow the [refresh steps](../CONTRIBUTING.md#maintainer-tools).

Compare a small area with an earlier result first. Feature kinds that [parameters.toml](../src/parameters.toml) does not list are ignored without an error, for example after a change of the Protomaps schema. To change the defaults, edit the URLs in [sources.toml](../src/sources.toml) and the dates in [CREDITS.md](../CREDITS.md).

## Generate the world

Plan for a multi-day run. Use your own copy of the [Protomaps basemap](https://docs.protomaps.com/basemaps/downloads) for bulk reads. To copy the required zoom with the [PMTiles CLI](https://docs.protomaps.com/pmtiles/cli), run

```sh
pmtiles extract https://build.protomaps.com/20260811.pmtiles earth-z12.pmtiles --minzoom=12 --maxzoom=12
```

Pass the file with `--protomaps`. A URL also works if its host supports byte ranges (206). The generator then pauses for two seconds after each response unless [sources.toml](../src/sources.toml) lists the host under `[http.interval_s]`. The Z12 copy is about 10 GB. Allow separate space for the three GHSL files (5.20 GB), the VIIRS reference, temporary cells, completed blocks and final output. The default disk reserve is 2 GiB. Start with one worker if memory is limited.

```sh
earth-nightlights --world -w 3 -v -o world --protomaps earth-z12.pmtiles
```

The default Z0–12 range matches the [published atlas](../README.md#world-atlas). Use `-z 0-11` for a smaller atlas.

The generator caches all three GHSL files before preparing the first cell. It processes lit areas in blocks, releases used vector data and builds Z0–7 from successive reductions of Z8. It writes the final files locally.

## Merge regions

Several computers can share a world build. Generate regions of any shape with the usual command, the same highest zoom (11 or 12) and the default PMTiles format. Then combine their output directories.

```sh
earth-nightlights --bbox -180 -62 0 75 -z 12 -o west --protomaps earth-z12.pmtiles
earth-nightlights --bbox 0 -62 180 75 -z 12 -o east --protomaps earth-z12.pmtiles
earth-nightlights merge west east -w 3 -o world
```

The result is identical to a `--world` build with Z0 through that zoom. The command reuses the highest zoom without rendering it, derives the lower zooms and writes the PMTiles archives and `SHA256SUMS`. It reads the VIIRS raster to list the lit cells. Repeat `--viirs` if the regions used it. `-w`, `-v` and `--resume` work as for a build. To resume, repeat the region directories.

The command stops if the regions

- come from different renderer versions, settings or inputs, or end at different zooms
- leave out a lit cell of the world
- repeat a region or disagree where they overlap
- contain changed files or missing tiles

## Renderer version 3

Version 3 adjusts the lamp mix and separates bright sources on the Z12 grid.
The strongest RGB channel controls one exposure gain before the exponential
response. After local contrast, the renderer lowers midtones, deepens gaps
between lights and increases chroma within the available RGB range. The final
gain compares each source with nearby light using its power before exposure.
This lets a strong isolated light reach white while retaining detail in a
bright district. The dawn share still comes from the original optical power.

Z12 uses lossless WebP method 2. For a world build or merge, each
source pair is decoded once for the direct reductions through Z8. Every level
averages the original linear light and dawn loss. The renderer still commits
each zoom of each block separately.

Use a fresh destination and regenerate both layers with the same version on
all workers. Checkpoints and regions from versions 1 and 2 cannot be reused with version 3.
The renderer version is independent of the public archive URL.

## Resume a build

Keep the `.earth-nightlights/` directory next to the destination. Run the command with `--resume` and the original `-o` path. The checkpoint restores the area, zooms and format. You can change the worker count and turn `-v` on or off when resuming.

```sh
earth-nightlights --resume -o world -w 3 -v --protomaps earth-z12.pmtiles
earth-nightlights --resume -o bay-local --ghsl ./data/ghsl --viirs ./data/viirs.tif
```

Repeat `--protomaps`, `--ghsl` and `--viirs` if you used them. The checkpoint identifies the inputs by content and omits paths and URLs, so you can move a file. It also records the settings and the renderer version. A build resumes after code changes that keep the version. If the initial raster download stops before the checkpoint exists, repeat the original command without `--resume`.

World builds verify completed blocks in `.earth-nightlights/world.atlas/` for the example above. Keep the work directory until you have checked both outputs. Regions spanning at least 256 Z9 cells resume at completed Z5 blocks. An interrupted block is rendered again. Other regional builds save prepared and rendered cells, then rebuild the export on restart. Allow disk space for these cells until the export succeeds and the regional checkpoint is removed.

If a data provider answers 403, the generator stops asking that host. Check your access, then delete the host’s JSON file in `.transfers/` named in the error message and run the command again.

World exports include `SHA256SUMS` for both PMTiles archives or for every XYZ tile and `index.json`. After copying the output, run the following command inside the destination directory to check for changes or missing files.

```sh
sha256sum -c SHA256SUMS
```

On macOS, use `shasum -a 256 -c SHA256SUMS`. Regional exports record checksums in `manifest.json` and, for XYZ tiles, in `index.json`. Their records name the input versions and file names, not the addresses they came from.

## Use the results

| Format | Files |
| --- | --- |
| PMTiles v3 | `night.pmtiles` and `night-dawn.pmtiles` containing 256 × 256 lossless WebP tiles. |
| XYZ | `Z/X/Y.webp`, `dawn/Z/X/Y.webp` and `index.json`. Y increases southward. |
| PNG | `night.png` and `dawn.png`. Multiple levels add a suffix such as `-z11`. |

PMTiles exports store tiles in clustered order for regional extraction with `pmtiles extract`. Every format records source credits under `attribution`, the input versions under `sources` and their identity under `build`, in the PMTiles metadata, `index.json` or `manifest.json`.

The night layer works on its own. For dawn, multiply each color channel by `1 - mask / 255` in floating point. Zero leaves the light unchanged. Use matching `release_id` values and the roles `night_rgb` and `dawn_attenuation` when pairing PMTiles. See the [web map](map/atlas.js) for a client example.

World archives and XYZ exports omit very dim tiles. Missing coverage can also leave a blank area. The VIIRS product covers roughly 62° S to 75° N. A cell without any observations stays blank and cannot provide a reference for a seam check. Regional PMTiles include all selected tiles. The imagery estimates individual lights from coarser observations. See [credits and reuse terms](../CREDITS.md) before distributing results.
