# Earth Nightlights

**[世界地図を見る](https://earth-nightlights.chizumon.dev/)**

Earth Nightlights は、デジタル地球儀、プラネタリウム、Web地図向けに、世界の精細な夜景地図を生成するプロジェクトです。
OpenStreetMap の地理情報をもとに光源を置き、GHSLの建物情報で光源の色や強さを決定し、VIIRSの衛星観測データを用いて全球での明るさのバランスを調整しています。
全球で明るさのバランスがとれた高解像度の夜間タイル画像がなかったので自作しました。MIT/CC BY 4.0/ODbLの範囲でご自由にご利用ください。

インストール方法、使い方、データのダウンロード、ライセンスは、以下の英語の説明を参照してください。

---

**[Explore the world map](https://earth-nightlights.chizumon.dev/)** · [Tokyo](https://earth-nightlights.chizumon.dev/#12/35.65500/139.77300/0) · [Paris](https://earth-nightlights.chizumon.dev/#11/48.86000/2.34000/0) · [New York](https://earth-nightlights.chizumon.dev/#11/40.73000/-73.97000/0)

Earth Nightlights creates detailed nighttime maps of the world for virtual globes, planetariums, and web maps. It uses road networks and land use data from OpenStreetMap, supplemented by building data from the Global Human Settlement Layer (GHSL), to estimate the distribution of lights. Local brightness is then calibrated using annual satellite observations from VIIRS. The positions and colors of individual lights are estimates.

[![Tokyo Bay at night, with bridges crossing the rivers and port lights along the waterfront](docs/images/tokyo-z11.webp)](docs/images/tokyo-z11.webp)

*Tokyo and Tokyo Bay, rendered at Z11 (about 62 m per pixel). The VIIRS observations are spaced about 500 m apart. [Image credits](CREDITS.md#geographic-and-observational-sources).*

## World atlas

The [web map](https://earth-nightlights.chizumon.dev/) shows both layers. Switch between **Midnight** and **Dawn** to see which lights dim before sunrise.

| Download | Size (bytes) | Contents |
| --- | ---: | --- |
| [earth.pmtiles](https://earth-nightlights.chizumon.dev/v1/earth.pmtiles) | 3,985,129,463 | Night colors, usable on their own |
| [earth-dawn.pmtiles](https://earth-nightlights.chizumon.dev/v1/earth-dawn.pmtiles) | 3,364,560,290 | Optional mask giving the fraction of light that fades |

Each v1 archive contains **944,676 tiles at Z0–12** in Web Mercator. The tiles are 256 × 256 lossless WebP images in PMTiles v3. Both archives include source credits and dataset versions. For production use, host your own copy and verify it against [SHA256SUMS](https://earth-nightlights.chizumon.dev/v1/SHA256SUMS).

Use the [PMTiles CLI](https://docs.protomaps.com/pmtiles/cli) to download just the Z12 tiles around Tokyo Station.

```sh
pmtiles extract https://earth-nightlights.chizumon.dev/v1/earth.pmtiles tokyo.pmtiles \
  --bbox=139.76,35.67,139.77,35.68 --minzoom=12 --maxzoom=12
```

For dawn, repeat the command with `earth-dawn.pmtiles` and a separate output file. Check that both `release_id` values match before [applying the dawn mask](docs/generation.md#use-the-results).

The preview image shows the original rendering. The current downloads use [renderer version 3](docs/generation.md#renderer-version-3), which changes the lamp colors, separates bright points in dense districts and filters out junction lights on water. Check the build version in the archive metadata when comparing releases.

## Generate your own tiles

Use Python 3.12 or later on Linux, macOS or WSL. The steps below were tested with Python 3.12.

```sh
git clone https://github.com/nori8033/earth-nightlights
cd earth-nightlights
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
earth-nightlights --point 35.6812 139.7671 -z 11 -f png -o tokyo
```

Open `tokyo/night.png`. The [generation guide](docs/generation.md) covers bounding boxes, world generation, downloads and output formats.

To follow updates of the map or satellite data, [use newer source data](docs/generation.md#use-newer-source-data) with `--protomaps` and `--viirs`. These options and `--ghsl` accept local files or URLs. To divide a world build, [merge finished regions](docs/generation.md#merge-regions). To [resume an interrupted build](docs/generation.md#resume-a-build), pass `--resume` and the same output path.

## Contributing

Start with the [contribution guide](CONTRIBUTING.md) and [offline tests](tests/README.md). When reporting a map problem, include a link to the location and the zoom level.

## Licensing

- **Software** · [MIT](LICENSE)
- **Original documentation, configuration, test images, the Tokyo example, night images and dawn masks** · [CC BY 4.0](LICENSE-CC-BY-4.0.txt)
- **[Airport apron database](src/aprons.zip)** · © OpenStreetMap contributors, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

See [credits and reuse terms](CREDITS.md) for third-party inputs and map attribution.

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) via Protomaps. GHSL © European Union. Annual VIIRS lights from [EOG and OpenGeoHub](https://zenodo.org/records/17294744).
