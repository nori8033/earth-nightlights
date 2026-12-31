# Earth Nightlights credits

© 2026 Earth Nightlights contributors

## Reusing Earth Nightlights

Keep the [MIT notice](LICENSE) with copies or substantial portions of the software, including Python modules, JavaScript, stylesheets and test code.

The project's original documentation, configuration files (`src/parameters.toml` and `src/sources.toml`), synthetic test images, the Tokyo example image and the published night images and dawn masks are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The [full license](LICENSE-CC-BY-4.0.txt) is included. Credit the project, link to the source and license, retain applicable notices and describe changes. For example, for a cropped image:

> [Earth Nightlights](https://github.com/nori8033/earth-nightlights) © 2026 Earth Nightlights contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped from the original. Map data [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright) via Protomaps. GHSL © European Union. Annual VIIRS lights from [EOG and OpenGeoHub](https://zenodo.org/records/17294744).

Retain the source credits supplied with your release. Third-party inputs, quoted material and databases covered by other terms retain their respective licenses. The project licenses cover only rights held by Earth Nightlights contributors.

## Geographic and observational sources

- **OpenStreetMap** — [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Vector tiles by [Protomaps](https://protomaps.com/) from the 2026-08-11 build. Roads, land use and water polygons help place lamps. Display attribution with maps and downloads. Preserve any accompanying offer for a derived database.
- **Airport aprons** — The bundled [aprons.zip](src/aprons.zip) is a separate database of selected, dissolved and reprojected polygons from [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright), distributed under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The bundled data uses the 2026-12-14 snapshot retrieved on 2026-12-27. Keep the license, the attribution and processing notes in the ZIP’s `manifest.json`, and the visible map credit.
- **Airport locations** — [OurAirports](https://ourairports.com/data/), public domain. The [refresh tool](tools/update_aprons.py) selects large airports from the 2026-12-26 snapshot within Web Mercator coverage.
- **Global Human Settlement Layer** — © European Union 1995–2026. Pesaresi and Politis, European Commission, Joint Research Centre. [GHS-BUILT-S and non-residential surface](https://data.jrc.ec.europa.eu/dataset/9f06f36f-4b11-47ec-abb0-4f8b7b1d72ea) and [GHS-BUILT-V](https://data.jrc.ec.europa.eu/dataset/ab2f107a-03cd-47a3-85e5-139d8ec63283), R2023A, epoch 2020, 100 m, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing includes reprojection and aggregation.
- **Annual night light** — C. D. Elvidge, M. Zhizhin, T. Ghosh, F.-C. Hsu and J. Taneja, [Annual Time Series of Global VIIRS Nighttime Lights Derived from Monthly Averages: 2012 to 2019](https://doi.org/10.3390/rs13050922), Remote Sensing 13(5), 2021. Earth Observation Group, Payne Institute for Public Policy, Colorado School of Mines. Annual file for 2024, accessed 2026-12-24, published by [OpenGeoHub](https://zenodo.org/records/17294744), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing includes resampling, gap filling and display compression.

Earth Nightlights generates estimates. The source providers do not certify the resulting images. The [source catalogue](src/sources.toml) records input versions and dates.

### Redistributing maps and data

Display the linked [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright) credit when embedding a map. If you collapse it after five seconds, keep it accessible through a visible control such as About. Follow the [OSMF attribution guidelines](https://osmfoundation.org/wiki/Licence/Attribution_Guidelines). The bundled apron database includes its own license, processing notes and snapshot information.

- **Night images.** We treat these rendered rasters as [Produced Works](https://osmfoundation.org/wiki/Licence/Community_Guidelines/Produced_Work_-_Guideline). Keep the credits above when sharing them.
- **Dawn masks.** Each pixel records the fraction of modeled light that fades before dawn. Keep the source credits with the mask, including when distributing it separately.
- **Databases.** The full [apron database](src/aprons.zip) is available under ODbL 1.0. If you publicly use a Derivative Database, including through a Produced Work, follow [ODbL sections 4.4–4.6](https://opendatacommons.org/licenses/odbl/1-0/), including the applicable share-alike and machine-readable access requirements.

### Interactive map

The viewer uses [Natural Earth populated places](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-populated-places/) at 1:10m, version 5.1.2, retrieved 2026-12-28, [public domain](https://www.naturalearthdata.com/about/terms-of-use/). Labels use English and Japanese names, rounded WGS84 points and population groups for display priority. These historical estimates do not determine the modeled lights.

In Japan the viewer places prefecture names at the corresponding city coordinates. The five capitals absent from this edition use rounded [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing) P625 coordinates (CC0, retrieved 2026-12-28) for [Saitama](https://www.wikidata.org/wiki/Q134635), [Chiba](https://www.wikidata.org/wiki/Q170616), [Nara](https://www.wikidata.org/wiki/Q169134), [Yamaguchi](https://www.wikidata.org/wiki/Q207876) and [Saga](https://www.wikidata.org/wiki/Q209766). These points represent city locations.

The viewer loads [Leaflet 1.9.4](https://github.com/Leaflet/Leaflet/blob/v1.9.4/LICENSE) (BSD-2-Clause) and [PMTiles for JavaScript 4.3.0](https://www.npmjs.com/package/pmtiles/v/4.3.0) (BSD-3-Clause) from jsDelivr.
