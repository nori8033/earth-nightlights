# Tests

Run the offline tests from the repository root after [installation](../docs/generation.md#installation).

```sh
python -m unittest discover -v
```

The tests use synthetic data and need no downloads. The [renderer tests](test_render.py) draw a [synthetic scene](scene.py) and compare one Z11 tile and its dawn mask with stored images. A small pixel tolerance covers numeric differences across CPU implementations. They also check that neighboring cells agree exactly and that light follows the satellite. The other tests cover range reads, checksums, grid alignment, coordinates, tile formats and resuming an atlas.

## Regional audit

Use `-v` with a [regional command](../docs/generation.md#generate-a-region) to save `audit.json`. Checks run at the highest requested zoom. The JSON report uses global pixel coordinates at that zoom, with x increasing eastward and y southward. Each geographic example identifies the upper left of a block. Tile edge examples identify the start of a segment.

- The report lists both layers’ boundary hashes. Cells skipped by the VIIRS scan are marked `unlit` or `unobserved`. The geographic screen flags bright land and dark infrastructure using the same satellite reference as the generator.
- The scan of 64-pixel edge segments looks for abrupt changes in the night layer of the rendered cells. A real shoreline or road can also trigger a flag.
- Review lit open water, unsupported light on dark land, dark mapped roads or built areas with bright observations, and dark bridge blocks. The report lists counts and up to ten locations per category and cell. Inspect the masks and the wider render before changing the generator.
