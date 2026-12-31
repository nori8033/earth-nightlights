# Earth Nightlights development guide

Write code comments, documentation, commit messages and pull requests in English. The exception is the Japanese introduction in the [README](README.md). Read the README and the [contribution guide](CONTRIBUTING.md) before starting.

## Code

- Give each source file a short module docstring or header comment. State assumptions such as grid units, random draw order and boundary handling where they matter.
- Describe every external input in [sources.toml](src/sources.toml). Python modules contain no source addresses.
- Keep values that several modules share, or that a maintainer may want to change, in [parameters.toml](src/parameters.toml). Leave a coefficient beside its formula when only that formula uses it. Give each setting its unit in the name or a comment.
- Keep only code that a documented command uses. When a method is replaced, remove the old code, options, tests and documents in the same change.
- Prefer functions and plain data. Add a class only when it holds state across several operations.
- Increase `[render].version` in [parameters.toml](src/parameters.toml) when a code change alters output pixels or checkpoint files. A new version, parameter or input stops unfinished builds from resuming and regions from merging with older ones. Mention this in the pull request.

## Data and verification

- Keep secrets, authenticated URLs and personal paths out of the repository, logs and output metadata. Keep bulk tiles and caches outside Git.
- Record version, retrieval date, attribution and terms for each input in [sources.toml](src/sources.toml) and [CREDITS.md](CREDITS.md).
- Keep tests independent of network access and external accounts.
- Check rendering changes on the smallest relevant area, including coasts, bridges, dark regions, seams and the antimeridian as applicable.
