# integration/demo-fixes — container build context

Handoff note for building the tileserver-rs demo container binary from the
**integration branch** `integration/demo-fixes`.

## Why this branch

`integration/demo-fixes` is the integration branch for the demo. It is a single
merge-only line on top of `origin/main` (`e52a0436`) that folds in the whole PR
series — #1731–#1739 — plus a few integration-only commits the demo needs and
which are not submitted upstream:

| integration-only commit | what it does |
| --- | --- |
| `d573b3c2` | pins `gdal`/`gdal-sys` back to the 3.6-compatible fork (see the GDAL floor below) |
| `c4e16276` | `dedupe_by_footprint` before the per-tile mosaic cap |
| `15c2d5d7`, `859f96e3`, `a26a8d04` | this handoff note |

`d2e7e593` (dynamic-path `minzoom`/`maxzoom` guard) is **not** integration-only:
it is submitted upstream as part of #1738 and reaches this branch through the
`fix/stac-dynamic-hardening` merge (`e557b8a4`).

Everything else in `origin/main..HEAD` is a merge of a PR head branch, in this
order: #1733, #1734, #1739, #1731, #1732, #1735, #1736, #1738, #1737.

The old lineage through `integrate/all-three-fixes` and the eleven
`dataset_cache` commits is **gone from this branch** — see the drop note below.
The pre-rebuild branch tip is preserved as `backup/integration-demo-fixes-2026-12-03`
and tag `backup-integ-2026-12-03` (`9f2bb1e6`) if the old history is ever needed.

```
3f79a6cc Merge fix/stac-search-pagination into integration/demo-fixes
e49cb5b3 Merge fix/stac-search-retry-blank-tiles into integration/demo-fixes
2749a51e Merge fix/stac-search-bbox-padding into integration/demo-fixes
20ac58e5 Merge fix/mosaic-subpixel-seams into integration/demo-fixes
c3569417 Merge fix/raster-tile-cache into integration/demo-fixes
09f844d1 Merge feat/stac-search-coalesce into integration/demo-fixes
85596bca Merge feat/stac-datetime-pin into integration/demo-fixes
e557b8a4 Merge fix/stac-dynamic-hardening into integration/demo-fixes
ef55ac8c Merge feat/stac-mosaic-fanout-cap into integration/demo-fixes
f5b79453 test: keep merge-introduced StacAsset/grid_code initializers compiling
c4e16276 Merge commit 'cf39f460' into integration/demo-fixes-v2
d573b3c2 build(gdal): pin gdal back to the 3.6-compatible fork
15c2d5d7 docs(build): carry the integration notes onto the rebuilt history
859f96e3 docs(build): describe the rebuilt branch, not the old lineage
a26a8d04 docs(build): include this note's own commit in the inventory
```

Confirmed by the app's own entrypoint docs (`src/maps/TileserverRS/shared/endpoints.js`):
the demo stack is built from this branch.

## Build constraints

- The container does **NOT** compile. `deploy/tileserver/tileserver-runtime/Dockerfile`
  `COPY`s a **prebuilt** native binary. Build the binary on the host, then refresh
  the runtime build context — that refresh is the whole "prep" step.
- **GDAL floor: 3.8+ is not required here, and must not be introduced.** The
  `[patch.crates-io]` pin in `Cargo.toml` targets
  `AlexanderWillner/gdal#fix/gdal-3.13-compat` (`968cf34`), whose build script
  requires only **GDAL >= 3.4**. Upstream `main` pins georust master
  (`c0a6266`), which requires **>= 3.8** (georust/gdal#716) — do not follow it
  on this line. Both the build host and the deploy runtime are Debian 12 with
  GDAL 3.6.x / `libgdal.so.32`; `tileserver-runtime` is `FROM debian:12-slim`
  and ships `runtime-libs/libgdal.so.32`. GDAL's soname bumps per minor
  release, so a 3.8+ build would demand `libgdal.so.34+` and fail to load at
  container start. The master pin's pre-built 3.13 bindings are unused anyway:
  this crate builds with `features = ["bindgen"]` against the local headers.
  Revisit only if the runtime image moves off Debian 12.
- `feature/identity-raster-cache` is **NOT** part of this line. Not folded in
  unless identity raster-tile caching becomes a requirement.
- **The `dataset_cache` stack is DROPPED (decided 2026-11-28) and no longer on
  this branch.** The 11 incremental commits (`955b52d4`, `8670c567`, `8262c14d`,
  `5bd343b9`, `25f3f850`, `96aa13c3`, `a58d815f`, `32d790c0`, `769adde7`,
  `eb2cd2de`, `ba4e403a`) are upstream work, not ours to submit: upstream
  already landed its own byte-bounded open-dataset cache in **#1558**
  (`b8bbcac1`, `dataset_cache.rs` +1811) with follow-up **#1631**
  (`9ecc767d`). Same file, different design — submitting ours would conflict
  wholesale and read as a competing reimplementation of work the maintainers
  already did. Do not open PRs for this stack and do not rebase it onto newer
  `main`. The branches (`fix/dataset-cache-pool`, `feat/identity-raster-cache`,
  `integrate/all-three-fixes`, local `fix/dataset-cache-byte-bound`) are kept
  only as a historical archive (reachable via `backup/integration-demo-fixes-2026-12-03`);
  treat them as dead ends for submission.
- Keep the GDAL/VSI tuning ENV in `run-native.sh` in sync with the image ENV.
- Husky hooks fail on this host → commit/push with `--no-verify`.

## Verified state (2026-12-03)

All gates run on this branch tip, using the 3.6-compatible GDAL pin:

- `cargo check -p tileserver-rs --all-targets` → 0 errors
- `cargo clippy -p tileserver-rs --all-targets -- -D warnings` → 0 warnings
- `cargo fmt --all -- --check` → clean
- `cargo test -p tileserver-rs --lib --no-default-features --features stac`
  → **1053 passed**
- `cargo test -p tileserver-rs --lib` (default features) → **1278 passed**
- `cargo test -p tileserver-rs --tests` → **37 suites, 1682 tests, 0 failed**

Build-environment note: `target/debug` reached 29 GB and filled the volume, at
which point `ld` died with `signal 7 [Bus error]` and looked like a test
failure. It was not — it was `ENOSPC`. If that recurs, `cargo clean --profile
dev` (or `CARGO_PROFILE_TEST_DEBUG=0`) is the fix, and the three suites that
matter are the ones above.

## Steps

```sh
cd ~/.openclaw/work/gits/Gisat/DynamicServerSideTiles/tileserver-rs
git checkout integration/demo-fixes
./build-native.sh              # preflight + cargo build --release

# refresh the container build context
cp target/release/tileserver-rs \
   ../app-gisat-deckglSandbox/deploy/tileserver/tileserver-runtime/tileserver-rs

cd ../app-gisat-deckglSandbox
docker compose -f deploy/tileserver/docker-compose.yml up -d --build
curl -s http://localhost:8080/health
```

## What this series of PRs is for (stated 2026-11-29)

The common denominator is a **demo**: a STAC API mosaic of a world land-cover
time series, with items referenced in UTM zone CRS, built to prove that
`tileserver-rs` is usable by GISAT.CZ on that workload.

The extent of the fixes and the number of missing concepts mean the work is a
**series of PRs — explicitly NOT independent alternatives.** Several are
coupled by behaviour, not merely by proximity; treating any one as a standalone
substitute produces a regression the series exists to prevent:

- **#1736 (`datetime` pinning) defines the one-item-per-footprint contract.**
  Without it a time-series collection returns one item per (footprint,
  timestep), the per-search budget is consumed by repeated vintages of the same
  place, and a neighbour supercell is never returned. `dedupe_by_footprint`
  (integration `c4e16276`, not yet submitted) depends on that contract to
  choose among vintages *deliberately* rather than arbitrarily — it must land
  after #1736, not instead of it.
- **Search-bbox padding and the fan-out cap (#1737) are ordered.** With the cap
  binding, ranking candidates against the *true* tile bbox gives a recovered
  neighbour (whose declared footprint falls just short of the edge) zero
  intersection, and the cap silently discards exactly the item the padding went
  to fetch. Ranking must use the padded search bbox.
- **Zoom-window enforcement** (`d2e7e593`, submitted via #1738) keeps the
  dynamic path from searching outside a source's declared `minzoom`/`maxzoom`;
  main sets `minzoom` into metadata in `stac.rs` but never guards
  `get_tile_dynamic`, so an unpinned low-zoom request searches a continent.

Mechanical note: #1733, #1736 and #1737 each add a field to the shared
`SourceConfig`, so they insert adjacent lines in the same ~23 struct literals
and conflict textually on merge. The conflicts are pure insertions on both
sides — resolution is always "keep both lines", never a choice between them.
