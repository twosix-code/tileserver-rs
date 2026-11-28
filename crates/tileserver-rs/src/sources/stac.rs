//! STAC catalog-driven COG discovery and tile serving.
//!
//! This module implements a tile source that discovers Cloud-Optimized GeoTIFF
//! (COG) assets from STAC API catalogs and serves them as raster tiles.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::config::SourceConfig;
use crate::error::{Result, TileServerError};
use crate::sources::cog::CogSource;
use crate::sources::{TileData, TileFormat, TileMetadata, TileSource};

/// MIME type for Cloud-Optimized GeoTIFF files.
const COG_MIME_TYPE: &str = "image/tiff; application=geotiff; profile=cloud-optimized";

/// MIME type prefix for standard GeoTIFF files.
const GEOTIFF_MIME_TYPE: &str = "image/tiff";

/// A discovered COG asset from a STAC catalog item.
///
/// The priority metadata (`datetime`, `cloud_cover`) drives pixel-selection
/// strategies such as `lowest_cloud_cover` and `most_recent`; both are
/// optional because STAC items are not required to provide them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StacAsset {
    /// Unique identifier from the STAC item.
    pub id: String,
    /// URL to the COG file.
    pub href: String,
    /// Bounding box as `[west, south, east, north]`.
    pub bbox: [f64; 4],
    /// Human-readable title of the asset.
    pub title: String,
    /// RFC 3339 capture timestamp from `properties.datetime`, when present.
    /// Used by the `most_recent` pixel-selection method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datetime: Option<String>,
    /// Cloud cover percentage `[0.0, 100.0]` from `properties.eo:cloud_cover`,
    /// when present. Used by the `lowest_cloud_cover` pixel-selection method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloud_cover: Option<f64>,
}

/// A tile source backed by STAC API catalog discovery.
///
/// Queries a STAC API for items in a collection, extracts COG asset URLs,
/// and delegates tile serving to either the first-asset [`CogSource`] (Phase 1)
/// or a dynamic per-tile bbox-search path (Phase 2/3, when `dynamic=true`).
pub struct StacSource {
    id: String,
    metadata: TileMetadata,
    cog_source: Option<Arc<CogSource>>,
    discovered_assets: Vec<StacAsset>,
    /// Phase 2/3: dynamic per-tile discovery config (populated when
    /// `dynamic=true` in [`SourceConfig`]).
    dynamic: Option<DynamicConfig>,
}

/// Configuration needed to re-query STAC for each incoming tile (Phase 2+).
#[derive(Clone)]
struct DynamicConfig {
    /// STAC API root URL (same as static path).
    api_url: String,
    /// Collection id to search within.
    collection: String,
    /// Asset role used to pick the COG asset out of returned items.
    asset_role: String,
    /// Optional RFC 3339 instant pinning every search to one point in time.
    /// Already validated by [`parse_datetime_instant`] at source construction;
    /// `None` leaves the source unpinned.
    datetime: Option<String>,
    /// Page size for each STAC `/search` request (the `limit` sent on the wire).
    /// The total number of items fetched per tile is bounded by
    /// `max_total_items`, which may span several pages.
    max_items: usize,
    /// Upper bound on the TOTAL number of items fetched per tile across all
    /// pages. Bounds the number of remote COG opens a single tile can trigger.
    max_total_items: usize,
    /// Hard cap on how many assets a single tile may composite. See
    /// [`SourceConfig::mosaic_max_assets`]; `0` means unlimited.
    mosaic_max_assets: usize,
    /// Base SourceConfig cloned into each ad-hoc [`CogSource`].
    template: SourceConfig,
}

impl StacSource {
    /// Create a new STAC source from configuration.
    ///
    /// Discovers COG assets from the configured STAC API endpoint and
    /// initializes a [`CogSource`] for the first discovered asset.
    ///
    /// # Errors
    ///
    /// Returns [`TileServerError::StacError`] if:
    /// - The `collection` field is missing from config
    /// - The STAC API request fails or returns invalid JSON
    /// - No features are found in the STAC response
    pub async fn new(config: &SourceConfig) -> Result<Self> {
        let api_url = &config.path;
        let collection = config.collection.as_deref().ok_or_else(|| {
            TileServerError::StacError("'collection' is required for stac sources".to_string())
        })?;
        let asset_role = &config.asset_role;
        let max_items = config.max_items;

        // Validate the configured instant locally (shape only). Everything
        // semantic — does it match anything, is it inside the collection's
        // temporal extent, is the result one item per footprint — is answered
        // by the STAC API itself on the startup search below.
        //
        // Decision (2026-11-12): no date library. A `chrono` direct dependency
        // and an `extent.temporal.interval` envelope check were both dropped in
        // favour of letting the API be the oracle: it already rejects a bare
        // year with HTTP 400, and an instant that matches nothing comes back as
        // an empty result set, which the startup search sees directly. The cost
        // is that a typo'd instant is not *rejected* here — so a pinned source
        // that discovers zero items logs a `warn` (below), not an `info`. That
        // warning is the compensating control; it must stay loud.
        let datetime =
            match config.datetime.as_deref() {
                Some(raw) => Some(parse_datetime_instant(raw).map_err(|e| {
                    TileServerError::StacError(format!("source '{}': {e}", config.id))
                })?),
                None => None,
            };

        let assets = discover_assets(
            api_url,
            collection,
            asset_role,
            max_items,
            config.stac_bbox,
            datetime.as_deref(),
        )
        .await?;

        // Global STAC contract: a source's query must return exactly one item
        // per footprint. More than one is what a time-series collection looks
        // like — the fix is to pin it with `datetime`, so say that.
        validate_single_item_per_footprint(&assets, collection, datetime.as_deref())
            .map_err(|e| TileServerError::StacError(format!("source '{}': {e}", config.id)))?;

        if assets.is_empty() {
            // A pinned source that matches nothing is a configuration smell:
            // a typo'd instant, or one outside the collection's temporal
            // extent, serves voids everywhere and looks like "the server went
            // down". Without an envelope check this warning is the only signal
            // at startup, so it is `warn` — and it names the knob to check.
            if let Some(dt) = datetime.as_deref() {
                tracing::warn!(
                    source = %config.id,
                    collection,
                    datetime = dt,
                    "stac source discovered no items for this datetime; every tile will be a \
                     void — check the instant is inside the collection's temporal extent"
                );
            } else {
                tracing::info!(
                    source = %config.id,
                    collection,
                    "stac source discovered no items; its tiles will be voids"
                );
            }
        }

        let bounds = config.stac_bbox.or_else(|| compute_merged_bounds(&assets));
        let name = config
            .name
            .clone()
            .unwrap_or_else(|| format!("STAC: {collection}"));

        let cog_source = match assets.first() {
            Some(first) => first_asset_source(config, &first.href).await,
            None => None,
        };

        let dynamic = if config.dynamic {
            Some(DynamicConfig {
                api_url: api_url.to_string(),
                collection: collection.to_string(),
                asset_role: asset_role.to_string(),
                datetime: datetime.clone(),
                max_items,
                max_total_items: config.max_total_items,
                mosaic_max_assets: config.mosaic_max_assets,
                template: config.clone(),
            })
        } else {
            None
        };

        let metadata = TileMetadata {
            id: config.id.clone(),
            name,
            description: config.description.clone(),
            attribution: config.attribution.clone(),
            format: TileFormat::Png,
            minzoom: config.minzoom.unwrap_or(0),
            maxzoom: config.maxzoom.unwrap_or(18),
            bounds,
            center: bounds.map(|b| [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, 10.0]),
            vector_layers: None,
        };

        Ok(Self {
            id: config.id.clone(),
            metadata,
            cog_source,
            discovered_assets: assets,
            dynamic,
        })
    }

    /// Returns the list of discovered STAC assets.
    #[must_use]
    pub fn discovered_assets(&self) -> &[StacAsset] {
        &self.discovered_assets
    }

    /// Returns the source identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }
}

#[async_trait]
impl TileSource for StacSource {
    async fn get_tile(&self, z: u8, x: u32, y: u32) -> Result<Option<TileData>> {
        if let Some(ref dyn_cfg) = self.dynamic {
            return self.get_tile_dynamic(dyn_cfg, z, x, y).await;
        }
        match self.cog_source.as_ref() {
            Some(cog) => cog.get_tile(z, x, y).await,
            None => Ok(None),
        }
    }

    fn metadata(&self) -> &TileMetadata {
        &self.metadata
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl StacSource {
    /// Phase 2/3: resolve a single tile via dynamic STAC bbox-search.
    ///
    /// 1. Convert XYZ to a WGS-84 bbox.
    /// 2. POST `/search` with `bbox` + `collections` + `limit` to find
    ///    items whose footprints intersect the tile.
    /// 3. If the result set contains exactly one item, render directly
    ///    from its COG (Phase 2).
    /// 4. Otherwise composite the top-N candidates into a single tile
    ///    by rendering each and painting them in order (Phase 3 mosaic).
    async fn get_tile_dynamic(
        &self,
        cfg: &DynamicConfig,
        z: u8,
        x: u32,
        y: u32,
    ) -> Result<Option<TileData>> {
        // Honour the source's declared zoom window. Without this guard `minzoom`
        // is TileJSON-advisory only and a non-conforming client can drive a z0
        // request into a full continental fan-out. Post-pinning the worst case
        // is bounded (budget + 2xCPU one-shot opens): a latency and
        // upstream-load problem, not a memory cliff — but still not a request
        // we should serve.
        if z < self.metadata.minzoom || z > self.metadata.maxzoom {
            return Ok(None);
        }

        let bbox = tile_to_wgs84_bbox(z, x, y);
        // Query with a slightly padded bbox: provider footprints under-report
        // the pixels their COGs actually hold at supercell edges, so an exact
        // tile bbox drops a genuine contributor and leaves a horizontal band
        // of void (see SEARCH_BBOX_PAD_DEG). Ranking and rendering below still
        // use the true `bbox`.
        let search_bbox = pad_search_bbox(bbox);
        let assets = match discover_assets_by_bbox(
            &cfg.api_url,
            &cfg.collection,
            &cfg.asset_role,
            cfg.max_items,
            cfg.max_total_items,
            search_bbox,
            cfg.datetime.as_deref(),
        )
        .await
        {
            Ok(a) => a,
            Err(e) => {
                tracing::warn!(error = %e, z, x, y, "STAC bbox search failed; returning empty tile");
                return Ok(None);
            }
        };

        if assets.is_empty() {
            tracing::debug!(
                z,
                x,
                y,
                datetime = cfg.datetime.as_deref().unwrap_or("-"),
                "no stac assets for tile (void — expected where no item covers this bbox/datetime)"
            );
            return Ok(None);
        }

        // Defensive invariant: one candidate per distinct footprint before the
        // cap. A no-op when `datetime` is pinned and the startup probe passed
        // (the /search already returns one item per place); load-bearing only
        // for footprints the probe could not see (outside `stac_bbox`) or
        // providers that republish overlapping items after startup.
        let candidates = dedupe_by_footprint(&assets);
        if candidates.len() < assets.len() {
            tracing::debug!(
                z,
                x,
                y,
                before = assets.len(),
                after = candidates.len(),
                "footprint dedupe collapsed duplicates (footprint outside the probed \
                 bbox, or provider republishing?)"
            );
        }

        // Fan-out cap: bound how many assets a single tile opens and renders.
        // Each open COG handle is charged a flat 16 MiB against the dataset
        // budget, and a low-zoom tile's bbox can match dozens of items (a z6
        // io-lulc tile matches 32: 4 supercells x 8 years). Opening them all
        // saturates the budget, every further open is refused, and the tile
        // renders blank — which reads as "the server went down". Capping the
        // mosaic keeps the live handle count bounded without enlarging the
        // cache. Assets are ranked most-relevant-first before truncating.
        if cfg.mosaic_max_assets > 0 && candidates.len() > cfg.mosaic_max_assets {
            // Rank against the PADDED bbox: a contributor whose declared
            // footprint falls just short of the tile edge has zero intersection
            // with the true bbox, so ranking on the true bbox would discard the
            // exact neighbour the padding went to fetch. Rendering still uses
            // the true `bbox` below.
            let capped = rank_assets_for_tile(&candidates, search_bbox, cfg.mosaic_max_assets);
            tracing::debug!(
                z,
                x,
                y,
                candidates = candidates.len(),
                kept = capped.len(),
                cap = cfg.mosaic_max_assets,
                "mosaic fan-out capped"
            );
            if capped.len() == 1 {
                return render_single_asset(&capped[0], &cfg.template, z, x, y).await;
            }
            return composite_mosaic(&capped, &cfg.template, z, x, y).await;
        }

        if candidates.len() == 1 {
            return render_single_asset(&candidates[0], &cfg.template, z, x, y).await;
        }

        composite_mosaic(&candidates, &cfg.template, z, x, y).await
    }
}

/// Padding applied to the tile bbox before the upstream `/search`, in degrees.
///
/// Provider item bboxes are DECLARED envelopes and under-report the pixels a
/// COG actually contains at supercell boundaries. Measured on
/// `io-10m-annual-lulc` at the 48°N UTM latitude-band boundary (2026-11-12):
///
///   - `33T-2024` declares its north edge at lat 47.98783, but its pixels
///     reach 48.00009 (raw COG scan, colormap, nodata transparent);
///   - `33U-2024` declares its south edge at 47.96096, but its pixels only
///     start at 47.99980.
///
/// A tile spanning 47.9899..48.0046 therefore matches `33U` alone, because
/// `33T`'s declared bbox stops 0.002° short of the tile edge and bbox
/// intersection drops it. The strip 47.9899..48.000 that `33T` really covers
/// renders transparent: a full-width horizontal band that WIDENS with zoom,
/// since the same ~0.01° sliver maps to more pixels at every level.
///
/// Only the search bbox is padded — ranking and rendering still use the true
/// tile bbox, so this can pull in extra candidates but can never enlarge the
/// rendered area (a contributor with no real pixels there stays transparent).
const SEARCH_BBOX_PAD_DEG: f64 = 0.02;

/// Expand a search bbox by [`SEARCH_BBOX_PAD_DEG`], clamped to valid WGS-84.
#[must_use]
fn pad_search_bbox(bbox: [f64; 4]) -> [f64; 4] {
    [
        (bbox[0] - SEARCH_BBOX_PAD_DEG).max(-180.0),
        (bbox[1] - SEARCH_BBOX_PAD_DEG).max(-90.0),
        (bbox[2] + SEARCH_BBOX_PAD_DEG).min(180.0),
        (bbox[3] + SEARCH_BBOX_PAD_DEG).min(90.0),
    ]
}

/// Discover COG assets from a STAC API catalog.
///
/// Sends a POST search request to the STAC API and extracts COG assets
/// from the returned item collection.
///
/// # Errors
///
/// Returns [`TileServerError::StacError`] if the HTTP request fails,
/// the response status is non-2xx, or the response JSON is malformed.
pub async fn discover_assets(
    api_url: &str,
    collection: &str,
    asset_role: &str,
    max_items: usize,
    bbox: Option<[f64; 4]>,
    datetime: Option<&str>,
) -> Result<Vec<StacAsset>> {
    let mut search_body = serde_json::json!({
        "collections": [collection],
        "limit": max_items
    });
    if let Some(b) = bbox {
        search_body["bbox"] = serde_json::json!(b);
    }
    if let Some(dt) = datetime {
        search_body["datetime"] = serde_json::json!(dt);
    }
    search_assets(api_url, &search_body, asset_role).await
}

/// POST `body` to the API's `/search` and pick each item's COG asset.
async fn search_assets(
    api_url: &str,
    body: &serde_json::Value,
    asset_role: &str,
) -> Result<Vec<StacAsset>> {
    let client = reqwest::Client::builder()
        .user_agent("tileserver-rs/stac")
        .build()
        .map_err(|e| TileServerError::StacError(format!("failed to create HTTP client: {e}")))?;
    let response = client
        .post(build_search_url(api_url))
        .json(body)
        .send()
        .await
        .map_err(|e| TileServerError::StacError(format!("stac api search failed: {e}")))?;
    if !response.status().is_success() {
        return Err(TileServerError::StacError(format!(
            "stac api returned status {}",
            response.status()
        )));
    }
    let body: serde_json::Value = response
        .json()
        .await
        .map_err(|e| TileServerError::StacError(format!("failed to parse stac response: {e}")))?;
    extract_assets_from_item_collection(&body, asset_role)
}

/// Build the STAC API search endpoint URL from a base API URL.
#[must_use]
pub fn build_search_url(api_url: &str) -> String {
    let base = api_url.trim_end_matches('/');
    format!("{base}/search")
}

/// Extract COG assets from a STAC item collection JSON response.
///
/// Deserialises the body as a [`stac::ItemCollection`] (community-maintained
/// spec types from the `stac` crate), then walks each [`stac::Item`] and
/// picks the best COG [`stac::Asset`] — first by matching `asset_role`,
/// falling back to the first asset whose `type` is a COG/GeoTIFF MIME type.
///
/// The crate deserialiser is intentionally lenient (unknown top-level
/// keys land in `additional_fields`), so we gate on the presence of at
/// least one of the STAC discriminators (`type: "FeatureCollection"` or
/// a `features` array) before accepting the payload. This protects
/// against configuration errors where a non-STAC endpoint silently
/// deserialises as an empty catalogue.
///
/// # Errors
///
/// Returns [`TileServerError::StacError`] if the body fails either the
/// STAC-shape check or [`stac::ItemCollection`] deserialisation.
pub fn extract_assets_from_item_collection(
    body: &serde_json::Value,
    asset_role: &str,
) -> Result<Vec<StacAsset>> {
    let looks_like_feature_collection = body.get("type").and_then(|v| v.as_str())
        == Some("FeatureCollection")
        || body.get("features").is_some();
    if !looks_like_feature_collection {
        return Err(TileServerError::StacError(
            "stac response is missing both 'type: FeatureCollection' and 'features'".to_string(),
        ));
    }

    let collection: stac::ItemCollection = serde_json::from_value(body.clone()).map_err(|e| {
        TileServerError::StacError(format!("stac response is not a valid ItemCollection: {e}"))
    })?;

    let assets = collection
        .items
        .iter()
        .filter_map(|item| extract_cog_asset_from_item(item, asset_role))
        .collect();

    Ok(assets)
}

/// Extract a single COG asset from a typed [`stac::Item`], first by
/// `asset_role`, then by COG/GeoTIFF MIME type.
///
/// Populates priority metadata (`datetime`, `cloud_cover`) from the
/// item's `properties` map when the corresponding STAC fields are
/// present.  Missing fields are preserved as `None` so mosaic methods
/// that depend on them can degrade gracefully (e.g.
/// `lowest_cloud_cover` treats `None` as worst cloud cover).
/// Canonicalise an S3 asset href to a single host form.
///
/// The same object is frequently reachable under two equivalent S3 URL
/// shapes: the *virtual-hosted* form
/// (`https://<bucket>.s3.<region>.amazonaws.com/<key>`) and the *path-style*
/// form (`https://s3.<region>.amazonaws.com/<bucket>/<key>`). A STAC API may
/// return either form for the same asset, and the same COG can appear under
/// both across a catalogue.
///
/// Downstream the href is used as a cache key (dataset cache, tile cache), so
/// two spellings of one object become two cache entries: double the open
/// handles for one COG, and no reuse between them. Canonicalising the href the
/// moment it enters a [`StacAsset`] guarantees the same COG always maps to the
/// same key, on every tile, in every viewport, across sessions.
///
/// The rewrite is deterministic and targeted: only path-style S3 HTTPS URLs
/// whose host is exactly `s3[.<region>].amazonaws.com` are converted to the
/// virtual-hosted form. Every other URL — including virtual-hosted S3 URLs and
/// non-S3 hosts — is returned unchanged, so this is a no-op for catalogues
/// that already use one consistent form.
#[must_use]
pub fn canonicalize_asset_href(href: &str) -> String {
    let Some(rest) = href.strip_prefix("https://") else {
        return href.to_string();
    };
    let Some((host, path)) = rest.split_once('/') else {
        return href.to_string();
    };
    // Only `s3.amazonaws.com` / `s3.<region>.amazonaws.com` are path-style hosts.
    let is_path_style_s3 =
        host == "s3.amazonaws.com" || (host.starts_with("s3.") && host.ends_with(".amazonaws.com"));
    if !is_path_style_s3 {
        return href.to_string();
    }
    // Split the first path segment (the bucket) from the object key. An empty
    // bucket or key means the URL is not a well-formed path-style S3 URL, so
    // leave it untouched rather than mangling it.
    let Some((bucket, key)) = path.split_once('/') else {
        return href.to_string();
    };
    if bucket.is_empty() || key.is_empty() {
        return href.to_string();
    }
    // `s3.<region>.amazonaws.com` -> `<bucket>.s3.<region>.amazonaws.com`.
    // For the region-less `s3.amazonaws.com`, keep it region-less:
    // `<bucket>.s3.amazonaws.com`.
    let suffix = host.strip_prefix("s3.").unwrap_or(host);
    format!("https://{bucket}.s3.{suffix}/{key}")
}

#[must_use]
pub fn extract_cog_asset_from_item(item: &stac::Item, asset_role: &str) -> Option<StacAsset> {
    let bbox = item.bbox.as_ref().map(bbox_to_2d)?;

    let (asset_key, asset) = find_asset_by_role(item.assets.iter(), asset_role)
        .or_else(|| find_asset_by_cog_mime(item.assets.iter()))?;

    Some(StacAsset {
        id: item.id.clone(),
        href: canonicalize_asset_href(&asset.href),
        bbox,
        title: asset.title.clone().unwrap_or_else(|| {
            if item.id.is_empty() {
                asset_key.clone()
            } else {
                item.id.clone()
            }
        }),
        datetime: extract_datetime(item),
        cloud_cover: extract_cloud_cover(item),
    })
}

fn extract_datetime(item: &stac::Item) -> Option<String> {
    item.properties
        .datetime
        .map(|dt| dt.to_rfc3339())
        .or_else(|| {
            item.properties
                .additional_fields
                .get("datetime")
                .and_then(|v| v.as_str())
                .map(str::to_owned)
        })
}

fn extract_cloud_cover(item: &stac::Item) -> Option<f64> {
    item.properties
        .additional_fields
        .get("eo:cloud_cover")
        .and_then(serde_json::Value::as_f64)
}

fn find_asset_by_role<'a, I>(assets: I, role: &str) -> Option<(&'a String, &'a stac::Asset)>
where
    I: IntoIterator<Item = (&'a String, &'a stac::Asset)> + Clone,
{
    assets
        .clone()
        .into_iter()
        .find(|(_, a)| a.roles.iter().any(|r| r == role))
        .or_else(|| assets.into_iter().find(|(k, _)| k.as_str() == role))
}

fn find_asset_by_cog_mime<'a, I>(assets: I) -> Option<(&'a String, &'a stac::Asset)>
where
    I: IntoIterator<Item = (&'a String, &'a stac::Asset)>,
{
    assets
        .into_iter()
        .find(|(_, a)| a.r#type.as_deref().is_some_and(is_cog_mime_type))
}

/// Convert a [`stac::Bbox`] to the 2D WGS-84 footprint `[west, south, east, north]`.
///
/// Per STAC spec §7.9.3 a bbox is either 4 or 6 numbers; the 6-element
/// form is `[west, south, min_elev, east, north, max_elev]` and indices
/// 0, 1, 3, 4 carry the 2D footprint. `stac::Bbox` encodes this as a
/// two-variant enum, so we access corners via its accessors instead of
/// index arithmetic (which previously caused a 3D-bbox truncation bug
/// where `bbox[2]` was mistakenly treated as `east`).
fn bbox_to_2d(bbox: &stac::Bbox) -> [f64; 4] {
    [bbox.xmin(), bbox.ymin(), bbox.xmax(), bbox.ymax()]
}

/// Compute the merged bounding box across all assets.
#[must_use]
pub fn compute_merged_bounds(assets: &[StacAsset]) -> Option<[f64; 4]> {
    if assets.is_empty() {
        return None;
    }

    let mut merged = assets[0].bbox;
    for asset in &assets[1..] {
        merged[0] = merged[0].min(asset.bbox[0]);
        merged[1] = merged[1].min(asset.bbox[1]);
        merged[2] = merged[2].max(asset.bbox[2]);
        merged[3] = merged[3].max(asset.bbox[3]);
    }

    Some(merged)
}

/// Select up to `max` assets for a tile, most-relevant-first.
///
/// Used by the mosaic fan-out cap to keep a low-zoom tile's live COG handles
/// bounded (see [`SourceConfig::mosaic_max_assets`]). Ranking is deliberately
/// simple and local — no extra network calls:
///
/// 1. Drop assets whose footprint does not intersect the tile at all (a STAC
///    bbox search can return an item whose *declared* bbox only grazes the
///    tile).
/// 2. Sort by the area of the asset's intersection with the tile, descending:
///    the contributors that cover most of the tile win, so the composite is
///    as complete as it can be within the cap.
/// 3. Break ties by the input order (which already reflects the collection's
///    own ranking / pixel-selection priority), so a deterministic choice is
///    made and the highest-priority contributor is preferred.
///
/// If no asset intersects (which should not happen for a bbox-matched result
/// set), fall back to the first `max` assets in input order so a tile is never
/// rendered empty purely because of this filter.
#[must_use]
fn rank_assets_for_tile(assets: &[StacAsset], tile_bbox: [f64; 4], max: usize) -> Vec<StacAsset> {
    let mut scored: Vec<(f64, usize, &StacAsset)> = assets
        .iter()
        .enumerate()
        .map(|(i, a)| (bbox_intersection_area(a.bbox, tile_bbox), i, a))
        .filter(|(area, _, _)| *area > 0.0)
        .collect();

    if scored.is_empty() {
        return assets.iter().take(max).cloned().collect();
    }

    // Sort by area desc, then by original index asc (stable priority order).
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });

    scored
        .into_iter()
        .take(max)
        .map(|(_, _, a)| a.clone())
        .collect()
}

/// Area of the intersection of two `[west, south, east, north]` boxes.
///
/// Returns `0.0` when the boxes do not overlap. Longitude spans are treated
/// naively (no antimeridian wrapping) — adequate for ranking contributors
/// within a single tile, which never straddles ±180° in the demo.
#[must_use]
fn bbox_intersection_area(a: [f64; 4], b: [f64; 4]) -> f64 {
    let west = a[0].max(b[0]);
    let south = a[1].max(b[1]);
    let east = a[2].min(b[2]);
    let north = a[3].min(b[3]);
    let w = (east - west).max(0.0);
    let h = (north - south).max(0.0);
    w * h
}

/// Returns `true` if the MIME type indicates a COG or GeoTIFF file.
#[must_use]
pub fn is_cog_mime_type(mime: &str) -> bool {
    mime == COG_MIME_TYPE || mime.starts_with(GEOTIFF_MIME_TYPE)
}

/// Returns `true` if the URL uses an HTTP(S) scheme (likely a STAC API endpoint).
#[must_use]
pub fn is_stac_api_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

/// Convert an XYZ tile to its WGS-84 bounding box `[west, south, east, north]`.
///
/// Uses the standard Web Mercator tile→lonlat conversion. The result is the
/// geographic extent covered by a single tile, suitable for STAC bbox search
/// which expects WGS-84.
#[must_use]
pub fn tile_to_wgs84_bbox(z: u8, x: u32, y: u32) -> [f64; 4] {
    let n = 2f64.powi(i32::from(z));
    let lon_west = f64::from(x) / n * 360.0 - 180.0;
    let lon_east = f64::from(x + 1) / n * 360.0 - 180.0;
    let lat_north = (std::f64::consts::PI * (1.0 - 2.0 * f64::from(y) / n))
        .sinh()
        .atan()
        .to_degrees();
    let lat_south = (std::f64::consts::PI * (1.0 - 2.0 * f64::from(y + 1) / n))
        .sinh()
        .atan()
        .to_degrees();
    [lon_west, lat_south, lon_east, lat_north]
}

/// Phase 2: search the STAC API for items intersecting a bbox.
///
/// Same wire format as [`discover_assets`] but injects `bbox` and paginates
/// the result set.
///
/// # Why pagination matters
///
/// A STAC `/search` response is a **single page**: the API returns at most
/// `limit` items plus a `links[rel="next"]` entry carrying a `token` that
/// must be POSTed back to fetch the following page. Dense spatial-grid
/// collections (e.g. many small per-tile COGs) routinely match far more
/// items than one page holds — a low-zoom tile can intersect hundreds of
/// them. Fetching only the first page renders a sparse scatter of footprints
/// with transparent gaps that grow as the tile covers more items.
///
/// This function therefore follows `next` links until either the collection
/// is exhausted for this bbox or `max_total_items` is reached, whichever
/// comes first. `max_items` is the **page size** (each request's `limit`);
/// `max_total_items` bounds the total fetched so a single tile cannot spawn
/// an unbounded number of remote COG opens.
///
/// # Errors
///
/// Returns [`TileServerError::StacError`] on HTTP or JSON failure.
/// Number of attempts for the first page of a bbox search (1 initial try +
/// 2 retries). Kept small: a tile request is user-facing, so we bound the
/// added latency rather than retry indefinitely.
const STAC_SEARCH_MAX_ATTEMPTS: u32 = 3;

/// Base backoff for the first-page retry, doubled per attempt (100 ms,
/// 200 ms, …). Small enough to stay well inside the tile timeout, large
/// enough to ride out a transient connection hiccup.
const STAC_SEARCH_BACKOFF_MS: u64 = 100;

/// Send the first page of a STAC `/search`, retrying transient failures with
/// bounded exponential backoff.
///
/// Retries connection-level errors (no HTTP response) and retryable statuses
/// (408, 429, 5xx). A non-retryable status (e.g. 4xx other than 408/429) is
/// returned as-is so the caller's existing error handling applies. Exhausting
/// the attempts returns the last error.
async fn send_first_page_with_retry(
    client: &reqwest::Client,
    url: &str,
    body: &serde_json::Value,
) -> Result<reqwest::Response> {
    let mut attempt: u32 = 0;
    loop {
        attempt += 1;
        match client.post(url).json(body).send().await {
            Ok(resp) => {
                let retryable = retryable_status(resp.status());
                if !retryable || attempt >= STAC_SEARCH_MAX_ATTEMPTS {
                    return Ok(resp);
                }
                tracing::warn!(
                    attempt,
                    max = STAC_SEARCH_MAX_ATTEMPTS,
                    status = %resp.status(),
                    "stac bbox search first page returned a retryable status; backing off"
                );
            }
            Err(e) => {
                if attempt >= STAC_SEARCH_MAX_ATTEMPTS {
                    return Err(TileServerError::StacError(format!(
                        "stac bbox search failed after {attempt} attempts: {e}"
                    )));
                }
                tracing::warn!(
                    attempt,
                    max = STAC_SEARCH_MAX_ATTEMPTS,
                    error = %e,
                    "stac bbox search first page failed; backing off"
                );
            }
        }
        let base = STAC_SEARCH_BACKOFF_MS.saturating_mul(1u64 << (attempt - 1).min(5));
        // Jitter the backoff so a burst of concurrent callers does not retry in
        // lockstep. Observed against the demo's upstream: five viewport tiles
        // retried within 12 ms of each other, which re-triggers the same
        // refusal. Spreading them desynchronises the retry wave.
        let jitter = pseudo_jitter(base);
        tokio::time::sleep(std::time::Duration::from_millis(base + jitter)).await;
    }
}

/// Deterministic-but-spread jitter in `[0, upper/2]` for a backoff of `upper`.
///
/// Derived from the current time so concurrent callers pick different values
/// without pulling in a random-number dependency: the low bits of a nanosecond
/// clock differ across calls made in different tasks.
fn pseudo_jitter(upper: u64) -> u64 {
    if upper == 0 {
        return 0;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    nanos % (upper / 2 + 1)
}

/// True for HTTP statuses worth retrying on a fresh bbox search.
fn retryable_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
        || status.is_server_error()
}

/// Grid when rounding a tile bbox before using it as a coalescing key.
///
/// Adjacent tiles in one viewport map to slightly different WGS-84 bboxes; the
/// STAC search is a bbox query, so near-identical boxes return the same items.
/// Snapping to a coarse grid lets them share one upstream call. 0.05° is small
/// relative to a z10 tile (~0.35° wide) yet coarse enough to merge a cluster,
/// and it far exceeds the sub-metre differences between neighbouring tiles.
const STAC_BBOX_KEY_GRID: f64 = 0.05;

/// Build the coalescing key for a bbox search.
///
/// Includes every parameter that affects the upstream result (api, collection,
/// asset role, and both caps) plus the grid-snapped bbox, so two calls share a
/// key only when the search is genuinely identical.
#[must_use]
fn search_cache_key(
    api_url: &str,
    collection: &str,
    asset_role: &str,
    max_items: usize,
    max_total_items: usize,
    bbox: [f64; 4],
    datetime: Option<&str>,
) -> String {
    let snap = |v: f64| (v / STAC_BBOX_KEY_GRID).round() * STAC_BBOX_KEY_GRID;
    format!(
        "{api_url}|{collection}|{asset_role}|{max_items}|{max_total_items}|{},{},{},{}|{}",
        snap(bbox[0]),
        snap(bbox[1]),
        snap(bbox[2]),
        snap(bbox[3]),
        datetime.unwrap_or("-"),
    )
}

/// Parse the configured `datetime` into the value that goes on the wire.
///
/// Deliberately naive: this checks the **shape** and passes the value through
/// verbatim. Everything semantic — does the instant match anything, is it
/// inside the collection's temporal extent — is answered by the STAC API on
/// the startup search. There is no date arithmetic here, and deliberately so:
/// a calendar library would only second-guess an upstream that is already the
/// authority, and could reject values the API would have accepted.
///
/// Rejected locally, because no API round-trip can make these correct:
///
///   - any interval (`"a/b"`, `"../.."`, open-ended) — a span returns one item
///     per (footprint, timestep), which breaks the single-item-per-footprint
///     contract this source is validated against;
///   - anything that is not an RFC 3339 instant (`"2024"`, `"latest"`, `""`).
fn parse_datetime_instant(raw: &str) -> Result<String> {
    let value = raw.trim();
    if value.is_empty() {
        return Err(TileServerError::StacError(
            "`datetime` is empty; omit the key or give an RFC 3339 instant like \
             \"2024-01-01T00:00:00Z\""
                .to_string(),
        ));
    }
    if value.contains('/') {
        return Err(TileServerError::StacError(format!(
            "`datetime` = {value:?} is an interval; only a single RFC 3339 instant is valid \
             (an interval returns one item per footprint per timestep)"
        )));
    }
    if !looks_like_rfc3339_instant(value) {
        return Err(TileServerError::StacError(format!(
            "`datetime` = {value:?} is not an RFC 3339 instant; expected e.g. \
             \"2024-01-01T00:00:00Z\" (intervals and bare years are not accepted)"
        )));
    }
    Ok(value.to_string())
}

/// Shape check for `YYYY-MM-DDTHH:MM:SS[.fff](Z|±HH:MM)`.
///
/// No calendar validation (month 13 passes) — that is the upstream's job. This
/// only separates a plausible instant from intervals, bare years and prose.
fn looks_like_rfc3339_instant(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 20 {
        return false;
    }
    let digits = |r: std::ops::Range<usize>| {
        b.get(r)
            .is_some_and(|slice| slice.iter().all(u8::is_ascii_digit))
    };
    let date_ok = digits(0..4)
        && b[4] == b'-'
        && digits(5..7)
        && b[7] == b'-'
        && digits(8..10)
        // RFC 3339 permits a space separator; STAC APIs in the wild use `T`.
        && matches!(b[10], b'T' | b't' | b' ');
    let time_ok =
        digits(11..13) && b[13] == b':' && digits(14..16) && b[16] == b':' && digits(17..19);
    if !(date_ok && time_ok) {
        return false;
    }

    let mut i = 19;
    if b.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false; // lone `.` with no fraction digits
        }
    }

    match b.get(i) {
        Some(b'Z' | b'z') => i + 1 == b.len(),
        Some(b'+' | b'-') => {
            let offset = &b[i + 1..];
            offset.len() == 5
                && offset[..2].iter().all(u8::is_ascii_digit)
                && offset[2] == b':'
                && offset[3..].iter().all(u8::is_ascii_digit)
        }
        _ => false,
    }
}

/// Grouping key for a footprint: `NaN`-safe, `Eq`/`Hash`-friendly, and
/// byte-identical between this startup check and `dedupe_by_footprint`.
fn footprint_key(bbox: [f64; 4]) -> [u64; 4] {
    bbox.map(f64::to_bits)
}

/// Collapse assets that describe the same footprint into one candidate.
///
/// Grouping is by exact bbox equality (via [`footprint_key`], the same key the
/// startup probe uses): republished timesteps carry byte-identical bboxes, and
/// exact equality keeps grouping transitive — the dedupe is idempotent by
/// construction. A tolerance (`|a-b| <= eps`) is deliberately not used: it is
/// not transitive, so a second pass could still merge, and over-collapsing
/// distinct cells produces permanent holes.
///
/// The survivor is the FIRST occurrence in input order: deterministic,
/// preserves the upstream ranking that `pixel_selection = "first"` renders
/// topmost, and with a pinned datetime there is at most one item per footprint
/// in practice anyway. Render-time reordering (`order_assets_for_method`,
/// `lowest_cloud_cover`) is unaffected.
///
/// This is a **selection filter**: it returns a subsequence of its input where
/// at most one candidate survives per distinct footprint. Nothing is merged,
/// resampled or invented, so `|out| <= |in|` always.
#[must_use]
fn dedupe_by_footprint(assets: &[StacAsset]) -> Vec<StacAsset> {
    let mut seen: Vec<[u64; 4]> = Vec::new();
    let mut out: Vec<StacAsset> = Vec::new();
    for asset in assets {
        let key = footprint_key(asset.bbox);
        if !seen.contains(&key) {
            seen.push(key);
            out.push(asset.clone());
        }
    }
    out
}

/// Validate the global STAC contract: **one item per footprint**.
///
/// Multiple items sharing a footprint is what a time-series collection looks
/// like (one item per timestep per place). Rendering it unpinned means serving
/// an arbitrary subset of timesteps — bounded by `mosaic_max_assets`, so one
/// place can starve its neighbours (the classic gap: a whole tile edge missing
/// because one footprint's history filled the asset cap). That is not a
/// recoverable runtime condition; it is a configuration error, and the fix is
/// to pin the source with `datetime`.
///
/// This check is global to the STAC source type: it runs for every source at
/// construction, pinned or not.
fn validate_single_item_per_footprint(
    assets: &[StacAsset],
    collection: &str,
    datetime: Option<&str>,
) -> Result<()> {
    let mut counts: Vec<([u64; 4], usize)> = Vec::with_capacity(assets.len());
    for asset in assets {
        let key = footprint_key(asset.bbox);
        match counts.iter_mut().find(|(seen, _)| *seen == key) {
            Some((_, n)) => *n += 1,
            None => counts.push((key, 1)),
        }
    }

    let Some((key, n)) = counts.iter().find(|(_, n)| *n > 1) else {
        return Ok(());
    };
    let bbox = key.map(f64::from_bits);
    let hint = match datetime {
        Some(dt) => format!(
            "the provider appears to publish overlapping items for one instant \
             (collection '{collection}', datetime={dt})"
        ),
        None => format!(
            "multiple items per footprint hint at a time-series collection \
             (collection '{collection}'): set `datetime` to an instant to pin it"
        ),
    };
    Err(TileServerError::StacError(format!(
        "query returns {n} items for one footprint {bbox:?}; a STAC source must return \
         exactly one item per footprint — {hint}"
    )))
}

/// Discover COG assets for a bbox, coalescing identical searches.
///
/// This is the entry point used by the dynamic per-tile path. It routes the
/// underlying [`search_assets_by_bbox`] through the process-global
/// [`search_cache`], collapsing a viewport's burst of same-area searches into a
/// single upstream request (see that module for why).
///
/// # Errors
///
/// Propagates [`TileServerError::StacError`] from the upstream search.
pub async fn discover_assets_by_bbox(
    api_url: &str,
    collection: &str,
    asset_role: &str,
    max_items: usize,
    max_total_items: usize,
    bbox: [f64; 4],
    datetime: Option<&str>,
) -> Result<Vec<StacAsset>> {
    let key = search_cache_key(
        api_url,
        collection,
        asset_role,
        max_items,
        max_total_items,
        bbox,
        datetime,
    );
    super::search_cache::global()
        .get_or_search(key, || {
            search_assets_by_bbox(
                api_url,
                collection,
                asset_role,
                max_items,
                max_total_items,
                bbox,
                datetime,
            )
        })
        .await
}

/// Run the bbox search against the upstream API (uncoalesced).
///
/// Paginates `/search` across `links[rel=next]`, applying the retry policy to
/// the first page. Callers should go through [`discover_assets_by_bbox`] so
/// concurrent identical searches are coalesced.
///
/// # Errors
///
/// Returns [`TileServerError::StacError`] if the HTTP request fails, the first
/// page returns a non-2xx status, or the response JSON is malformed.
async fn search_assets_by_bbox(
    api_url: &str,
    collection: &str,
    asset_role: &str,
    max_items: usize,
    max_total_items: usize,
    bbox: [f64; 4],
    datetime: Option<&str>,
) -> Result<Vec<StacAsset>> {
    let search_url = build_search_url(api_url);
    let client = reqwest::Client::builder()
        .user_agent("tileserver-rs/stac")
        .build()
        .map_err(|e| TileServerError::StacError(format!("failed to create HTTP client: {e}")))?;

    // Page size: at least 1, never more than the total cap.
    let page_size = max_items.max(1).min(max_total_items.max(1));

    let mut assets: Vec<StacAsset> = Vec::new();
    // `None` = first request (no token); `Some(token)` = follow `next`.
    let mut next_token: Option<String> = None;
    let mut pages = 0usize;

    loop {
        let mut search_body = serde_json::json!({
            "collections": [collection],
            "bbox": bbox,
            "limit": page_size
        });
        if let Some(dt) = datetime {
            search_body["datetime"] = serde_json::json!(dt);
        }
        if let Some(token) = &next_token {
            search_body["token"] = serde_json::Value::String(token.clone());
        }

        // Retry the FIRST page against transient upstream failures (connection
        // resets / 5xx / 429) with bounded exponential backoff. The demo's
        // white seams traced to `/search` connection-level failures on a fresh
        // bbox — one blip used to blank the tile outright. Later pages do not
        // retry: a partial result set is already usable, so we break instead
        // (below) to avoid multiplying latency across many pages.
        let response = if pages == 0 {
            send_first_page_with_retry(&client, &search_url, &search_body).await?
        } else {
            client
                .post(&search_url)
                .json(&search_body)
                .send()
                .await
                .map_err(|e| TileServerError::StacError(format!("stac bbox search failed: {e}")))?
        };

        if !response.status().is_success() {
            // A failure on the FIRST page is fatal; a failure mid-pagination
            // keeps what we already have rather than blanking the tile.
            if pages == 0 {
                return Err(TileServerError::StacError(format!(
                    "stac api returned status {}",
                    response.status()
                )));
            }
            tracing::warn!(
                status = %response.status(),
                pages,
                "stac pagination stopped early; using partial result set"
            );
            break;
        }

        let body: serde_json::Value = response.json().await.map_err(|e| {
            TileServerError::StacError(format!("failed to parse stac response: {e}"))
        })?;

        let page_assets = extract_assets_from_item_collection(&body, asset_role)?;
        let page_len = page_assets.len();
        assets.extend(page_assets);
        pages += 1;

        // Stop when the total cap is reached.
        if assets.len() >= max_total_items {
            assets.truncate(max_total_items);
            break;
        }
        // A short page means the collection is exhausted for this bbox.
        if page_len < page_size {
            break;
        }

        next_token = next_page_token(&body);
        if next_token.is_none() {
            break;
        }
    }

    Ok(assets)
}

/// Extract the pagination token from a STAC `/search` response.
///
/// STAC APIs signal more results with a `links` entry whose `rel` is `next`.
/// Two shapes are in the wild:
/// - a `token` in the link's `body` (POST-based paging — the openEO/VITO API),
/// - a `token` query parameter on the link's `href` (GET-based paging).
///
/// Returns `None` when there is no `next` link or no token can be recovered.
#[must_use]
fn next_page_token(body: &serde_json::Value) -> Option<String> {
    let links = body.get("links")?.as_array()?;
    let next = links
        .iter()
        .find(|l| l.get("rel").and_then(|r| r.as_str()) == Some("next"))?;

    // Shape 1: token in the link body (POST paging).
    if let Some(token) = next
        .get("body")
        .and_then(|b| b.get("token"))
        .and_then(|t| t.as_str())
    {
        return Some(token.to_string());
    }

    // Shape 2: token as a query parameter on the href (GET paging).
    let href = next.get("href").and_then(|h| h.as_str())?;
    let query = href.split_once('?')?.1;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "token"
        {
            return Some(v.to_string());
        }
    }
    None
}

// `to_gdal_cog_path` lives in the non-feature-gated `sources` module so that
// `cog.rs`/`dem.rs` (behind `raster`) can use it without requiring `stac`.
// Re-exported here for backward-compatible `stac::to_gdal_cog_path` paths.
pub use super::to_gdal_cog_path;

/// Source option that lets a remote STAC catalog point at local or
/// GDAL-virtual (`/vsi…`) asset paths. Off by default.
pub const ALLOW_LOCAL_HREFS_OPTION: &str = "allow_local_hrefs";

/// Whether `href` from a STAC response may reach GDAL.
///
/// `http(s)://` hrefs are always allowed. Anything else (a local path,
/// `file:`, `/vsi…`, `s3://`) is allowed only when the catalog itself is a
/// local file the operator controls, or when the source sets
/// `options.allow_local_hrefs = "true"`. A remote catalog therefore cannot
/// make the server open its own files or GDAL virtual filesystems.
#[must_use]
pub fn asset_href_allowed(template: &SourceConfig, href: &str) -> bool {
    let is_http = |s: &str| {
        let lower = s.trim_start().to_ascii_lowercase();
        lower.starts_with("https://") || lower.starts_with("http://")
    };
    if is_http(href) {
        return true;
    }
    let opted_in = template
        .options
        .as_ref()
        .and_then(|o| o.get(ALLOW_LOCAL_HREFS_OPTION))
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    !is_http(&template.path) || opted_in
}

/// A COG source config for one STAC asset, styled like the catalog
/// (`template`: colormap, resampling, zoom range, DEM options).
fn asset_cog_config(template: &SourceConfig, href: &str) -> SourceConfig {
    SourceConfig {
        id: template.id.clone(),
        source_type: crate::config::SourceType::Cog,
        path: to_gdal_cog_path(href),
        name: template.name.clone(),
        attribution: template.attribution.clone(),
        description: template.description.clone(),
        resampling: template.resampling,
        layer_name: None,
        geometry_column: None,
        query: None,
        minzoom: template.minzoom,
        maxzoom: template.maxzoom,
        serve_as: None,
        #[cfg(feature = "raster")]
        colormap: template.colormap.clone(),
        options: None,
        collection: None,
        asset_role: template.asset_role.clone(),
        dynamic: false,
        max_items: template.max_items,
        max_total_items: template.max_total_items,
        mosaic_max_assets: template.mosaic_max_assets,
        stac_bbox: template.stac_bbox,
        datetime: None,
        pixel_selection: template.pixel_selection,
        tile_path_template: None,
        tms: false,
        #[cfg(feature = "dem")]
        input_source: None,
        #[cfg(feature = "dem")]
        dem_encoding: template.dem_encoding,
        #[cfg(feature = "dem")]
        dem_scale: template.dem_scale,
        #[cfg(feature = "dem")]
        dem_offset: template.dem_offset,
        #[cfg(feature = "dem")]
        dem_band: template.dem_band,
        #[cfg(feature = "dem")]
        dem_nodata_color: template.dem_nodata_color,
        filter: None,
    }
}

/// The static-mode source: the catalog's first asset as a COG. A failure is
/// logged and leaves the source without tiles.
async fn first_asset_source(config: &SourceConfig, href: &str) -> Option<Arc<CogSource>> {
    if !asset_href_allowed(config, href) {
        tracing::warn!(source = %config.id, "skipping STAC asset with a non-http href from a remote catalog");
        return None;
    }
    match CogSource::from_file(&asset_cog_config(config, href)).await {
        Ok(source) => Some(Arc::new(source)),
        Err(e) => {
            tracing::warn!("failed to create CogSource for first STAC asset {href}: {e}");
            None
        }
    }
}

/// Phase 2 single-asset rendering: construct a one-shot [`CogSource`]
/// pointed at `asset.href`, render the tile, and drop the source.
///
/// The `template` SourceConfig provides shared config (colormap, resampling,
/// etc.) so per-tile renders match the catalog-wide style.
async fn render_single_asset(
    asset: &StacAsset,
    template: &SourceConfig,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Option<TileData>> {
    if !asset_href_allowed(template, &asset.href) {
        tracing::warn!(source = %template.id, item = %asset.id, "skipping STAC asset with a non-http href from a remote catalog");
        return Ok(None);
    }
    let cfg = asset_cog_config(template, &asset.href);

    match CogSource::from_file(&cfg).await {
        Ok(src) => {
            let tile = src.get_tile(z, x, y).await?;
            // Same blank-tile guard as the mosaic path: a fully-transparent
            // render must not be cached as a real tile (see the note in
            // `composite_mosaic`). Dropping it lets the next request retry.
            if let Some(ref t) = tile
                && is_blank_png(&t.data)
            {
                tracing::debug!(
                    asset_id = %asset.id,
                    "single-asset render produced a fully-transparent tile; treating as no-tile"
                );
                return Ok(None);
            }
            Ok(tile)
        }
        Err(e) => {
            tracing::warn!(
                asset_id = %asset.id,
                href = %asset.href,
                error = %e,
                "failed to load STAC asset for single-tile render"
            );
            Ok(None)
        }
    }
}

/// True when an encoded PNG is fully transparent (every pixel alpha == 0).
///
/// Used to keep blank STAC renders out of the tile cache. A decode failure
/// is treated as *not* blank (the tile is passed through) so the guard never
/// silently swallows a real tile.
fn is_blank_png(data: &[u8]) -> bool {
    match image::load_from_memory(data) {
        Ok(img) => {
            let rgba = img.into_rgba8();
            rgba.pixels().all(|p| p[3] == 0)
        }
        Err(_) => false,
    }
}

/// Phase 3 mosaic: composite multiple COG renders into a single tile.
///
/// Priority semantics: the **first** asset returned by STAC is the
/// highest-priority contributor and must appear on top of the final
/// image (STAC `/search` results are typically ranked newest-first /
/// best-cloud-cover-first, and consumers expect to see those pixels).
///
/// Strategy:
/// 1. Render all candidates **concurrently** via [`futures::future::join_all`].
///    Each asset's fetch+render runs as an independent future, so a
///    5-asset mosaic on cold-cache tiles completes in roughly the
///    slowest asset's latency instead of the sum of all of them.
/// 2. Preserve input order in the result set: `join_all` returns results
///    in the same order as inputs, so index `i` in the output maps back
///    to `assets[i]`'s render outcome.
/// 3. Start from the **lowest-priority** asset (the last one that
///    produced a usable layer) as the canvas.
/// 4. Overlay each higher-priority asset on top using straight-alpha
///    [`image::imageops::overlay`] so the top-priority asset's opaque
///    pixels win where it has coverage and lower-priority pixels fill
///    in the transparent gaps.
/// 5. Skip assets that fail to render or decode; a single bad COG does
///    not blank the tile.
///
/// # Errors
///
/// Returns [`TileServerError::StacError`] when the PNG re-encode fails
/// or when an inner `render_single_asset` bubbles an error up.  Per-
/// asset decode failures are *not* propagated — they are logged and
/// the asset is dropped from the composite.
async fn composite_mosaic(
    assets: &[StacAsset],
    template: &SourceConfig,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Option<TileData>> {
    use crate::raster::mosaic;

    let ordered_assets = order_assets_for_method(assets, template.pixel_selection);

    let render_futures = ordered_assets
        .iter()
        .map(|asset| render_single_asset(asset, template, z, x, y));
    let render_results = futures::future::join_all(render_futures).await;

    let mut rendered = Vec::with_capacity(render_results.len());
    for (asset, render_result) in ordered_assets.iter().zip(render_results) {
        if let Some(tile) = render_result? {
            rendered.push((asset.id.clone(), tile.data));
        }
    }

    // Decode, composite and encode are CPU work: keep them off the runtime.
    let method = mosaic::build(template.pixel_selection);
    let png = tokio::task::spawn_blocking(move || composite_rendered(method, rendered))
        .await
        .map_err(|e| TileServerError::StacError(format!("mosaic task failed: {e}")))??;
    let Some(png) = png else {
        return Ok(None);
    };

    Ok(Some(TileData {
        data: png.into(),
        format: TileFormat::Png,
        compression: crate::sources::TileCompression::None,
    }))
}

/// Feed rendered asset tiles (priority order) into `method` and encode the
/// result as PNG. `None` when no tile decoded.
fn composite_rendered(
    mut method: Box<dyn crate::raster::mosaic::MosaicMethod>,
    rendered: Vec<(String, bytes::Bytes)>,
) -> Result<Option<Vec<u8>>> {
    for (asset_id, data) in rendered {
        let mut raster = match crate::raster::decode::from_bytes(&data) {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(asset_id = %asset_id, error = %e, "mosaic: failed to decode");
                continue;
            }
        };
        // Sub-pixel edge repair, per asset, BEFORE compositing.
        //
        // A rotated-grid COG (e.g. a UTM supercell) marks the fractional-pixel
        // coverage at its footprint edge as nodata. Two neighbours meeting at a
        // zone boundary do so on nearly the same output column with opposite
        // sub-pixel phase, so their union leaves a 1-2 px transparent slot that
        // neither fills. Restoring one pixel of each asset's edge from its own
        // opaque inward neighbour lets both contribute the sliver they really
        // cover, closing the slot at its source. Measured 2026-11-27: the slot's
        // ground width shrinks 16x with zoom while its pixel width stays ~3 px,
        // which is why this is a pixel-domain repair and not a data gap.
        let repaired = crate::raster::mosaic::dilate_masked_edges(&mut raster);
        if repaired > 0 {
            tracing::debug!(asset_id = %asset_id, pixels = repaired, "mosaic: dilated masked edge");
        }
        method.feed(raster);
        if method.is_done() {
            break;
        }
    }
    let Some(mut finalised) = method.finalize() else {
        return Ok(None);
    };
    // Post-composite safety net: seal any 1-px hole that survived the per-asset
    // pass (a slot that straddles slightly more than one column). A 1-px
    // morphological close cannot bridge anything wider, so real voids, cloud
    // gaps and coastlines are untouched.
    let sealed = crate::raster::mosaic::close_holes_1px(&mut finalised);
    if sealed > 0 {
        tracing::debug!(pixels = sealed, "mosaic: closed 1px seam holes");
    }
    // A fully-transparent composite means every contributing asset rendered
    // blank (upstream connection blips, partial coverage). Returning it as a
    // real tile would let the manager write a blank hole into the tile cache
    // for the whole TTL — the "first look at a new area poisons it" mechanism
    // behind the demo's white seams. Treat it as "no tile" instead: the client
    // keeps its old tile and the next request retries the upstream.
    if finalised.is_fully_masked() {
        tracing::debug!("mosaic composited to a fully-transparent tile; treating as no-tile");
        return Ok(None);
    }
    let png = crate::raster::encode::to_png(&finalised)
        .map_err(|e| TileServerError::StacError(format!("mosaic png encode failed: {e}")))?;
    Ok(Some(png))
}

/// Reorder assets to give the chosen [`PixelSelectionMethod`] its
/// expected priority sequence.
///
/// - `LowestCloudCover`: sort by `cloud_cover` ascending, placing
///   assets with no metadata at the end (treated as worst case so an
///   explicitly-clear asset always wins over an unlabelled one).
/// - All other methods: preserve input order (STAC's own ranking).
fn order_assets_for_method(
    assets: &[StacAsset],
    method: crate::config::PixelSelectionMethod,
) -> Vec<StacAsset> {
    use crate::config::PixelSelectionMethod;
    let mut out = assets.to_vec();
    if method == PixelSelectionMethod::LowestCloudCover {
        out.sort_by(|a, b| {
            let ak = a.cloud_cover.unwrap_or(f64::INFINITY);
            let bk = b.cloud_cover.unwrap_or(f64::INFINITY);
            ak.partial_cmp(&bk).unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_2x2(rgba: [u8; 4]) -> bytes::Bytes {
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba(rgba));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        bytes::Bytes::from(out.into_inner())
    }

    #[test]
    fn composite_rendered_skips_undecodable_assets_and_encodes_png() {
        let method = crate::raster::mosaic::build(crate::config::PixelSelectionMethod::First);
        let rendered = vec![
            (
                "broken".to_string(),
                bytes::Bytes::from_static(b"not an image"),
            ),
            ("ok".to_string(), png_2x2([10, 20, 30, 255])),
        ];
        let png = composite_rendered(method, rendered)
            .unwrap()
            .expect("the decodable asset is composited");
        let img = image::load_from_memory(&png).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (2, 2));
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30, 255]);
    }

    #[test]
    fn composite_rendered_returns_none_when_nothing_decodes() {
        let method = crate::raster::mosaic::build(crate::config::PixelSelectionMethod::First);
        let rendered = vec![("broken".to_string(), bytes::Bytes::from_static(b"nope"))];
        assert!(composite_rendered(method, rendered).unwrap().is_none());
        let method = crate::raster::mosaic::build(crate::config::PixelSelectionMethod::First);
        assert!(composite_rendered(method, Vec::new()).unwrap().is_none());
    }

    fn sample_item_json(item_id: &str, role: &str, mime: &str) -> serde_json::Value {
        serde_json::json!({
            "id": item_id,
            "type": "Feature",
            "bbox": [-122.5, 37.0, -122.0, 37.5],
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-122.5, 37.0], [-122.0, 37.0], [-122.0, 37.5], [-122.5, 37.5], [-122.5, 37.0]]]
            },
            "properties": {
                "datetime": "2023-01-15T00:00:00Z"
            },
            "assets": {
                "visual": {
                    "href": "https://example.com/cog.tif",
                    "type": mime,
                    "title": "Visual RGB",
                    "roles": [role]
                },
                "thumbnail": {
                    "href": "https://example.com/thumb.png",
                    "type": "image/png",
                    "title": "Thumbnail",
                    "roles": ["thumbnail"]
                }
            }
        })
    }

    fn sample_item(item_id: &str, role: &str, mime: &str) -> stac::Item {
        serde_json::from_value(sample_item_json(item_id, role, mime)).expect("valid STAC Item")
    }

    fn sample_item_collection(items: Vec<serde_json::Value>) -> serde_json::Value {
        serde_json::json!({
            "type": "FeatureCollection",
            "features": items,
            "numberMatched": items.len(),
            "numberReturned": items.len()
        })
    }

    #[test]
    fn test_build_search_url_basic() {
        assert_eq!(
            build_search_url("https://earth-search.aws.element84.com/v1"),
            "https://earth-search.aws.element84.com/v1/search"
        );
    }

    #[test]
    fn test_build_search_url_strips_trailing_slash() {
        assert_eq!(
            build_search_url("https://example.com/stac/"),
            "https://example.com/stac/search"
        );
    }

    #[test]
    fn test_bbox_to_2d_from_2d() {
        let bbox = stac::Bbox::TwoDimensional([-122.5, 37.0, -122.0, 37.5]);
        assert_eq!(bbox_to_2d(&bbox), [-122.5, 37.0, -122.0, 37.5]);
    }

    #[test]
    fn test_bbox_to_2d_collapses_3d() {
        let bbox = stac::Bbox::ThreeDimensional([-122.5, 37.0, 0.0, -122.0, 37.5, 100.0]);
        assert_eq!(bbox_to_2d(&bbox), [-122.5, 37.0, -122.0, 37.5]);
    }

    #[test]
    fn test_tile_to_wgs84_bbox_z0_covers_world() {
        let b = tile_to_wgs84_bbox(0, 0, 0);
        assert!((b[0] - -180.0).abs() < 1e-6);
        assert!((b[2] - 180.0).abs() < 1e-6);
        assert!((b[1] - -85.051_128).abs() < 1e-3);
        assert!((b[3] - 85.051_128).abs() < 1e-3);
    }

    #[test]
    fn test_tile_to_wgs84_bbox_z1_nw_quadrant() {
        let b = tile_to_wgs84_bbox(1, 0, 0);
        assert!((b[0] - -180.0).abs() < 1e-6);
        assert!((b[2] - 0.0).abs() < 1e-6);
        assert!(b[1] < b[3]);
    }

    #[test]
    fn test_is_cog_mime_type_exact() {
        assert!(is_cog_mime_type(COG_MIME_TYPE));
    }

    #[test]
    fn test_is_cog_mime_type_geotiff() {
        assert!(is_cog_mime_type("image/tiff"));
    }

    #[test]
    fn test_is_cog_mime_type_geotiff_with_params() {
        assert!(is_cog_mime_type("image/tiff; application=geotiff"));
    }

    #[test]
    fn test_is_cog_mime_type_false() {
        assert!(!is_cog_mime_type("image/png"));
        assert!(!is_cog_mime_type("application/json"));
    }

    #[test]
    fn test_is_stac_api_url_https() {
        assert!(is_stac_api_url("https://earth-search.aws.element84.com/v1"));
    }

    #[test]
    fn test_is_stac_api_url_http() {
        assert!(is_stac_api_url("http://localhost:8080/stac"));
    }

    #[test]
    fn test_is_stac_api_url_false() {
        assert!(!is_stac_api_url("/local/path"));
        assert!(!is_stac_api_url("s3://bucket/path"));
    }

    #[test]
    fn test_canonicalize_asset_href_path_style_to_virtual_hosted() {
        // The two spellings of the same object must collapse to ONE form.
        let path_style = "https://s3.us-west-2.amazonaws.com/io-10m-annual-lulc/36U_2023.tif";
        let virtual_hosted = "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/36U_2023.tif";
        assert_eq!(canonicalize_asset_href(path_style), virtual_hosted);
        // Idempotent: canonicalising the canonical form is a no-op.
        assert_eq!(canonicalize_asset_href(virtual_hosted), virtual_hosted);
    }

    #[test]
    fn test_canonicalize_asset_href_regionless() {
        assert_eq!(
            canonicalize_asset_href("https://s3.amazonaws.com/bucket/key.tif"),
            "https://bucket.s3.amazonaws.com/key.tif"
        );
    }

    #[test]
    fn test_canonicalize_asset_href_leaves_non_path_style_untouched() {
        // Virtual-hosted S3 host (no `s3.` prefix on the host).
        let vh = "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/36U_2023.tif";
        assert_eq!(canonicalize_asset_href(vh), vh);
        // Non-S3 hosts are never rewritten.
        for href in [
            "https://example.com/cog.tif",
            "https://storage.googleapis.com/bucket/cog.tif",
            "http://s3.us-west-2.amazonaws.com/bucket/key.tif",
            "/vsicurl/https://s3.us-west-2.amazonaws.com/bucket/key.tif",
            "s3://bucket/key.tif",
        ] {
            assert_eq!(canonicalize_asset_href(href), href, "unchanged: {href}");
        }
    }

    #[test]
    fn test_canonicalize_asset_href_malformed_path_style_untouched() {
        // No bucket/key boundary, or empty bucket, must not be mangled.
        for href in [
            "https://s3.us-west-2.amazonaws.com",
            "https://s3.us-west-2.amazonaws.com/",
            "https://s3.us-west-2.amazonaws.com/bucketonly",
        ] {
            assert_eq!(canonicalize_asset_href(href), href, "unchanged: {href}");
        }
    }

    #[test]
    fn test_find_asset_by_role_found() {
        let item = sample_item("s2-001", "visual", COG_MIME_TYPE);
        let (_, asset) = find_asset_by_role(item.assets.iter(), "visual").unwrap();
        assert_eq!(asset.href, "https://example.com/cog.tif");
    }

    #[test]
    fn test_find_asset_by_role_not_found() {
        let item = sample_item("s2-001", "visual", COG_MIME_TYPE);
        assert!(find_asset_by_role(item.assets.iter(), "data").is_none());
    }

    #[test]
    fn test_find_asset_by_role_fallback_to_key() {
        let item_json = serde_json::json!({
            "type": "Feature",
            "id": "test",
            "stac_version": "1.0.0",
            "geometry": null,
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "properties": {"datetime": null},
            "links": [],
            "assets": {
                "visual": {
                    "href": "https://example.com/file.tif",
                    "type": COG_MIME_TYPE
                }
            }
        });
        let item: stac::Item = serde_json::from_value(item_json).unwrap();
        assert!(find_asset_by_role(item.assets.iter(), "visual").is_some());
    }

    #[test]
    fn test_find_asset_by_cog_mime_found() {
        let item = sample_item("s2-001", "visual", COG_MIME_TYPE);
        assert!(find_asset_by_cog_mime(item.assets.iter()).is_some());
    }

    #[test]
    fn test_find_asset_by_cog_mime_geotiff() {
        let item = sample_item("s2-001", "visual", "image/tiff; application=geotiff");
        assert!(find_asset_by_cog_mime(item.assets.iter()).is_some());
    }

    #[test]
    fn test_find_asset_by_cog_mime_none() {
        let item_json = serde_json::json!({
            "type": "Feature",
            "id": "png-only",
            "stac_version": "1.0.0",
            "geometry": null,
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "properties": {"datetime": null},
            "links": [],
            "assets": {
                "thumb": {
                    "href": "https://example.com/thumb.png",
                    "type": "image/png"
                }
            }
        });
        let item: stac::Item = serde_json::from_value(item_json).unwrap();
        assert!(find_asset_by_cog_mime(item.assets.iter()).is_none());
    }

    #[test]
    fn test_extract_cog_asset_by_role() {
        let item = sample_item("s2-001", "visual", COG_MIME_TYPE);
        let asset = extract_cog_asset_from_item(&item, "visual").unwrap();
        assert_eq!(asset.id, "s2-001");
        assert_eq!(asset.href, "https://example.com/cog.tif");
        assert_eq!(asset.title, "Visual RGB");
        assert_eq!(asset.bbox, [-122.5, 37.0, -122.0, 37.5]);
    }

    #[test]
    fn test_extract_cog_asset_fallback_to_mime() {
        let item_json = serde_json::json!({
            "type": "Feature",
            "id": "landsat-001",
            "stac_version": "1.0.0",
            "geometry": null,
            "bbox": [10.0, 20.0, 11.0, 21.0],
            "properties": {"datetime": null},
            "links": [],
            "assets": {
                "B04": {
                    "href": "https://example.com/B04.tif",
                    "type": COG_MIME_TYPE,
                    "title": "Band 4",
                    "roles": ["data"]
                }
            }
        });
        let item: stac::Item = serde_json::from_value(item_json).unwrap();
        let asset = extract_cog_asset_from_item(&item, "visual").unwrap();
        assert_eq!(asset.id, "landsat-001");
        assert_eq!(asset.href, "https://example.com/B04.tif");
    }

    #[test]
    fn test_extract_cog_asset_no_match() {
        let item_json = serde_json::json!({
            "type": "Feature",
            "id": "empty",
            "stac_version": "1.0.0",
            "geometry": null,
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "properties": {"datetime": null},
            "links": [],
            "assets": {
                "thumb": {
                    "href": "https://example.com/thumb.png",
                    "type": "image/png",
                    "roles": ["thumbnail"]
                }
            }
        });
        let item: stac::Item = serde_json::from_value(item_json).unwrap();
        assert!(extract_cog_asset_from_item(&item, "visual").is_none());
    }

    #[test]
    fn test_extract_cog_asset_missing_bbox() {
        let item_json = serde_json::json!({
            "type": "Feature",
            "id": "no-bbox",
            "stac_version": "1.0.0",
            "geometry": null,
            "properties": {"datetime": null},
            "links": [],
            "assets": {
                "visual": {
                    "href": "https://example.com/cog.tif",
                    "type": COG_MIME_TYPE,
                    "roles": ["visual"]
                }
            }
        });
        let item: stac::Item = serde_json::from_value(item_json).unwrap();
        assert!(extract_cog_asset_from_item(&item, "visual").is_none());
    }

    #[test]
    fn test_extract_assets_from_item_collection() {
        let items = vec![
            sample_item_json("item-1", "visual", COG_MIME_TYPE),
            sample_item_json("item-2", "visual", COG_MIME_TYPE),
        ];
        let collection = sample_item_collection(items);
        let assets = extract_assets_from_item_collection(&collection, "visual").unwrap();
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].id, "item-1");
        assert_eq!(assets[1].id, "item-2");
    }

    #[test]
    fn test_extract_assets_empty_collection() {
        let collection = sample_item_collection(vec![]);
        let assets = extract_assets_from_item_collection(&collection, "visual").unwrap();
        assert!(assets.is_empty());
    }

    #[test]
    fn test_extract_assets_missing_features_is_empty() {
        let body = serde_json::json!({"type": "FeatureCollection"});
        let assets = extract_assets_from_item_collection(&body, "visual").unwrap();
        assert!(assets.is_empty());
    }

    #[test]
    fn test_extract_assets_non_stac_payload_errors() {
        let body = serde_json::json!({"not": "a stac response"});
        let result = extract_assets_from_item_collection(&body, "visual");
        assert!(result.is_err());
    }

    #[test]
    fn test_extract_assets_mixed_items() {
        let items = vec![
            sample_item_json("has-cog", "visual", COG_MIME_TYPE),
            serde_json::json!({
                "id": "no-cog",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "assets": {
                    "thumb": {
                        "href": "https://example.com/thumb.png",
                        "type": "image/png",
                        "roles": ["thumbnail"]
                    }
                }
            }),
        ];
        let collection = sample_item_collection(items);
        let assets = extract_assets_from_item_collection(&collection, "visual").unwrap();
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0].id, "has-cog");
    }

    #[test]
    fn test_compute_merged_bounds_empty() {
        assert!(compute_merged_bounds(&[]).is_none());
    }

    #[test]
    fn test_compute_merged_bounds_single() {
        let assets = vec![StacAsset {
            id: "a".to_string(),
            href: "https://example.com/a.tif".to_string(),
            bbox: [10.0, 20.0, 11.0, 21.0],
            title: "A".to_string(),
            datetime: None,
            cloud_cover: None,
        }];
        let bounds = compute_merged_bounds(&assets).unwrap();
        assert_eq!(bounds, [10.0, 20.0, 11.0, 21.0]);
    }

    #[test]
    fn test_compute_merged_bounds_multiple() {
        let assets = vec![
            StacAsset {
                id: "a".to_string(),
                href: "https://example.com/a.tif".to_string(),
                bbox: [10.0, 20.0, 11.0, 21.0],
                title: "A".to_string(),
                datetime: None,
                cloud_cover: None,
            },
            StacAsset {
                id: "b".to_string(),
                href: "https://example.com/b.tif".to_string(),
                bbox: [9.0, 19.0, 12.0, 22.0],
                title: "B".to_string(),
                datetime: None,
                cloud_cover: None,
            },
        ];
        let bounds = compute_merged_bounds(&assets).unwrap();
        assert_eq!(bounds, [9.0, 19.0, 12.0, 22.0]);
    }

    #[test]
    fn test_compute_merged_bounds_non_overlapping() {
        let assets = vec![
            StacAsset {
                id: "west".to_string(),
                href: "https://example.com/w.tif".to_string(),
                bbox: [-10.0, 0.0, -5.0, 5.0],
                title: "West".to_string(),
                datetime: None,
                cloud_cover: None,
            },
            StacAsset {
                id: "east".to_string(),
                href: "https://example.com/e.tif".to_string(),
                bbox: [5.0, 0.0, 10.0, 5.0],
                title: "East".to_string(),
                datetime: None,
                cloud_cover: None,
            },
        ];
        let bounds = compute_merged_bounds(&assets).unwrap();
        assert_eq!(bounds, [-10.0, 0.0, 10.0, 5.0]);
    }

    #[test]
    fn test_stac_asset_serialization_roundtrip() {
        let asset = StacAsset {
            id: "test-id".to_string(),
            href: "https://example.com/cog.tif".to_string(),
            bbox: [-180.0, -90.0, 180.0, 90.0],
            title: "Test Asset".to_string(),
            datetime: None,
            cloud_cover: None,
        };
        let json = serde_json::to_string(&asset).unwrap();
        let deserialized: StacAsset = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.id, "test-id");
        assert_eq!(deserialized.href, "https://example.com/cog.tif");
        assert_eq!(deserialized.bbox, [-180.0, -90.0, 180.0, 90.0]);
        assert_eq!(deserialized.title, "Test Asset");
    }

    #[test]
    fn test_stac_asset_deserialization() {
        let json = r#"{"id":"s2","href":"https://ex.com/s2.tif","bbox":[0,0,1,1],"title":"S2"}"#;
        let asset: StacAsset = serde_json::from_str(json).unwrap();
        assert_eq!(asset.id, "s2");
        assert_eq!(asset.bbox, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn test_extract_cog_asset_title_fallback_to_id() {
        let item_json = serde_json::json!({
            "type": "Feature",
            "id": "item-no-title",
            "stac_version": "1.0.0",
            "geometry": null,
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "properties": {"datetime": null},
            "links": [],
            "assets": {
                "visual": {
                    "href": "https://example.com/cog.tif",
                    "type": COG_MIME_TYPE,
                    "roles": ["visual"]
                }
            }
        });
        let item: stac::Item = serde_json::from_value(item_json).unwrap();
        let asset = extract_cog_asset_from_item(&item, "visual").unwrap();
        assert_eq!(asset.title, "item-no-title");
    }

    #[test]
    fn test_extract_cog_asset_multiple_roles() {
        let item_json = serde_json::json!({
            "type": "Feature",
            "id": "multi-role",
            "stac_version": "1.0.0",
            "geometry": null,
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "properties": {"datetime": null},
            "links": [],
            "assets": {
                "B04": {
                    "href": "https://example.com/B04.tif",
                    "type": COG_MIME_TYPE,
                    "title": "Red Band",
                    "roles": ["data", "visual"]
                }
            }
        });
        let item: stac::Item = serde_json::from_value(item_json).unwrap();
        let asset = extract_cog_asset_from_item(&item, "visual").unwrap();
        assert_eq!(asset.id, "multi-role");
        assert_eq!(asset.title, "Red Band");
    }

    #[test]
    fn test_config_stac_source_type_serialization() {
        assert_eq!(
            serde_json::to_string(&crate::config::SourceType::Stac).unwrap(),
            "\"stac\""
        );
    }

    #[test]
    fn test_config_stac_source_type_deserialization() {
        let parsed: crate::config::SourceType = serde_json::from_str("\"stac\"").unwrap();
        assert_eq!(parsed, crate::config::SourceType::Stac);
    }

    #[test]
    fn test_config_stac_toml_parsing() {
        let toml = r#"
            [[sources]]
            id = "sentinel2"
            type = "stac"
            path = "https://earth-search.aws.element84.com/v1"
            name = "Sentinel-2 L2A"
            collection = "sentinel-2-l2a"
            asset_role = "visual"
            dynamic = false
            max_items = 50
        "#;

        let config: crate::config::Config = toml::from_str(toml).unwrap();
        assert_eq!(config.sources.len(), 1);
        let src = &config.sources[0];
        assert_eq!(src.id, "sentinel2");
        assert_eq!(src.source_type, crate::config::SourceType::Stac);
        assert_eq!(src.path, "https://earth-search.aws.element84.com/v1");
        assert_eq!(src.collection.as_deref(), Some("sentinel-2-l2a"));
        assert_eq!(src.asset_role, "visual");
        assert!(!src.dynamic);
        assert_eq!(src.max_items, 50);
    }

    #[test]
    fn test_config_stac_defaults() {
        let toml = r#"
            [[sources]]
            id = "test-stac"
            type = "stac"
            path = "https://stac-api.example.com"
            collection = "my-collection"
        "#;

        let config: crate::config::Config = toml::from_str(toml).unwrap();
        let src = &config.sources[0];
        assert_eq!(src.asset_role, "visual");
        assert!(!src.dynamic);
        assert_eq!(src.max_items, 100);
    }

    #[test]
    fn test_config_stac_alongside_pmtiles() {
        let toml = r#"
            [[sources]]
            id = "osm"
            type = "pmtiles"
            path = "/data/osm.pmtiles"

            [[sources]]
            id = "sentinel"
            type = "stac"
            path = "https://earth-search.aws.element84.com/v1"
            collection = "sentinel-2-l2a"
        "#;

        let config: crate::config::Config = toml::from_str(toml).unwrap();
        assert_eq!(config.sources.len(), 2);
        assert_eq!(
            config.sources[0].source_type,
            crate::config::SourceType::PMTiles
        );
        assert_eq!(
            config.sources[1].source_type,
            crate::config::SourceType::Stac
        );
    }

    #[test]
    fn test_config_multiple_stac_sources() {
        let toml = r#"
            [[sources]]
            id = "sentinel"
            type = "stac"
            path = "https://earth-search.aws.element84.com/v1"
            collection = "sentinel-2-l2a"

            [[sources]]
            id = "landsat"
            type = "stac"
            path = "https://landsatlook.usgs.gov/stac-server"
            collection = "landsat-c2-l2"
            asset_role = "data"
            max_items = 200
        "#;

        let config: crate::config::Config = toml::from_str(toml).unwrap();
        assert_eq!(config.sources.len(), 2);
        assert_eq!(
            config.sources[0].collection.as_deref(),
            Some("sentinel-2-l2a")
        );
        assert_eq!(
            config.sources[1].collection.as_deref(),
            Some("landsat-c2-l2")
        );
        assert_eq!(config.sources[1].asset_role, "data");
        assert_eq!(config.sources[1].max_items, 200);
    }

    #[test]
    fn test_stac_error_display() {
        let err = TileServerError::StacError("connection timeout".to_string());
        assert_eq!(err.to_string(), "stac error: connection timeout");
    }

    #[test]
    fn test_stac_error_status_code() {
        use axum::response::IntoResponse;
        let err = TileServerError::StacError("api failure".to_string());
        let response = err.into_response();
        assert_eq!(
            response.status(),
            axum::http::StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    fn make_asset_with_cloud_cover(id: &str, cloud_cover: Option<f64>) -> StacAsset {
        StacAsset {
            id: id.to_string(),
            href: format!("https://example.com/{}.tif", id),
            bbox: [-1.0, -1.0, 1.0, 1.0],
            title: format!("title {}", id),
            datetime: None,
            cloud_cover,
        }
    }

    #[test]
    fn test_order_assets_for_method_first_preserves_order() {
        let assets = vec![
            make_asset_with_cloud_cover("a", Some(50.0)),
            make_asset_with_cloud_cover("b", Some(10.0)),
            make_asset_with_cloud_cover("c", Some(30.0)),
        ];
        let ordered = order_assets_for_method(&assets, crate::config::PixelSelectionMethod::First);
        assert_eq!(ordered[0].id, "a");
        assert_eq!(ordered[1].id, "b");
        assert_eq!(ordered[2].id, "c");
    }

    #[test]
    fn test_order_assets_for_method_lowest_cloud_cover_sorts() {
        let assets = vec![
            make_asset_with_cloud_cover("a", Some(50.0)),
            make_asset_with_cloud_cover("b", Some(10.0)),
            make_asset_with_cloud_cover("c", Some(30.0)),
        ];
        let ordered = order_assets_for_method(
            &assets,
            crate::config::PixelSelectionMethod::LowestCloudCover,
        );
        assert_eq!(ordered[0].id, "b");
        assert_eq!(ordered[1].id, "c");
        assert_eq!(ordered[2].id, "a");
    }

    #[test]
    fn test_order_assets_for_method_lowest_cloud_cover_missing_treated_as_worst() {
        let assets = vec![
            make_asset_with_cloud_cover("a", None),
            make_asset_with_cloud_cover("b", Some(20.0)),
            make_asset_with_cloud_cover("c", Some(5.0)),
        ];
        let ordered = order_assets_for_method(
            &assets,
            crate::config::PixelSelectionMethod::LowestCloudCover,
        );
        assert_eq!(ordered[0].id, "c");
        assert_eq!(ordered[1].id, "b");
        assert_eq!(ordered[2].id, "a");
    }

    #[test]
    fn test_extract_datetime_present() {
        let item = sample_item("test", "data", "image/tiff");
        let dt = extract_datetime(&item).expect("datetime should be present");
        assert!(dt.starts_with("2023-01-15T00:00:00"), "got {}", dt);
    }

    #[test]
    fn test_extract_datetime_missing() {
        let json = serde_json::json!({
            "id": "no-dt",
            "type": "Feature",
            "stac_version": "1.0.0",
            "bbox": [-1.0, -1.0, 1.0, 1.0],
            "geometry": null,
            "properties": {"datetime": null},
            "assets": {}
        });
        let item: stac::Item = serde_json::from_value(json).unwrap();
        assert!(extract_datetime(&item).is_none());
    }

    #[test]
    fn test_extract_cloud_cover_present() {
        let json = serde_json::json!({
            "id": "with-cc",
            "type": "Feature",
            "stac_version": "1.0.0",
            "bbox": [-1.0, -1.0, 1.0, 1.0],
            "geometry": null,
            "properties": {"datetime": null, "eo:cloud_cover": 12.5},
            "assets": {}
        });
        let item: stac::Item = serde_json::from_value(json).unwrap();
        assert_eq!(extract_cloud_cover(&item), Some(12.5));
    }

    #[test]
    fn test_extract_cloud_cover_missing() {
        let json = serde_json::json!({
            "id": "no-cc",
            "type": "Feature",
            "stac_version": "1.0.0",
            "bbox": [-1.0, -1.0, 1.0, 1.0],
            "geometry": null,
            "properties": {"datetime": null},
            "assets": {}
        });
        let item: stac::Item = serde_json::from_value(json).unwrap();
        assert!(extract_cloud_cover(&item).is_none());
    }

    #[test]
    fn test_extract_cloud_cover_non_numeric_returns_none() {
        let json = serde_json::json!({
            "id": "string-cc",
            "type": "Feature",
            "stac_version": "1.0.0",
            "bbox": [-1.0, -1.0, 1.0, 1.0],
            "geometry": null,
            "properties": {"datetime": null, "eo:cloud_cover": "not-a-number"},
            "assets": {}
        });
        let item: stac::Item = serde_json::from_value(json).unwrap();
        assert!(extract_cloud_cover(&item).is_none());
    }

    #[test]
    fn test_tile_to_wgs84_bbox_z2_corner() {
        let bbox = tile_to_wgs84_bbox(2, 0, 0);
        assert!((bbox[0] - (-180.0)).abs() < 0.01);
        assert!((bbox[2] - (-90.0)).abs() < 0.01);
        assert!(bbox[3] > 0.0);
    }
}

/// Against a local mock STAC API whose items point at the repo's RGB test
/// COG (San Francisco, EPSG:4326).
#[cfg(test)]
mod mock_api_tests {
    use super::*;
    use std::sync::Mutex;

    type Requests = Arc<Mutex<Vec<serde_json::Value>>>;

    fn item(id: &str, cloud: f64) -> serde_json::Value {
        item_in(id, cloud, [-122.5, 37.7, -122.3, 37.9])
    }

    /// An item with an explicit footprint. Distinct bboxes per item keep a
    /// multi-item fixture a valid STAC source: the startup contract is one
    /// item per footprint, so two items over one bbox now (correctly) fail.
    fn item_in(id: &str, cloud: f64, bbox: [f64; 4]) -> serde_json::Value {
        let cog = format!(
            "{}/../../data/raster/test-rgb.cog.tif",
            env!("CARGO_MANIFEST_DIR")
        );
        serde_json::json!({
            "type": "Feature", "stac_version": "1.0.0", "id": id,
            "geometry": null, "bbox": bbox,
            "properties": { "datetime": "2024-01-01T00:00:00Z", "eo:cloud_cover": cloud },
            "links": [],
            "assets": { "visual": { "href": cog, "type": "image/tiff; application=geotiff; profile=cloud-optimized", "roles": ["visual"] } }
        })
    }

    /// `/two/search` answers with two items over two footprints, `/one/search`
    /// with one item, `/dupe/search` with two items over ONE footprint (the
    /// rejected shape), `/down/search` with a 500, `/odd/search` with JSON that
    /// is not an ItemCollection.
    async fn mock_api() -> (String, Requests) {
        use axum::{Json, Router, http::StatusCode, routing::post};
        let requests: Requests = Arc::default();
        let log = |r: Requests| {
            move |Json(body): Json<serde_json::Value>| {
                r.lock().unwrap().push(body);
                async {}
            }
        };
        let two = requests.clone();
        let one = requests.clone();
        let dup = requests.clone();
        let app = Router::new()
            .route(
                "/two/search",
                post(move |body: Json<serde_json::Value>| {
                    let r = two.clone();
                    async move {
                        log(r)(body).await;
                        Json(serde_json::json!({
                            "type": "FeatureCollection",
                            "features": [
                                item_in("a", 40.0, [-122.5, 37.7, -122.3, 37.9]),
                                item_in("b", 5.0, [-122.3, 37.7, -122.1, 37.9])
                            ]
                        }))
                    }
                }),
            )
            .route(
                "/dupe/search",
                post(move |body: Json<serde_json::Value>| {
                    let r = dup.clone();
                    async move {
                        log(r)(body).await;
                        Json(serde_json::json!({
                            "type": "FeatureCollection",
                            "features": [
                                item_in("a", 40.0, [-122.5, 37.7, -122.3, 37.9]),
                                item_in("b", 5.0, [-122.5, 37.7, -122.3, 37.9])
                            ]
                        }))
                    }
                }),
            )
            .route(
                "/one/search",
                post(move |body: Json<serde_json::Value>| {
                    let r = one.clone();
                    async move {
                        log(r)(body).await;
                        Json(serde_json::json!({ "type": "FeatureCollection", "features": [item("a", 1.0)] }))
                    }
                }),
            )
            .route("/down/search", post(|| async { StatusCode::INTERNAL_SERVER_ERROR }))
            .route("/odd/search", post(|| async { Json(serde_json::json!({ "hello": 1 })) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base, requests)
    }

    /// The mock items point at a local test COG, so these sources opt in to
    /// local hrefs; [`config_strict`] leaves the default (http only).
    fn config(api: &str, dynamic: bool) -> SourceConfig {
        let mut cfg = config_strict(api, dynamic);
        cfg.options = Some(
            [(ALLOW_LOCAL_HREFS_OPTION.to_string(), "true".to_string())]
                .into_iter()
                .collect(),
        );
        cfg
    }

    fn config_strict(api: &str, dynamic: bool) -> SourceConfig {
        toml::from_str(&format!(
            "id = \"s2\"\ntype = \"stac\"\npath = \"{api}\"\ncollection = \"sentinel\"\nasset_role = \"visual\"\nmax_items = 7\ndynamic = {dynamic}\n"
        ))
        .unwrap()
    }

    #[tokio::test]
    async fn remote_catalog_cannot_point_gdal_at_local_files() {
        let (base, _) = mock_api().await;
        let strict = StacSource::new(&config_strict(&format!("{base}/one"), true))
            .await
            .unwrap();
        assert!(
            strict.get_tile(10, 163, 395).await.unwrap().is_none(),
            "a local href from a remote catalog is skipped"
        );
        let static_src = StacSource::new(&config_strict(&format!("{base}/two"), false))
            .await
            .unwrap();
        assert!(static_src.get_tile(10, 163, 395).await.unwrap().is_none());
    }

    #[test]
    fn asset_href_allowed_by_catalog_origin() {
        let remote = config_strict("https://stac.example/api", true);
        assert!(asset_href_allowed(&remote, "https://cdn.example/a.tif"));
        assert!(asset_href_allowed(&remote, " HTTP://cdn.example/a.tif"));
        for bad in [
            "/etc/passwd",
            "/vsicurl/http://x/a.tif",
            "file:///a.tif",
            "s3://b/a.tif",
        ] {
            assert!(!asset_href_allowed(&remote, bad), "{bad}");
        }
        let local = config_strict("/data/catalog.json", false);
        assert!(
            asset_href_allowed(&local, "/data/a.tif"),
            "local catalog is trusted"
        );
        assert!(asset_href_allowed(
            &config("https://stac.example/api", true),
            "/data/a.tif"
        ));
    }

    #[tokio::test]
    async fn discover_assets_posts_the_search_and_reads_items() {
        let (base, requests) = mock_api().await;
        let api = format!("{base}/two");
        let assets = discover_assets(
            &api,
            "sentinel",
            "visual",
            7,
            Some([1.0, 2.0, 3.0, 4.0]),
            None,
        )
        .await
        .unwrap();
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].bbox, [-122.5, 37.7, -122.3, 37.9]);
        assert_eq!(assets[1].cloud_cover, Some(5.0));
        let sent = requests.lock().unwrap()[0].clone();
        assert_eq!(sent["collections"], serde_json::json!(["sentinel"]));
        assert_eq!(sent["limit"], 7);
        assert_eq!(sent["bbox"], serde_json::json!([1.0, 2.0, 3.0, 4.0]));
    }

    #[tokio::test]
    async fn discover_assets_reports_http_and_shape_errors() {
        let (base, _) = mock_api().await;
        let down = discover_assets(&format!("{base}/down"), "c", "visual", 1, None, None)
            .await
            .unwrap_err();
        assert!(down.to_string().contains("status 500"), "{down}");
        let odd = discover_assets(&format!("{base}/odd"), "c", "visual", 1, None, None)
            .await
            .unwrap_err();
        assert!(odd.to_string().contains("FeatureCollection"), "{odd}");
    }

    #[tokio::test]
    async fn static_source_serves_the_first_asset() {
        let (base, _) = mock_api().await;
        let source = StacSource::new(&config(&format!("{base}/two"), false))
            .await
            .unwrap();
        assert_eq!(source.metadata().name, "STAC: sentinel");
        // Two items over two distinct footprints (see `mock_api`): bounds are
        // the merged union. Identical bboxes would now (correctly) fail the
        // one-item-per-footprint startup contract.
        assert_eq!(source.metadata().bounds, Some([-122.5, 37.7, -122.1, 37.9]));
        assert_eq!(source.discovered_assets().len(), 2);
        let tile = source.get_tile(10, 163, 395).await.unwrap().unwrap();
        assert!(tile.data.starts_with(&[0x89, b'P', b'N', b'G']));
    }

    #[tokio::test]
    async fn dynamic_source_mosaics_several_assets_and_renders_one_directly() {
        let (base, requests) = mock_api().await;
        for api in ["two", "one"] {
            let source = StacSource::new(&config(&format!("{base}/{api}"), true))
                .await
                .unwrap();
            let tile = source.get_tile(10, 163, 395).await.unwrap().unwrap();
            assert_eq!(tile.format, TileFormat::Png, "{api}");
        }
        // The tile search sends the tile's own bbox.
        let last = requests.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last["bbox"].as_array().unwrap().len(), 4);
    }

    #[tokio::test]
    async fn dynamic_source_with_a_failing_api_has_no_tile() {
        let (base, _) = mock_api().await;
        let mut source = StacSource::new(&config(&format!("{base}/one"), true))
            .await
            .unwrap();
        if let Some(dynamic) = source.dynamic.as_mut() {
            dynamic.api_url = format!("{base}/down");
        }
        assert!(source.get_tile(10, 163, 395).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn new_requires_a_collection() {
        let config: SourceConfig =
            toml::from_str("id = \"s\"\ntype = \"stac\"\npath = \"http://127.0.0.1:9\"").unwrap();
        let err = StacSource::new(&config).await.err().unwrap();
        assert!(
            err.to_string().contains("'collection' is required"),
            "{err}"
        );
    }

    // ---- Pagination token extraction (dynamic STAC mosaic) ----

    /// A STAC `/search` response with a POST-paging `next` link whose
    /// `body` carries the continuation token (the openEO/VITO shape).
    fn collection_with_next_body_token(token: &str) -> serde_json::Value {
        serde_json::json!({
            "type": "FeatureCollection",
            "features": [],
            "links": [
                {
                    "rel": "next",
                    "method": "POST",
                    "href": "https://stac.example.org/search",
                    "body": { "token": token }
                },
                { "rel": "root", "href": "https://stac.example.org/" }
            ]
        })
    }

    #[test]
    fn test_next_page_token_from_link_body() {
        let body = collection_with_next_body_token("abc123");
        assert_eq!(next_page_token(&body).as_deref(), Some("abc123"));
    }

    #[test]
    fn test_next_page_token_from_href_query() {
        let body = serde_json::json!({
            "type": "FeatureCollection",
            "features": [],
            "links": [{ "rel": "next", "href": "https://stac.example.org/search?limit=10&token=xyz789" }]
        });
        assert_eq!(next_page_token(&body).as_deref(), Some("xyz789"));
    }

    #[test]
    fn test_next_page_token_absent_when_no_next_link() {
        let body = serde_json::json!({
            "type": "FeatureCollection",
            "features": [],
            "links": [{ "rel": "self", "href": "https://stac.example.org/search" }]
        });
        assert_eq!(next_page_token(&body), None);
    }

    #[test]
    fn test_next_page_token_absent_when_no_links() {
        let body = serde_json::json!({
            "type": "FeatureCollection",
            "features": []
        });
        assert_eq!(next_page_token(&body), None);
    }

    #[test]
    fn test_next_page_token_next_link_without_token() {
        // A `next` link with neither a body token nor a token query param
        // must not yield a token (would otherwise loop forever).
        let body = serde_json::json!({
            "type": "FeatureCollection",
            "features": [],
            "links": [{ "rel": "next", "href": "https://stac.example.org/search" }]
        });
        assert_eq!(next_page_token(&body), None);
    }

    // ---- `datetime` knob (C1) ----

    fn asset_at(id: &str, bbox: [f64; 4]) -> StacAsset {
        StacAsset {
            id: id.to_string(),
            href: "https://cdn.example/a.tif".to_string(),
            bbox,
            title: id.to_string(),
            datetime: Some("2024-01-01T00:00:00Z".to_string()),
            cloud_cover: None,
        }
    }

    #[test]
    fn datetime_accepts_z_instant_verbatim() {
        assert_eq!(
            parse_datetime_instant("2024-01-01T00:00:00Z").unwrap(),
            "2024-01-01T00:00:00Z"
        );
        // Surrounding whitespace from a config edit is not meaningful.
        assert_eq!(
            parse_datetime_instant(" 2024-06-15T12:00:00Z ").unwrap(),
            "2024-06-15T12:00:00Z"
        );
    }

    #[test]
    fn datetime_accepts_offset_and_fractional_instant() {
        // No date arithmetic: the value is passed through and the STAC API is
        // the authority on whether it matches anything.
        assert_eq!(
            parse_datetime_instant("2024-06-15T14:00:00+02:00").unwrap(),
            "2024-06-15T14:00:00+02:00"
        );
        assert_eq!(
            parse_datetime_instant("2024-12-31T23:59:59.995Z").unwrap(),
            "2024-12-31T23:59:59.995Z"
        );
    }

    #[test]
    fn datetime_rejects_intervals() {
        for bad in [
            "2024-01-01T00:00:00Z/2024-12-31T23:59:59Z",
            "2023-01-01T00:00:00Z/2024-12-31T23:59:59Z",
            "2024-01-01T00:00:00Z/2024-01-01T00:00:00Z",
            "../..",
            "2024-01-01T00:00:00Z/..",
            "../2024-01-01T00:00:00Z",
        ] {
            let err = parse_datetime_instant(bad).unwrap_err().to_string();
            assert!(err.contains("interval"), "{bad}: {err}");
        }
    }

    #[test]
    fn datetime_rejects_non_instants() {
        for bad in [
            "",
            "   ",
            "2024",
            "latest",
            "yesterday",
            "2024-01-01",
            "2024-01-01T00:00:00",
        ] {
            assert!(
                parse_datetime_instant(bad).is_err(),
                "{bad:?} must not parse as an instant"
            );
        }
    }

    #[test]
    fn multiplicity_rejects_two_items_on_one_footprint() {
        let bbox = [-122.5, 37.7, -122.3, 37.9];
        let assets = vec![asset_at("a", bbox), asset_at("b", bbox)];
        let err = validate_single_item_per_footprint(&assets, "sentinel", None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("2 items for one footprint"), "{err}");
        assert!(err.contains("time-series"), "{err}");
        assert!(err.contains("`datetime`"), "{err}");
    }

    #[test]
    fn multiplicity_allows_distinct_footprints() {
        let assets = vec![
            asset_at("a", [-122.5, 37.7, -122.3, 37.9]),
            asset_at("b", [-122.3, 37.7, -122.1, 37.9]),
        ];
        assert!(validate_single_item_per_footprint(&assets, "sentinel", None).is_ok());
    }

    #[test]
    fn multiplicity_allows_empty_result() {
        // Ocean bboxes are legitimately empty; only multiplicity is fatal.
        assert!(validate_single_item_per_footprint(&[], "sentinel", None).is_ok());
    }

    #[test]
    fn multiplicity_pinned_message_blames_the_provider() {
        let bbox = [-122.5, 37.7, -122.3, 37.9];
        let assets = vec![asset_at("a", bbox), asset_at("b", bbox)];
        let err =
            validate_single_item_per_footprint(&assets, "sentinel", Some("2024-01-01T00:00:00Z"))
                .unwrap_err()
                .to_string();
        assert!(err.contains("overlapping items for one instant"), "{err}");
        assert!(!err.contains("set `datetime`"), "{err}");
    }

    #[test]
    fn search_cache_key_separates_datetimes() {
        let bbox = [11.2, 47.9, 11.9, 48.4];
        let k = |dt: Option<&str>| search_cache_key("api", "c", "visual", 50, 64, bbox, dt);
        assert_ne!(
            k(Some("2023-01-01T00:00:00Z")),
            k(Some("2024-01-01T00:00:00Z"))
        );
        assert_ne!(k(Some("2024-01-01T00:00:00Z")), k(None));
        assert_eq!(
            k(Some("2024-01-01T00:00:00Z")),
            k(Some("2024-01-01T00:00:00Z"))
        );
    }

    #[tokio::test]
    async fn search_body_carries_datetime_when_pinned() {
        let (base, requests) = mock_api().await;
        let _ = discover_assets(
            &format!("{base}/one"),
            "c",
            "role",
            10,
            Some([1.0, 2.0, 3.0, 4.0]),
            Some("2024-01-01T00:00:00Z"),
        )
        .await
        .expect("search ok");
        let sent = requests
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("one request logged");
        assert_eq!(sent["datetime"], "2024-01-01T00:00:00Z");
        assert!(!sent["datetime"].as_str().unwrap().contains('/'));
    }

    #[tokio::test]
    async fn search_body_omits_datetime_when_unset() {
        let (base, requests) = mock_api().await;
        let _ = discover_assets(&format!("{base}/one"), "c", "role", 10, None, None)
            .await
            .expect("search ok");
        let sent = requests.lock().unwrap().last().cloned().expect("logged");
        assert!(sent.get("datetime").is_none(), "{sent}");
    }

    #[tokio::test]
    async fn new_rejects_an_interval_datetime() {
        let (base, _) = mock_api().await;
        let cfg: SourceConfig = toml::from_str(&format!(
            "id = \"s2\"\ntype = \"stac\"\npath = \"{base}/one\"\ncollection = \"sentinel\"\n\
             dynamic = true\ndatetime = \"2023-01-01T00:00:00Z/2024-12-31T23:59:59Z\"\n"
        ))
        .unwrap();
        let err = StacSource::new(&cfg).await.err().unwrap().to_string();
        assert!(err.contains("interval"), "{err}");
        assert!(err.contains("source 's2'"), "{err}");
    }

    #[tokio::test]
    async fn new_rejects_a_time_series_fixture_at_startup() {
        // Two items, one footprint: the global STAC contract, exercised through
        // the real construction path rather than the helper alone.
        let (base, _) = mock_api().await;
        let err = StacSource::new(&config(&format!("{base}/dupe"), false))
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("one item per footprint"), "{err}");
        assert!(err.contains("time-series"), "{err}");
        assert!(err.contains("source 's2'"), "{err}");
    }

    // ---- `dedupe_by_footprint` runtime invariant (C2) ----

    /// `n` copies of one footprint, ids suffixed so a survivor is identifiable.
    fn copies(id: &str, bbox: [f64; 4], n: usize) -> Vec<StacAsset> {
        (0..n)
            .map(|i| asset_at(&format!("{id}{i}"), bbox))
            .collect()
    }

    #[test]
    fn dedupe_collapses_identical_footprints_keeping_first() {
        let bbox = [-122.5, 37.7, -122.3, 37.9];
        let out = dedupe_by_footprint(&copies("a", bbox, 8));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, "a0", "the first occurrence survives");
    }

    #[test]
    fn dedupe_keeps_distinct_supercells() {
        // Over-collapsing is the failure worse than duplicates: two UTM cells
        // with 8 vintages each must stay two candidates, not one.
        let mut assets = copies("a", [-122.5, 37.7, -122.3, 37.9], 8);
        assets.extend(copies("b", [-122.3, 37.7, -122.1, 37.9], 8));
        assert_eq!(dedupe_by_footprint(&assets).len(), 2);
    }

    #[test]
    fn dedupe_preserves_first_seen_order() {
        let a = [-122.5, 37.7, -122.3, 37.9];
        let b = [-122.3, 37.7, -122.1, 37.9];
        let mut assets = Vec::new();
        for i in 0..4 {
            assets.push(asset_at(&format!("a{i}"), a));
            assets.push(asset_at(&format!("b{i}"), b));
        }
        let ids: Vec<String> = dedupe_by_footprint(&assets)
            .into_iter()
            .map(|a| a.id)
            .collect();
        assert_eq!(ids, vec!["a0", "b0"]);
    }

    #[test]
    fn dedupe_is_idempotent() {
        // Exact equality is transitive, so the second pass is a no-op. A
        // tolerance would fail this — which is why there is none.
        let mut assets = copies("a", [-122.5, 37.7, -122.3, 37.9], 8);
        assets.extend(copies("b", [-122.3, 37.7, -122.1, 37.9], 8));
        let once = dedupe_by_footprint(&assets);
        let twice = dedupe_by_footprint(&once);
        let ids = |v: &[StacAsset]| v.iter().map(|a| a.id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&twice), ids(&once));
        assert_eq!(twice.len(), once.len());
    }

    #[test]
    fn dedupe_handles_empty_and_single() {
        assert!(dedupe_by_footprint(&[]).is_empty());
        let one = copies("a", [-122.5, 37.7, -122.3, 37.9], 1);
        let out = dedupe_by_footprint(&one);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, "a0");
    }

    #[test]
    fn cap_applies_after_dedupe() {
        // The degenerate-path safety net: 2 supercells x 8 timesteps with
        // cap 8 collapses to the 2 real places, not one place's history.
        let tile = [-122.5, 37.7, -122.1, 37.9];
        let mut assets = copies("a", [-122.5, 37.7, -122.3, 37.9], 8);
        assets.extend(copies("b", [-122.3, 37.7, -122.1, 37.9], 8));
        assert_eq!(
            rank_assets_for_tile(&assets, tile, 8).len(),
            8,
            "the raw cap is consumed by one footprint's history"
        );
        let capped = rank_assets_for_tile(&dedupe_by_footprint(&assets), tile, 8);
        assert_eq!(capped.len(), 2);
        let mut ids: Vec<String> = capped.into_iter().map(|a| a.id).collect();
        ids.sort();
        assert_eq!(ids, vec!["a0", "b0"], "both cells survive the cap");
    }

    // ---- search-bbox padding: under-reported provider footprints ----

    #[test]
    fn pad_bbox_expands_by_the_pad_on_every_side() {
        let b = [11.9531, 47.9899, 12.3047, 48.2247];
        let p = pad_search_bbox(b);
        assert!((p[0] - (b[0] - SEARCH_BBOX_PAD_DEG)).abs() < 1e-12);
        assert!((p[1] - (b[1] - SEARCH_BBOX_PAD_DEG)).abs() < 1e-12);
        assert!((p[2] - (b[2] + SEARCH_BBOX_PAD_DEG)).abs() < 1e-12);
        assert!((p[3] - (b[3] + SEARCH_BBOX_PAD_DEG)).abs() < 1e-12);
    }

    #[test]
    fn pad_bbox_clamps_to_valid_wgs84() {
        // A tile at the antimeridian / pole must not produce an out-of-range
        // bbox that the STAC API would reject.
        let p = pad_search_bbox([-180.0, -90.0, 180.0, 90.0]);
        assert_eq!(p, [-180.0, -90.0, 180.0, 90.0]);
    }

    /// The reported regression (measured 2026-11-12, `io-lulc` at 48°N).
    ///
    /// `33T-2024` DECLARES its north edge at 47.98773 but its pixels actually
    /// reach 48.00009. A tile spanning 47.9899..48.0046 therefore has ZERO
    /// intersection with 33T's declared footprint, so the exact-bbox search
    /// and the ranker both drop it — leaving a full-width transparent band
    /// that widens with zoom. Padding the SEARCH bbox recovers the item.
    #[test]
    fn pad_recovers_a_footprint_that_falls_just_short_of_the_tile_edge() {
        let tile = [11.9531, 47.9899, 12.3047, 48.2247];
        // 33T-2024's declared footprint (north edge 0.0022 short of the tile).
        let t33 = [5.5675524, 39.9612323, 12.4324476, 47.9877374];
        // 33U-2024 fully covers the tile.
        let u33 = [5.4126704, 47.9609557, 12.5873296, 55.9842837];

        assert_eq!(
            bbox_intersection_area(t33, tile),
            0.0,
            "the under-reported footprint misses the true tile bbox entirely"
        );
        assert!(
            bbox_intersection_area(t33, pad_search_bbox(tile)) > 0.0,
            "padding the search bbox recovers the contributor"
        );

        // With the cap binding, ranking on the TRUE bbox would discard 33T
        // again (0 intersection), silently undoing the fix.
        let both = vec![asset_at("u33", u33), asset_at("t33", t33)];
        let on_true = rank_assets_for_tile(&both, tile, 8);
        assert_eq!(on_true.len(), 1, "true bbox drops 33T");

        let on_padded = rank_assets_for_tile(&both, pad_search_bbox(tile), 8);
        assert_eq!(on_padded.len(), 2, "padded bbox keeps both contributors");
    }

    // ---- zoom window enforcement (C3) ----

    fn config_with_zoom(api: &str, minzoom: u8, maxzoom: u8) -> SourceConfig {
        let mut cfg = config(api, true);
        cfg.minzoom = Some(minzoom);
        cfg.maxzoom = Some(maxzoom);
        cfg
    }

    #[tokio::test]
    async fn dynamic_tile_below_minzoom_returns_none_without_search() {
        let (base, requests) = mock_api().await;
        let source = StacSource::new(&config_with_zoom(&format!("{base}/one"), 3, 18))
            .await
            .unwrap();
        // Construction runs the startup probe; only per-tile requests matter.
        requests.lock().unwrap().clear();

        assert!(source.get_tile(2, 1, 1).await.unwrap().is_none());
        assert!(
            requests.lock().unwrap().is_empty(),
            "the zoom guard fires before discovery — no /search may be sent"
        );
    }

    #[tokio::test]
    async fn dynamic_tile_above_maxzoom_returns_none_without_search() {
        let (base, requests) = mock_api().await;
        let source = StacSource::new(&config_with_zoom(&format!("{base}/one"), 0, 14))
            .await
            .unwrap();
        requests.lock().unwrap().clear();

        assert!(source.get_tile(15, 1, 1).await.unwrap().is_none());
        assert!(requests.lock().unwrap().is_empty(), "no /search for z15");
    }

    #[test]
    fn test_source_config_max_total_items_defaults_and_overrides() {
        use crate::config::{SourceConfig, SourceType};

        // Omitted -> default cap (bounds per-tile remote COG opens for dense
        // spatial grids).
        let toml = r#"
id = "s"
type = "stac"
path = "https://stac.example.org"
collection = "C"
"#;
        let cfg: SourceConfig = toml::from_str(toml).expect("parses");
        assert_eq!(cfg.source_type, SourceType::Stac);
        assert_eq!(cfg.max_total_items, 64);

        // Explicit override is honoured.
        let toml = r#"
id = "s"
type = "stac"
path = "https://stac.example.org"
collection = "C"
max_items = 20
max_total_items = 200
"#;
        let cfg: SourceConfig = toml::from_str(toml).expect("parses");
        assert_eq!(cfg.max_items, 20);
        assert_eq!(cfg.max_total_items, 200);
    }

    #[test]
    fn test_retryable_status_classification() {
        use reqwest::StatusCode;
        // Transient → retry.
        assert!(retryable_status(StatusCode::REQUEST_TIMEOUT));
        assert!(retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(retryable_status(StatusCode::INTERNAL_SERVER_ERROR));
        assert!(retryable_status(StatusCode::BAD_GATEWAY));
        assert!(retryable_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(retryable_status(StatusCode::GATEWAY_TIMEOUT));
        // Deterministic client errors → do not retry.
        assert!(!retryable_status(StatusCode::BAD_REQUEST));
        assert!(!retryable_status(StatusCode::NOT_FOUND));
        assert!(!retryable_status(StatusCode::OK));
    }

    #[test]
    fn test_is_blank_png_detects_fully_transparent() {
        use crate::raster::{RasterImage, encode};
        use ndarray::{Array2, Array3};

        // 3-band RGB, the shape STAC COGs render as: `pack_rgba` maps an
        // unmasked pixel to alpha 255 and a masked one to alpha 0. (A 4-band
        // raster takes its alpha from band 4, so zeros there would read as
        // transparent regardless of the mask — not what we want to assert.)

        // Fully masked (every pixel transparent) -> blank.
        let data = Array3::<f32>::zeros((3, 8, 8));
        let mask = Array2::from_elem((8, 8), true);
        let img = RasterImage::new(data, mask, None);
        let png = encode::to_png(&img).expect("encode blank png");
        assert!(is_blank_png(&png));

        // At least one unmasked pixel -> not blank.
        let data = Array3::<f32>::zeros((3, 8, 8));
        let mut mask = Array2::from_elem((8, 8), true);
        mask[[0, 0]] = false;
        let img = RasterImage::new(data, mask, None);
        let png = encode::to_png(&img).expect("encode non-blank png");
        assert!(!is_blank_png(&png));
    }

    #[test]
    fn test_is_blank_png_treats_undecodable_as_not_blank() {
        // A decode failure must NOT be swallowed as blank — the guard should
        // pass the tile through so a real tile is never dropped.
        assert!(!is_blank_png(b"not a png at all"));
        assert!(!is_blank_png(&[]));
    }
}
