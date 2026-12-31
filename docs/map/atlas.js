// Read the published night and dawn archives by XYZ tile. All coordinates in links are WGS84.
'use strict';
const byId = id => document.getElementById(id);
const statusLine = byId('status');
const timeSwitch = byId('time');
let atDawn = false;
const cities = byId('cities');
const places = {
  'Tokyo, Japan': {point: [35.655, 139.773], ja: '東京、日本'},
  'Osaka, Japan': {point: [34.68, 135.46], ja: '大阪、日本'},
  'Bangkok, Thailand': {point: [13.75, 100.5], ja: 'バンコク、タイ'},
  'Cairo, Egypt': {point: [30.05, 31.23], ja: 'カイロ、エジプト'},
  'Hong Kong': {point: [22.31, 114.17], ja: '香港'},
  'London, UK': {point: [51.5, -0.12], ja: 'ロンドン、英国'},
  'Los Angeles, US': {point: [34.04, -118.29], ja: 'ロサンゼルス、米国'},
  'New York, US': {point: [40.73, -73.97], ja: 'ニューヨーク、米国'},
  'Paris, France': {point: [48.86, 2.34], ja: 'パリ、フランス'},
  'Rio de Janeiro, Brazil': {point: [-22.89, -43.22], ja: 'リオデジャネイロ、ブラジル'},
  'Singapore': {point: [1.32, 103.84], ja: 'シンガポール'},
  'Sydney, Australia': {point: [-33.86, 151.2], ja: 'シドニー、オーストラリア'}
};
for (const name of Object.keys(places)) cities.add(new Option(name, name));
byId('info').onclick = () => document.querySelector('dialog').showModal();

async function tileImage(archive, {z, x, y}, signal) {
  const tile = await archive.getZxy(z, x, y, signal);
  if (!tile) return null;
  return createImageBitmap(new Blob([tile.data], {type: 'image/webp'}));
}

// Keep the dawn mask on each visible tile so switching back needs no network reads.
async function draw(tile) {
  const {context, night, signal, coords} = tile;
  context.drawImage(night, 0, 0);
  if (!atDawn) return;
  if (!tile.shade) {
    if (tile.loading) return;
    tile.loading = true;
    context.canvas.classList.add('loading-mask');
    try {
      const mask = await tileImage(tile.dawn, coords, signal);
      if (!mask) throw new Error('Missing dawn mask');
      const shade = document.createElement('canvas');
      shade.width = shade.height = 256;
      const ctx = shade.getContext('2d');
      ctx.drawImage(mask, 0, 0);
      mask.close();
      // A black overlay with alpha equal to the mask scales RGB by (1 - mask / 255).
      const image = ctx.getImageData(0, 0, 256, 256);
      const pixels = image.data;
      for (let i = 0; i < pixels.length; i += 4) {
        pixels[i + 3] = pixels[i];
        pixels[i] = pixels[i + 1] = pixels[i + 2] = 0;
      }
      ctx.putImageData(image, 0, 0);
      tile.shade = shade;
      if (!signal.aborted) await draw(tile);
    } catch (error) {
      if (!signal.aborted) statusLine.textContent = 'Some dawn masks are unavailable. Showing night there.';
    } finally {
      tile.loading = false;
      context.canvas.classList.remove('loading-mask');
    }
    return;
  }
  context.drawImage(tile.shade, 0, 0);
}

async function start() {
  const night = new pmtiles.PMTiles(byId('rgb').href);
  const dawn = new pmtiles.PMTiles(byId('mask').href);
  const [n, d] = await Promise.all([night.getMetadata(), dawn.getMetadata()]);
  if (!n.release_id || n.release_id !== d.release_id ||
      n.layer_role !== 'night_rgb' || d.layer_role !== 'dawn_attenuation') {
    throw new Error('The two tile archives do not match.');
  }
  const minimum = n.output_zooms[0];
  const maximum = n.output_zooms.at(-1);
  byId('zooms').textContent = minimum + '–' + maximum;
  for (const [id, archive] of [['rgb', night], ['mask', dawn]]) {
    const header = await archive.getHeader();
    const bytes = header.tileDataOffset + header.tileDataLength;
    byId(id).textContent += ' · ' + Math.round(bytes / 1e6) + ' MB';
  }
  // Older archives carry no source record.
  const snapshot = n.sources?.osm_snapshot;
  if (snapshot) byId('snapshot').textContent = ' (' + snapshot.slice(0, 10) + ')';
  const map = L.map('map', {minZoom: minimum, maxZoom: maximum, zoomControl: false, attributionControl: false});
  L.control.zoom({position: 'topright'}).addTo(map);
  const visible = new Map();
  // Links round the Mercator limit to five decimal places.
  const latitudeLimit = Number(L.Projection.SphericalMercator.MAX_LATITUDE.toFixed(5));

  function setDawn(value) {
    if (value === atDawn) return;
    atDawn = value;
    timeSwitch.setAttribute('aria-checked', atDawn);
    for (const tile of visible.values()) if (tile.night) draw(tile);
  }

  function applyLink() {
    const parts = location.hash.slice(1).split('/');
    const [z, lat, lon, level] = parts.map(Number);
    const valid = parts.length === 4 && parts.every(part => part.trim()) &&
      Number.isInteger(z) && z >= 0 && z <= maximum &&
      Math.abs(lat) <= latitudeLimit && Math.abs(lon) <= 180 &&
      (level === 0 || level === 100);
    setDawn(valid && level === 100);
    map.setView(valid ? [lat, lon] : places['Tokyo, Japan'].point,
      valid ? Math.max(z, minimum) : 10, {animate: false});
  }
  applyLink();
  window.addEventListener('hashchange', applyLink);

  attachLabels(map, language => {
    cities.lang = language;
    const japanese = language === 'ja';
    const midnightLabel = japanese ? '真夜中' : 'Midnight';
    const dawnLabel = japanese ? '早朝' : 'Dawn';
    timeSwitch.lang = language;
    timeSwitch.title = midnightLabel + ' / ' + dawnLabel;
    timeSwitch.setAttribute('aria-label', dawnLabel);
    byId('midnight-label').textContent = midnightLabel;
    byId('dawn-label').textContent = dawnLabel;
    cities.options[0].text = japanese ? '都市を選択' : 'Jump to city';
    cities.setAttribute('aria-label', cities.options[0].text);
    for (const option of cities.options) {
      if (option.value) option.text = japanese ? places[option.value].ja : option.value;
    }
  });

  function updateLink() {
    const {lat, lng} = map.getCenter().wrap();
    if (Math.abs(lat) > latitudeLimit) {
      map.setView([Math.sign(lat) * latitudeLimit, lng], map.getZoom(), {reset: true});
      return;
    }
    const zoom = map.getZoom();
    // Keep one copy of the world when the viewport is wider than the map.
    const inset = Math.max(0, (map.getSize().x - map.getPixelWorldBounds().getSize().x) / 2);
    map.getContainer().style.setProperty('--gutter', inset + 'px');
    byId('position').textContent = Math.abs(lat).toFixed(3) + (lat < 0 ? '° S' : '° N') +
      ' ' + Math.abs(lng).toFixed(3) + (lng < 0 ? '° W' : '° E') + ' (zoom level: ' + zoom + ')';
    cities.value = Object.keys(places).find(name => map.distance([lat, lng], places[name].point) < 3000) || '';
    history.replaceState(null, '', '#' + [zoom, lat.toFixed(5), lng.toFixed(5), atDawn ? 100 : 0].join('/'));
  }
  cities.onchange = () => map.setView(places[cities.value].point, Math.max(8, map.getZoom()), {animate: false});
  map.on('moveend resize', updateLink);
  updateLink();
  // OSM attribution can collapse after five seconds. Full credits remain in About.
  setTimeout(() => byId('attribution').remove(), 5000);

  const layer = L.gridLayer({keepBuffer: 0, updateWhenIdle: true});
  layer.createTile = (coords, done) => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 256;
    const controller = new AbortController();
    const tile = {coords, dawn, controller, signal: controller.signal, context: canvas.getContext('2d')};
    visible.set(canvas, tile);
    tileImage(night, coords, tile.signal).then(async image => {
      if (tile.signal.aborted) return image?.close();
      if (image) {
        // Small-scale averages dilute city lights. Lift them above the original
        // background in the preview only, once per loaded tile.
        if (coords.z < 7) {
          const ctx = tile.context;
          ctx.drawImage(image, 0, 0);
          const pixels = ctx.getImageData(0, 0, 256, 256);
          const gain = 1 + (7 - coords.z) * 0.45;
          const dark = [3, 5, 9];
          for (let i = 0; i < pixels.data.length; i += 4) {
            for (let c = 0; c < 3; c++) {
              pixels.data[i + c] = dark[c] + gain * (pixels.data[i + c] - dark[c]);
            }
          }
          image.close();
          image = await createImageBitmap(pixels);
          if (tile.signal.aborted) return image.close();
        }
        tile.night = image;
        draw(tile);
      }
      done(null, canvas);
    }).catch(error => {
      if (!tile.signal.aborted) {
        statusLine.textContent = 'Some night tiles could not load. Reload to retry.';
        done(error, canvas);
      }
    });
    return canvas;
  };
  layer.on('tileunload', ({tile}) => {
    const state = visible.get(tile);
    state.controller.abort();
    state.night?.close();
    visible.delete(tile);
  });
  timeSwitch.disabled = false;
  timeSwitch.onclick = () => {
    setDawn(!atDawn);
    updateLink();
  };
  const loading = 'Loading night lights…';
  layer.on('loading', () => { statusLine.textContent = loading; });
  layer.on('load', () => {
    if (statusLine.textContent === loading) statusLine.textContent = '';
  });
  layer.addTo(map);
}

start().catch(error => {
  console.error(error);
  statusLine.textContent = 'Could not open the atlas. Check your connection and reload.';
});
