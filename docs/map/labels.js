// Draw labels in priority order. Keep them in the map pane so they move with the tiles.
function attachLabels(map, updateMenu) {
  const pane = map.createPane('cities');
  pane.classList.add('leaflet-zoom-hide');
  const control = document.getElementById('labels');
  const measure = document.createElement('canvas').getContext('2d');
  measure.font = '600 13px system-ui';
  const languages = document.querySelectorAll('#language button');
  const key = 'earth-nightlights.labelLanguage';
  let language = navigator.language.startsWith('ja') ? 'ja' : 'en';
  try {
    const saved = localStorage.getItem(key);
    if (saved === 'ja' || saved === 'en') language = saved;
  } catch { /* Storage can be disabled in private browsing. */ }
  function setLanguage() {
    pane.lang = language;
    updateMenu(language);
    for (const button of languages) {
      button.setAttribute('aria-pressed', button.value === language);
    }
  }
  setLanguage();
  for (const button of languages) {
    button.onclick = () => {
      language = button.value;
      setLanguage();
      try { localStorage.setItem(key, language); } catch { /* Keep this session's choice. */ }
      refresh();
    };
  }
  function refresh() {
    const japanese = language === 'ja';
    pane.replaceChildren();
    if (control.getAttribute('aria-pressed') === 'false') return;
    const zoom = map.getZoom();
    if (zoom === 0) return;
    const center = map.getCenter().lng;
    const size = map.getSize();
    const frame = map.getContainer().getBoundingClientRect();
    const used = [...document.querySelectorAll('.leaflet-control-zoom')].map(el => {
      const rect = el.getBoundingClientRect();
      return [rect.left - frame.left, rect.right - frame.left,
        rect.top - frame.top, rect.bottom - frame.top];
    });
    function project(lat, lon) {
      const lng = lon + 360 * Math.round((center - lon) / 360);
      return map.latLngToContainerPoint([lat, lng]);
    }
    // Leave the lights at nearby seats uncovered, e.g. Kyoto and Otsu.
    if (zoom >= 8) {
      for (const [, lat, lon] of prefectureLabels) {
        const {x, y} = project(lat, lon);
        used.push([x - 6, x + 6, y - 6, y + 6]);
      }
    }
    // Reserve space for prefectural seats before considering other cities.
    for (const [first, lat, lon, english, ja, region, prefecture] of prefectureLabels) {
      if (first > zoom) break;
      const wide = japanese ? prefecture : region;
      place(lat, lon, zoom <= 8 ? wide : (japanese ? ja : english), true);
    }
    for (const [first, lat, lon, english, ja] of cityLabels) {
      if (first > zoom) break;
      place(lat, lon, (japanese && ja) || english, false);
    }
    function place(lat, lon, name, seat) {
      const point = project(lat, lon);
      const y = point.y;
      if (point.x < 0 || point.x > size.x || y < 12 || y > size.y - 12) return;
      const width = Math.ceil(measure.measureText(name).width);
      // Close seats such as Kyoto and Otsu can fit on opposite sides.
      const options = [point.x + 9];
      if (seat) options.push(point.x - width - 9);
      const x = options.find(left => left >= 0 && left + width <= size.x &&
        !used.some(([start, end, top, bottom]) => y + 10 > top && y - 10 < bottom &&
          left < end && left + width > start));
      if (x === undefined) return;
      used.push([x - 24, x + width + 24, y - 18, y + 18]);
      const label = L.DomUtil.create('span', 'city-name', pane);
      label.textContent = name;
      L.DomUtil.setPosition(label, map.containerPointToLayerPoint([x, y]));
    }
  }
  control.onclick = () => {
    control.setAttribute('aria-pressed', control.getAttribute('aria-pressed') !== 'true');
    refresh();
  };
  map.on('moveend resize', refresh);
  refresh();
}
