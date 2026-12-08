// v3 class-map viewer: pick a prediction, overlay its server-rendered PNG, 5-class legend with per-class toggles.
(async () => {
  const j = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error((await r.json()).detail || r.status); return r.json(); };
  const map = L.map("map").setView([31.5, 34.8], 8);
  const bm = await j("/api/basemaps");
  const b = bm.basemaps.find(x => x.id === bm.default) || bm.basemaps[0];
  if (b) L.tileLayer(b.url, { attribution: b.attribution, maxZoom: b.maxZoom || 19 }).addTo(map);
  const hidden = new Set();
  let overlay = null, current = null;

  function drawLegend(rows) {
    const el = document.getElementById("legend"); el.textContent = "";
    for (const r of rows) {
      const row = document.createElement("label"); row.className = "row";
      const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = !hidden.has(r.code);
      cb.onchange = () => { cb.checked ? hidden.delete(r.code) : hidden.add(r.code); show(current); };
      const sw = document.createElement("span"); sw.className = "sw"; sw.style.background = `rgb(${r.color.join(",")})`;
      row.append(cb, sw, document.createTextNode(r.name)); el.append(row);
    }
  }
  async function show(key) {
    if (!key) return;
    current = key;
    const v = await j("/api/class-maps/viewer?map=" + encodeURIComponent(key));
    const url = "/api/class-maps/render.png?map=" + encodeURIComponent(key) + (hidden.size ? "&hide=" + [...hidden].join(",") : "");
    if (overlay) map.removeLayer(overlay);
    overlay = L.imageOverlay(url, v.bounds, { opacity: 0.85 }).addTo(map);
    map.fitBounds(v.bounds);
  }
  drawLegend(await j("/api/legend"));
  const sel = document.getElementById("maps");
  const maps = await j("/api/class-maps");
  for (const m of maps) sel.add(new Option(`${m.run} · ${m.tile} · ${m.month}`, m.key));
  document.getElementById("empty").hidden = maps.length > 0;
  sel.onchange = () => show(sel.value);
  map.on("click", async (e) => {
    if (!current) return;
    const r = await j(`/api/class-maps/inspect?map=${encodeURIComponent(current)}&lat=${e.latlng.lat}&lng=${e.latlng.lng}`);
    document.getElementById("pixel").textContent = r.class ? `${r.class.name} (${r.class.code})` : (r.inside ? "no data" : "outside map");
  });
  if (maps.length) show(sel.value);
})().catch(e => { document.getElementById("pixel").textContent = String(e); });
