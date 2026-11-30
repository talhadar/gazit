/* Landcover Atlas front end: map, area, period and live plan preview. No build step, no framework. */
(() => {
  "use strict";

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const LABEL_MIN_ZOOM = 7;       // tile names for the whole grid from this zoom up; selected tiles always
  const PLAN_DEBOUNCE_MS = 250;
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };

  const state = {
    localClient: false,   // set by probeBrowse: folder browsing and Show in folder only work from the server machine
    aoi: null,            // normalised GeoJSON Feature (WGS84)
    plan: null,
    planSeq: 0,           // only the newest plan response is applied
    selected: new Set(),
    redundant: new Set(),
    confirmAbove: 20,
    drawing: false,
  };

  // ------------------------------------------------------------------ map
  const map = L.map("map", { zoomControl: true, worldCopyJump: false, preferCanvas: false })
    .setView([31.5, 35.5], 7);
  map.createPane("aoi").style.zIndex = 450;
  const gridRenderer = L.canvas({ padding: 0.5 });
  let baseLayer = null;
  let gridLayer = null;
  const basemapApi = { bar: null, choose: null, current: null, last: null, single: true };
  const viewer = { open: false };
  const tileCentres = [];       // {name, lat, lon}
  const labels = L.layerGroup().addTo(map);

  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function tileStyle(feature) {
    const name = feature.properties.tile;
    if (state.selected.has(name)) return { renderer: gridRenderer, color: css("--tile"), weight: 2, fillColor: css("--tile"), fillOpacity: 0.2, opacity: 0.95 };
    if (state.redundant.has(name)) return { renderer: gridRenderer, color: css("--redundant"), weight: 1.5, dashArray: "5 4", fillColor: css("--redundant"), fillOpacity: 0.06, opacity: 0.9 };
    return { renderer: gridRenderer, color: "#4b5a63", weight: 0.8, opacity: 0.45, fill: false };
  }

  async function loadGrid() {
    const gj = await (await fetch("/api/grid")).json();
    for (const f of gj.features) {
      const ring = f.geometry.type === "Polygon" ? f.geometry.coordinates[0] : f.geometry.coordinates[0][0];
      let x0 = 181, x1 = -181, y0 = 91, y1 = -91;
      for (const [x, y] of ring) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
      tileCentres.push({ name: f.properties.tile, lat: (y0 + y1) / 2, lon: (x0 + x1) / 2 });
    }
    gridLayer = L.geoJSON(gj, { style: tileStyle, interactive: false, renderer: gridRenderer }).addTo(map);
    refreshLabels();
  }

  function refreshLabels() {
    labels.clearLayers();
    const z = map.getZoom();
    const view = map.getBounds().pad(0.1);
    for (const t of tileCentres) {
      const sel = state.selected.has(t.name), red = state.redundant.has(t.name);
      if (z < LABEL_MIN_ZOOM && !sel && !red) continue;
      if (!view.contains([t.lat, t.lon])) continue;
      const icon = L.divIcon({ className: "", html: `<div class="tile-label${sel ? " sel" : red ? " red" : ""}"></div>`, iconSize: [0, 0] });
      const m = L.marker([t.lat, t.lon], { icon, interactive: false, keyboard: false });
      m.on("add", () => { m.getElement().firstChild.textContent = t.name; });
      labels.addLayer(m);
    }
  }
  map.on("moveend zoomend", refreshLabels);

  function restyleGrid() {
    if (gridLayer) gridLayer.setStyle(tileStyle);
    refreshLabels();
  }

  // ------------------------------------------------------------------ basemaps (config driven)
  async function loadBasemaps() {
    const cfg = await (await fetch("/api/basemaps")).json();
    const bar = $("basemaps");
    const layers = {};
    let failures = 0;
    for (const b of cfg.basemaps) {
      layers[b.id] = L.tileLayer(b.url, { attribution: b.attribution || "", maxZoom: b.maxZoom || 19, subdomains: b.subdomains || "abc" });
      layers[b.id].on("tileerror", () => { if (++failures > 3) $("offline").hidden = false; });
      layers[b.id].on("tileload", () => { failures = 0; $("offline").hidden = true; });
    }
    const choose = (id) => {
      if (baseLayer) { map.removeLayer(baseLayer); baseLayer = null; }
      baseLayer = layers[id].addTo(map).bringToBack();
      basemapApi.last = id;
      try { localStorage.setItem("basemap", id); } catch (_) { /* private mode */ }
      basemapApi.current = id;
      bar.querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.id === id)));
    };
    basemapApi.bar = bar; basemapApi.choose = choose; basemapApi.single = cfg.basemaps.length < 2;
    for (const b of cfg.basemaps) {
      const btn = el("button", "", b.name);
      btn.type = "button"; btn.dataset.id = b.id; btn.setAttribute("role", "radio");
      btn.addEventListener("click", () => choose(b.id));
      bar.appendChild(btn);
    }
    let first = cfg.default;
    try { const s = localStorage.getItem("basemap"); if (s && layers[s]) first = s; } catch (_) { /* ignore */ }
    if (first && layers[first]) choose(first);
    bar.hidden = cfg.basemaps.length < 2;
    if (!cfg.basemaps.length) $("offline").hidden = false;
  }

  map.on("mousemove", (e) => { $("coords").textContent = `${e.latlng.lat.toFixed(4)}°N  ${e.latlng.lng.toFixed(4)}°E  ·  z${map.getZoom()}`; });

  // ------------------------------------------------------------------ area
  let aoiLayer = null;

  function showError(id, msg) { const n = $(id); n.textContent = msg || ""; n.hidden = !msg; }

  function showWarnings(id, list) {
    const ul = $(id);
    ul.replaceChildren(...(list || []).map((w) => el("li", "", w)));
    ul.hidden = !(list && list.length);
  }

  async function postJSON(url, body) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    let data = null;
    try { data = await r.json(); } catch (_) { /* non-JSON error body */ }
    if (!r.ok) throw new Error((data && data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || `request failed (${r.status})`);
    return data;
  }

  async function setArea(geojson, { zoom }) {
    showError("area-error", "");
    let res;
    try { res = await postJSON("/api/aoi", geojson); }
    catch (e) { showError("area-error", e.message); return false; }
    state.aoi = res.aoi;
    if (aoiLayer) map.removeLayer(aoiLayer);
    aoiLayer = L.geoJSON(res.aoi, { pane: "aoi", interactive: false, style: { color: css("--accent"), weight: 2.5, fillColor: css("--accent"), fillOpacity: 0.12 } }).addTo(map);
    // on desktop the control panel floats over the left of the map: keep the area clear of it
    if (zoom) {
      const wide = window.innerWidth > 820;
      map.fitBounds(aoiLayer.getBounds(), { paddingTopLeft: [wide ? 440 : 60, 60], paddingBottomRight: [60, 60], maxZoom: 11 });
    }
    showWarnings("area-warnings", res.warnings);
    const [w, s, e, n] = res.bbox;
    const ro = $("area-readout");
    ro.textContent = `bbox  ${w.toFixed(3)}, ${s.toFixed(3)}  →  ${e.toFixed(3)}, ${n.toFixed(3)}`;
    ro.hidden = false;
    $("btn-clear").disabled = false;
    $("area-hint").hidden = true;
    schedulePlan();
    return true;
  }

  function clearArea() {
    state.aoi = null;
    if (aoiLayer) map.removeLayer(aoiLayer);
    aoiLayer = null;
    $("btn-clear").disabled = true;
    $("area-readout").hidden = true;
    $("area-hint").hidden = false;
    showWarnings("area-warnings", []);
    showError("area-error", "");
    schedulePlan();
  }

  $("btn-clear").addEventListener("click", clearArea);

  // rectangle drawing: press, drag, release
  let drawStart = null, drawRect = null;
  function setDrawing(on) {
    state.drawing = on;
    $("btn-draw").setAttribute("aria-pressed", String(on));
    $("map").classList.toggle("drawing", on);
    if (on) { map.dragging.disable(); map.doubleClickZoom.disable(); } else { map.dragging.enable(); map.doubleClickZoom.enable(); }
    if (!on && drawRect) { map.removeLayer(drawRect); drawRect = null; drawStart = null; }
  }
  $("btn-draw").addEventListener("click", () => setDrawing(!state.drawing));
  map.on("mousedown", (e) => {
    if (!state.drawing) return;
    drawStart = e.latlng;
    drawRect = L.rectangle([drawStart, drawStart], { pane: "aoi", color: css("--accent"), weight: 2, dashArray: "6 4", fillOpacity: 0.08, interactive: false }).addTo(map);
  });
  map.on("mousemove", (e) => { if (state.drawing && drawStart) drawRect.setBounds([drawStart, e.latlng]); });
  map.on("mouseup", async (e) => {
    if (!state.drawing || !drawStart) return;
    const a = drawStart, b = e.latlng;
    setDrawing(false);
    if (Math.abs(a.lat - b.lat) < 1e-5 || Math.abs(a.lng - b.lng) < 1e-5) { toast("Rectangle too small — drag across the map."); return; }
    const [x0, x1] = [Math.min(a.lng, b.lng), Math.max(a.lng, b.lng)];
    const [y0, y1] = [Math.min(a.lat, b.lat), Math.max(a.lat, b.lat)];
    await setArea({ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]] } }, { zoom: false });
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.drawing) setDrawing(false); });

  // place search: query -> inline list -> pick loads the boundary through the normal area path
  async function getJSON(url) {
    const r = await fetch(url);
    let data = null;
    try { data = await r.json(); } catch (_) { /* non-JSON error body */ }
    if (!r.ok) throw new Error((data && typeof data.detail === "string" && data.detail) || `request failed (${r.status})`);
    return data;
  }
  const placeList = $("place-results");
  let placeActive = -1, placePreview = null;
  const placeRows = () => Array.from(placeList.querySelectorAll("li.place"));
  function clearPlacePreview() { if (placePreview) { map.removeLayer(placePreview); placePreview = null; } }
  // dashed bbox of the highlighted candidate, in the area pane; never pans or zooms the map
  function previewPlace(c) {
    clearPlacePreview();
    if (!c || !c.bbox || c.bbox.length !== 4) return;
    const [x0, y0, x1, y1] = c.bbox;
    placePreview = L.rectangle([[y0, x0], [y1, x1]], { pane: "aoi", color: css("--accent"), weight: 2, dashArray: "6 4", fillOpacity: 0.06, interactive: false }).addTo(map);
  }
  function setPlaceActive(i) {
    const rows = placeRows();
    placeActive = rows.length && i >= 0 ? (i + rows.length) % rows.length : -1;
    rows.forEach((li, k) => {
      const on = k === placeActive;
      li.classList.toggle("active", on);
      li.setAttribute("aria-selected", String(on));
    });
    const q = $("place-q");
    if (placeActive >= 0) {
      rows[placeActive].scrollIntoView({ block: "nearest" });
      q.setAttribute("aria-activedescendant", rows[placeActive].id);
      previewPlace(rows[placeActive]._cand);
    } else { q.removeAttribute("aria-activedescendant"); clearPlacePreview(); }
  }
  function closePlaces() {
    placeList.hidden = true; placeList.replaceChildren();
    placeActive = -1; clearPlacePreview();
    const q = $("place-q"); q.removeAttribute("aria-activedescendant"); q.setAttribute("aria-expanded", "false");
  }
  // the folder-name rule allows ASCII letters, digits and ._- only, so a Hebrew-only name falls back to the OSM ref
  const safeName = (s) => String(s).trim().replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "").slice(0, 80);
  function placeRow(c) {
    const li = el("li", "place");
    li._cand = c; li.id = `place-opt-${c.osm_ref}`; li.setAttribute("role", "option"); li.setAttribute("aria-selected", "false");
    const head = el("div", "pl-head");
    head.append(el("span", "pl-en", c.name_en));
    if (c.type) head.append(el("span", "pl-type", c.type));
    if (c.point) head.append(el("span", "pl-type pl-out", "point only"));
    if (c.in_coverage === false) head.append(el("span", "pl-type pl-out", "outside coverage"));
    li.append(head);
    if (c.name_he) { const he = el("div", "pl-he", c.name_he); he.lang = "he"; he.dir = "rtl"; li.append(he); }
    if (c.parents && c.parents.length) li.append(el("div", "pl-parents", c.parents.join(", ")));
    li.addEventListener("click", () => pickPlace(c));
    li.addEventListener("mouseenter", () => setPlaceActive(placeRows().indexOf(li)));
    return li;
  }
  // jump to a candidate right away, whether or not its boundary loads or is accepted as an area
  function flyToPlace(c) {
    if (!c || !c.bbox || c.bbox.length !== 4) return;
    const [x0, y0, x1, y1] = c.bbox;
    const wide = window.innerWidth > 820;
    map.flyToBounds([[y0, x0], [y1, x1]], { paddingTopLeft: [wide ? 440 : 60, 60], paddingBottomRight: [60, 60], maxZoom: 14, duration: 0.8 });
  }
  async function pickPlace(c) {
    closePlaces();
    showError("place-error", "");
    flyToPlace(c);
    let feat;
    try { feat = await getJSON(`/api/places/boundary/${encodeURIComponent(c.osm_ref)}`); }
    catch (e) { showError("place-error", e.message); return; }
    if (!(await setArea(feat, { zoom: false }))) return;
    const via = feat.properties && feat.properties.via_name;
    if (via) showError("place-error", `OpenStreetMap has only a point for ${c.name_en}. Using the outline of "${via}"${feat.properties.name_match ? "" : " (closest match, check it)"}.`);
    const nm = $("in-name");
    if (!nm.value.trim()) { nm.value = safeName(c.name_en) || c.osm_ref; nm.dispatchEvent(new Event("input", { bubbles: true })); }
  }
  placeList.addEventListener("mouseleave", () => setPlaceActive(-1));
  $("place-q").addEventListener("keydown", (e) => {
    const open = !placeList.hidden && placeRows().length > 0;
    if (e.key === "Escape" && !placeList.hidden) { e.preventDefault(); closePlaces(); }
    else if (open && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault();
      setPlaceActive(placeActive < 0 ? (e.key === "ArrowDown" ? 0 : -1 + placeRows().length) : placeActive + (e.key === "ArrowDown" ? 1 : -1));
    } else if (open && e.key === "Enter" && placeActive >= 0) {
      e.preventDefault(); pickPlace(placeRows()[placeActive]._cand);
    }
  });
  $("place-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("place-q").value.trim();
    if (!q) return;
    showError("place-error", "");
    closePlaces();
    $("place-go").disabled = true;
    try {
      const { candidates } = await getJSON(`/api/places/search?q=${encodeURIComponent(q)}`);
      placeList.replaceChildren(...(candidates.length
        ? candidates.map(placeRow)
        : [el("li", "none", "No outlined areas match — try a larger place, or draw/upload the area.")]));
      placeList.hidden = false;
      $("place-q").setAttribute("aria-expanded", "true");
    } catch (err) { closePlaces(); showError("place-error", err.message); }
    finally { $("place-go").disabled = false; }
  });

  // upload / drop
  async function readFile(file) {
    showError("area-error", "");
    let obj;
    try { obj = JSON.parse(await file.text()); }
    catch (_) { showError("area-error", `${file.name}: not valid JSON`); return; }
    await setArea(obj, { zoom: true });
  }
  $("file-aoi").addEventListener("change", async (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) await readFile(f); });
  $("btn-upload").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file-aoi").click(); } });
  let dragDepth = 0;
  const isFileDrag = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  // a drop is for the stats polygon only with the viewer open on the Statistics tab; elsewhere it sets the job area
  const dropsOnPolygon = () => viewer.open && !$("view-stats").hidden;
  window.addEventListener("dragenter", (e) => { if (isFileDrag(e)) { dragDepth++; $("dropveil").hidden = false; } });
  window.addEventListener("dragleave", (e) => { if (isFileDrag(e) && --dragDepth <= 0) { dragDepth = 0; $("dropveil").hidden = true; } });
  window.addEventListener("dragover", (e) => { if (isFileDrag(e)) e.preventDefault(); });
  window.addEventListener("drop", async (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault(); dragDepth = 0; $("dropveil").hidden = true;
    const f = e.dataTransfer.files[0];
    if (!f) return;
    if (dropsOnPolygon()) await loadPolygon(f); else await readFile(f);
  });

  // ------------------------------------------------------------------ name + dates
  function slug(s) {   // mirrors landcover.aoi.safe_name for the live preview; the server's answer wins
    return s.trim().replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "").slice(0, 80);
  }
  function updateNamePreview() {
    const raw = $("in-name").value, s = slug(raw);
    $("name-safe").textContent = raw.trim() ? (s ? `folder: ${s}` : "no usable characters") : "";
  }
  $("in-name").addEventListener("input", () => { updateNamePreview(); schedulePlan(); });
  // End month: year 2020..now, month Jan..Dec (months after today disabled); default is the last full month.
  const FIRST_YEAR = 2020;
  const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const now = new Date(), nowY = now.getFullYear(), nowM = now.getMonth() + 1;
  const endYear = $("in-end-year"), endMonth = $("in-end-month");
  for (let y = FIRST_YEAR; y <= nowY; y++) endYear.append(new Option(String(y), String(y)));
  MONTH_NAMES.forEach((n, i) => endMonth.append(new Option(n, String(i + 1))));
  function syncMonthOptions() {
    const cur = Number(endYear.value) === nowY;
    for (const o of endMonth.options) o.disabled = cur && Number(o.value) > nowM;
    if (endMonth.selectedOptions[0] && endMonth.selectedOptions[0].disabled) endMonth.value = String(nowM);
  }
  {
    const last = nowM === 1 ? [nowY - 1, 12] : [nowY, nowM - 1];     // last full calendar month
    endYear.value = String(Math.max(FIRST_YEAR, last[0]));
    endMonth.value = String(last[1]);
    syncMonthOptions();
  }
  endYear.addEventListener("change", () => { syncMonthOptions(); schedulePlan(); });
  endMonth.addEventListener("change", schedulePlan);
  const endValue = () => `${endYear.value}-${String(endMonth.value).padStart(2, "0")}`;
  function everyMonths() {
    const r = document.querySelector('input[name="cadence"]:checked');
    return r ? Number(r.value) : 12;
  }
  for (const r of document.querySelectorAll('input[name="cadence"]')) r.addEventListener("change", schedulePlan);

  // ------------------------------------------------------------------ plan (always fresh)
  let planTimer = null;
  function schedulePlan() {
    state.planSeq++;               // anything in flight is now stale
    $("in-confirm").checked = false;
    updateStart();
    clearTimeout(planTimer);
    if (!state.aoi) { renderPlan(null); return; }
    $("plan-block").classList.add("stale");
    $("plan-busy").hidden = false;
    planTimer = setTimeout(fetchPlan, PLAN_DEBOUNCE_MS);
  }

  async function fetchPlan() {
    const seq = ++state.planSeq;
    const body = { aoi: state.aoi, end: endValue(), every_months: everyMonths(), name: $("in-name").value.trim() || null };
    let plan;
    try {
      plan = await postJSON("/api/plan", body);
    } catch (e) {
      if (seq !== state.planSeq) return;
      console.error("plan request failed", e);
      showError("date-error", e.message || String(e));
      renderPlan(null, { keepError: true });
      return;
    }
    if (seq !== state.planSeq) return;
    try {
      showError("date-error", "");
      renderPlan(plan);
    } catch (e) {
      // a rendering problem must never leave the form dead: show it and keep the plan usable
      console.error("plan render failed", e);
      state.plan = plan;
      $("plan-block").classList.remove("stale");
      $("plan-busy").hidden = true;
      showError("date-error", `Could not draw the plan: ${e.message || e}`);
      updateStart();
    }
  }

  function renderMonths(months) {
    const box = $("months");
    box.replaceChildren();
    let year = null;
    for (const m of months || []) {
      if (m.year !== year) { year = m.year; box.appendChild(el("div", "yr", String(year))); }
      const c = el("span", "chip" + (m.future ? " future" : ""), MONTHS[m.month - 1]);
      c.title = m.future ? "in the future — no data yet" : `${MONTHS[m.month - 1]} ${m.year}`;
      box.appendChild(c);
    }
  }

  function renderMatrix(plan) {
    const t = $("matrix");
    t.replaceChildren();
    const months = plan.months;
    const head1 = el("tr"), head2 = el("tr");
    head1.appendChild(el("th")); head2.appendChild(el("th"));
    const years = [];
    for (const m of months) { const last = years[years.length - 1]; if (last && last.y === m.year) last.n++; else years.push({ y: m.year, n: 1 }); }
    for (const y of years) { const th = el("th", "yr", String(y.y)); th.colSpan = y.n; head1.appendChild(th); }
    for (const m of months) head2.appendChild(el("th", "", MONTHS[m.month - 1]));
    t.append(head1, head2);
    const by = new Map(plan.composites.map((c) => [`${c.tile}|${c.year}|${c.month}`, c.status]));
    for (const tile of plan.tiles.selected) {
      const tr = el("tr");
      tr.appendChild(el("th", "tile", tile.tile));
      for (const m of months) {
        const st = by.get(`${tile.tile}|${m.year}|${m.month}`) || "future";
        const td = el("td"); const c = el("i", `cell ${st}`);
        td.title = `${tile.tile} · ${MONTHS[m.month - 1]} ${m.year} · ${st === "to_download" ? "to build" : st}`;
        td.appendChild(c); tr.appendChild(td);
      }
      t.appendChild(tr);
    }
  }

  function renderPlan(plan, { keepError = false } = {}) {
    state.plan = plan;
    $("plan-block").classList.remove("stale");
    $("plan-busy").hidden = true;
    if (!keepError) showError("date-error", "");
    state.selected = new Set(plan ? plan.tiles.selected.map((t) => t.tile) : []);
    state.redundant = new Set(plan ? plan.tiles.redundant.map((t) => t.tile) : []);
    restyleGrid();
    renderMonths(plan ? plan.months : []);
    $("plan-empty").hidden = !!plan;
    $("plan-body").hidden = !plan;
    if (!plan) { updateStart(); return; }

    $("plan-summary").textContent = plan.summary_text;
    $("fact-proj").textContent = `EPSG:${plan.projection.epsg} · ${plan.projection.resolution_m} m`;
    $("fact-tiles").textContent = plan.tiles.selected.map((t) => t.tile).join("  ") || "none";
    showWarnings("plan-warnings", plan.warnings);
    renderMatrix(plan);
    const red = plan.tiles.redundant.map((t) => t.tile);
    const note = $("redundant-note");
    note.textContent = red.length ? `Not downloaded (overlap only): ${red.join(", ")}` : "";
    note.hidden = !red.length;
    state.confirmAbove = plan.confirm_above;
    $("confirm-limit").textContent = plan.confirm_above;
    $("confirm-count").textContent = plan.summary.to_build;
    $("confirm").hidden = !plan.needs_confirmation;
    if (plan.name) { $("name-safe").textContent = `folder: ${plan.name}`; }
    updateStart();
  }
  $("in-confirm").addEventListener("change", updateStart);

  // ------------------------------------------------------------------ start gate
  function startAllowed() {
    const p = state.plan;
    if (!p || $("plan-block").classList.contains("stale")) return "";
    if (p.summary.composites === 0) return "Nothing to build: every month is in the future.";
    if (p.needs_confirmation && !$("in-confirm").checked) return "Confirm the large plan first.";
    if (!$("in-model").value) return "No trained model found in the runs folder.";
    if (p.summary.to_build > 0 && state.cred && state.cred.state === "bad") return "Fix the credentials first.";
    if (p.summary.to_build > 0 && state.cred && state.cred.state === "busy") return "Checking credentials…";
    return null;   // null = allowed
  }
  function updateStart() {
    const why = startAllowed();
    $("btn-start").disabled = why !== null;
    $("start-hint").textContent = why || "";
  }
  $("btn-start").addEventListener("click", async () => {
    if (startAllowed() !== null) return;
    const btn = $("btn-start");
    btn.disabled = true;
    try {
      const job = await postJSON("/api/jobs", {
        aoi: state.aoi, end: endValue(), every_months: everyMonths(),
        name: $("in-name").value.trim() || null, model: $("in-model").value,
        refine: $("in-refine").checked && !$("in-refine").disabled,
        keep_composites: $("in-keep").checked,
        profile: $("in-profile").value || null, confirmed: $("in-confirm").checked,
        output_dir: outputDirValue(),
      });
      toast(`Queued ${job.name}${job.queue_position ? ` · position ${job.queue_position}` : ""}`);
      showTab("jobs");
      openJob(job.id);
      await pollJobs();
    } catch (e) {
      showError("date-error", e.message);
      toast(e.message);
    } finally {
      updateStart();
    }
  });

  // ------------------------------------------------------------------ results folder (remembered between sessions)
  let defaultOutput = "";
  const outputDirValue = () => {      // null = "use the default", which is also what the pre-filled default means
    const v = $("in-output-dir").value.trim();
    return !v || v === defaultOutput ? null : v;
  };
  function updateOutputReset() {
    $("btn-output-reset").hidden = !defaultOutput || $("in-output-dir").value.trim() === defaultOutput;
  }
  async function loadSettings() {
    try {
      const s = await (await fetch("/api/settings")).json();
      defaultOutput = s.default_output_parent || "";
      fb.bucket = s.s3_bucket || null;
      const input = $("in-output-dir");
      if (!input.value.trim()) input.value = s.last_output_parent || defaultOutput;   // never clobber what was typed
    } catch (_) { /* no settings: the field stays empty and submits as default */ }
    updateOutputReset();
    probeBrowse();
  }
  $("in-output-dir").addEventListener("input", updateOutputReset);
  $("btn-output-reset").addEventListener("click", () => {
    $("in-output-dir").value = defaultOutput;
    updateOutputReset();
  });

  // ------------------------------------------------------------------ folder browser dialog (local clients only)
  const fb = { cur: null, parent: null, seq: 0, opener: null, place: "local", bucket: null, s3Prefix: "" };
  const fbEl = $("fb");
  async function fbLoad(path) {
    const seq = ++fb.seq;
    const q = path ? `?path=${encodeURIComponent(path)}` : "";
    let r, data = null;
    try { r = await fetch(`/api/fs/dirs${q}`); data = await r.json(); }
    catch (_) { if (seq === fb.seq) fbError("Could not reach the server."); return null; }
    if (seq !== fb.seq) return null;
    if (r.status === 403) { fbClose(); setPickerMode(false); toast("Folder browsing is only available on the server machine."); return null; }
    if (!r.ok) { fbError((data && data.detail) || `request failed (${r.status})`); return null; }
    fb.cur = data.path; fb.parent = data.parent;
    $("fb-path").textContent = data.path; $("fb-path").title = data.path;
    $("fb-use").disabled = !!data.error;
    fbError(data.error || "");
    const short = $("fb-short");
    short.replaceChildren(...data.shortcuts.map((s) => {
      const b = el("button", "fb-sc", s.label);
      b.type = "button"; b.title = s.path;
      b.classList.toggle("on", s.path === data.path);
      b.addEventListener("click", () => fbLoad(s.path));
      return b;
    }));
    const list = $("fb-list");
    const rows = [];
    const join = (name) => data.path.replace(/[\\/]+$/, "") + (data.path.includes("\\") ? "\\" : "/") + name;
    if (data.parent) {
      const li = el("li"); const b = el("button", "fb-row up", "..  parent folder");
      b.type = "button"; b.addEventListener("click", () => fbLoad(data.parent));
      li.append(b); rows.push(li);
    }
    data.dirs.forEach((name) => {
      const li = el("li"); const b = el("button", "fb-row");
      const ic = el("i", "fb-ico"); ic.setAttribute("aria-hidden", "true");
      b.append(ic, el("span", null, name)); b.type = "button";
      b.addEventListener("click", () => fbLoad(join(name)));
      li.append(b); rows.push(li);
    });
    if (!data.dirs.length && !data.error) { const li = el("li", "fb-empty", "No subfolders here."); rows.push(li); }
    list.replaceChildren(...rows);
    list.scrollTop = 0;
    return data;
  }
  async function fbLoadS3(prefix) {
    const seq = ++fb.seq;
    let r, data = null;
    try { r = await fetch(`/api/s3/dirs?prefix=${encodeURIComponent(prefix || "")}`); data = await r.json(); }
    catch (_) { if (seq === fb.seq) fbError("Could not reach the server."); return null; }
    if (seq !== fb.seq) return null;
    if (r.status === 403) { fbClose(); setPickerMode(false); toast("Folder browsing is only available on the server machine."); return null; }
    if (!r.ok) { fbError((data && data.detail) || `request failed (${r.status})`); return null; }
    fb.cur = data.uri; fb.s3Prefix = data.prefix; fb.parent = data.parent;
    $("fb-path").textContent = data.uri; $("fb-path").title = data.uri;
    $("fb-use").disabled = !!data.error;
    fbError(data.error || "");
    $("fb-short").replaceChildren();
    const rows = [];
    if (data.parent !== null) {
      const li = el("li"); const b = el("button", "fb-row up", "..  parent folder");
      b.type = "button"; b.addEventListener("click", () => fbLoadS3(data.parent));
      li.append(b); rows.push(li);
    }
    data.dirs.forEach((name) => {
      const li = el("li"); const b = el("button", "fb-row");
      const ic = el("i", "fb-ico"); ic.setAttribute("aria-hidden", "true");
      b.append(ic, el("span", null, name)); b.type = "button";
      b.addEventListener("click", () => fbLoadS3(data.prefix ? `${data.prefix}/${name}` : name));
      li.append(b); rows.push(li);
    });
    if (!data.dirs.length && !data.error) rows.push(el("li", "fb-empty", "No folders here. Use this one, or make a new folder."));
    $("fb-list").replaceChildren(...rows);
    $("fb-list").scrollTop = 0;
    return data;
  }
  function fbSetPlace(place) {
    fb.place = place;
    for (const [id, p] of [["fb-pl-local", "local"], ["fb-pl-s3", "s3"]]) {
      $(id).classList.toggle("on", p === place); $(id).setAttribute("aria-selected", String(p === place));
    }
    fbNewClose();
    $("fb-short").hidden = place === "s3";
  }
  async function fbSwitch(place) {
    if (place === fb.place) return;
    fbSetPlace(place);
    if (place === "s3") await fbLoadS3("");
    else await fbLoad(null);
  }
  $("fb-pl-local").addEventListener("click", () => fbSwitch("local"));
  $("fb-pl-s3").addEventListener("click", () => fbSwitch("s3"));
  function fbError(msg) { const e = $("fb-err"); e.textContent = msg; e.hidden = !msg; }
  function fbNewError(msg) { const e = $("fb-new-err"); e.textContent = msg; e.hidden = !msg; }
  function fbNewClose() { $("fb-new").hidden = true; $("fb-mk").hidden = false; fbNewError(""); $("fb-new-name").value = ""; }
  function fbClose() {
    fbEl.hidden = true; fbNewClose(); fb.seq++;
    if (fb.opener) fb.opener.focus();
  }
  async function fbOpen() {
    try { await fbOpenInner(); } catch (err) { toast(`Folder dialog failed: ${err && err.message || err}`); throw err; }
  }
  async function fbOpenInner() {
    fb.opener = $("btn-output-browse");
    const typed = $("in-output-dir").value.trim();
    fbEl.hidden = false; fbNewClose();
    $("fb-places").hidden = !fb.bucket;
    const m = fb.bucket && /^s3:\/\/([^/]+)\/?(.*)$/.exec(typed);
    fbSetPlace(m && m[1] === fb.bucket ? "s3" : "local");
    let d = null;
    if (fb.place === "s3") d = await fbLoadS3(m[2].replace(/\/+$/, ""));
    else d = typed && !typed.startsWith("s3://") ? await fbLoad(typed) : null;
    if (!d && !fbEl.hidden) d = await (fb.place === "s3" ? fbLoadS3("") : fbLoad(null));   // typed path was relative or unusable: start at home
    if (d && typed && d.error) { /* the field's folder does not exist yet: the dialog shows why, user can go up */ }
    $("fb-use").focus();
  }
  $("btn-output-browse").addEventListener("click", fbOpen);
  // On the server machine the field is a picker: read-only, and clicking it (or Enter/Space) opens the dialog.
  $("in-output-dir").addEventListener("click", () => { if ($("in-output-dir").readOnly) fbOpen(); });
  $("in-output-dir").addEventListener("keydown", (e) => {
    if ($("in-output-dir").readOnly && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); fbOpen(); }
  });
  function setPickerMode(on) {
    const i = $("in-output-dir");
    i.readOnly = on; i.classList.toggle("picker", on);
    i.title = on ? "Click to choose a folder" : "";
  }
  $("fb-cancel").addEventListener("click", fbClose);
  $("fb-x").addEventListener("click", fbClose);
  fbEl.addEventListener("mousedown", (e) => { if (e.target === fbEl) fbClose(); });
  $("fb-use").addEventListener("click", () => {
    if (!fb.cur) return;
    $("in-output-dir").value = fb.cur;
    updateOutputReset();
    fbClose();
  });
  $("fb-mk").addEventListener("click", () => { $("fb-new").hidden = false; $("fb-mk").hidden = true; $("fb-new-name").focus(); });
  $("fb-new-cancel").addEventListener("click", () => { fbNewClose(); $("fb-mk").focus(); });
  $("fb-new").addEventListener("submit", async (e) => {
    e.preventDefault();
    fbNewError("");
    try {
      if (fb.place === "s3") {
        const r = await postJSON("/api/s3/mkdir", { prefix: fb.s3Prefix, name: $("fb-new-name").value });
        fbNewClose();
        await fbLoadS3(r.prefix);          // an implicit prefix: it shows as empty until results land in it
      } else {
        const r = await postJSON("/api/fs/mkdir", { parent: fb.cur, name: $("fb-new-name").value });
        fbNewClose();
        await fbLoad(r.path);
      }
    } catch (err) { fbNewError(err.message); }
  });
  document.addEventListener("keydown", (e) => {
    if (fbEl.hidden) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); fbClose(); }
    else if (e.key === "Tab") {         // keep focus inside the dialog
      const f = [...fbEl.querySelectorAll("button, input")].filter((n) => !n.disabled && n.offsetParent !== null);
      if (!f.length) return;
      const first = f[0], last = f[f.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    }
  }, true);
  async function probeBrowse() {      // 403 = server not reached from this machine: keep the plain text box
    try {
      const r = await fetch("/api/fs/dirs?path=" + encodeURIComponent(defaultOutput || ""));
      state.localClient = r.ok;
      setPickerMode(r.ok);
      document.querySelectorAll(".job-path .btn-mini:last-child:not([data-s3])").forEach((b) => { b.hidden = !r.ok; });
    } catch (_) { setPickerMode(false); }
  }

  // ------------------------------------------------------------------ model + credentials
  const fmtPct = (v) => (v == null ? "n/a" : `${(v * 100).toFixed(1)}%`);
  let models = [];

  function renderModelInfo() {
    const m = models.find((x) => x.id === $("in-model").value);
    $("model-info").textContent = m ? `trained ${m.created.slice(0, 10)} · accuracy ${fmtPct(m.accuracy)} · macro-F1 ${fmtPct(m.macro_f1)}` : "";
    const r = m && m.refinement;
    const cb = $("in-refine");
    cb.disabled = !r;
    if (!r) cb.checked = false;       // never carry an opt-in over to a model it does not fit
    $("refine-row").classList.toggle("off", !r);
    $("refine-info").textContent = r
      ? `adds building + other human-made · accuracy ${fmtPct(r.accuracy)}, macro-F1 ${fmtPct(r.macro_f1)}${r.passed_gate ? "" : ` (below the ${fmtPct(r.gate_macro_f1)} target)`}`
      : "No refinement run names this model as its parent.";
  }

  async function loadModels() {
    try {
      models = (await (await fetch("/api/models")).json()).models;
    } catch (_) { models = []; }
    const sel = $("in-model");
    sel.replaceChildren(...models.map((m, i) => {
      const o = el("option", "", `${m.id}${i === 0 ? "  · newest" : ""}`);
      o.value = m.id; return o;
    }));
    if (!models.length) { const o = el("option", "", "no trained models found"); o.value = ""; sel.appendChild(o); }
    sel.disabled = !models.length;
    renderModelInfo(); updateStart();
  }
  $("in-model").addEventListener("change", () => { renderModelInfo(); updateStart(); });

  function setCred(stateName, text) {
    state.cred = { state: stateName };
    const n = $("cred-status");
    n.dataset.state = stateName;
    n.lastChild.textContent = text;
    updateStart();
  }
  let credSeq = 0;
  async function checkCreds() {
    const seq = ++credSeq;
    setCred("busy", "Checking credentials…");
    try {
      const r = await postJSON("/api/credentials/check", { profile: $("in-profile").value || null });
      if (seq !== credSeq) return;
      setCred(r.ok ? "ok" : "bad", r.message);
    } catch (e) {
      if (seq === credSeq) setCred("bad", e.message);
    }
  }

  async function loadProfiles() {
    let p = { profiles: [], env_credentials: false, default: null };
    try { p = await (await fetch("/api/profiles")).json(); } catch (_) { /* server down: health() says so */ }
    const sel = $("in-profile");
    const opts = [];
    if (p.env_credentials || !p.profiles.length) opts.push(["", p.env_credentials ? "environment variables" : "environment variables (none set)"]);
    for (const name of p.profiles) opts.push([name, name]);
    sel.replaceChildren(...opts.map(([v, t]) => { const o = el("option", "", t); o.value = v; return o; }));
    let pick = p.default && p.profiles.includes(p.default) ? p.default : (p.env_credentials ? "" : (p.profiles[0] || ""));
    try { const s = localStorage.getItem("profile"); if (s !== null && opts.some(([v]) => v === s)) pick = s; } catch (_) { /* ignore */ }
    sel.value = pick;
    checkCreds();
  }
  $("in-profile").addEventListener("change", () => {
    try { localStorage.setItem("profile", $("in-profile").value); } catch (_) { /* ignore */ }
    checkCreds();
  });

  // ------------------------------------------------------------------ tabs
  const TABS = ["plan", "jobs", "stats"];
  function showTab(which) {
    if (!TABS.includes(which)) which = "plan";
    for (const t of TABS) {
      $(`view-${t}`).hidden = t !== which;
      $(`tab-${t}`).setAttribute("aria-selected", String(t === which));
    }
    if (which === "jobs") pollJobs();
    if (which === "stats" && !pk.loaded) loadClassMaps();
    try { localStorage.setItem("tab", which); } catch (_) { /* ignore */ }
  }
  for (const t of TABS) $(`tab-${t}`).addEventListener("click", () => showTab(t));

  // ------------------------------------------------------------------ jobs (server owns them; the page just mirrors)
  const ACTIVE = new Set(["queued", "running"]);
  const MONTH_LABEL = { downloading: "downloading", ready: "ready", classifying: "classifying", running: "classifying" };
  const jobView = new Map();      // id -> { li, details, log, offset, timer, data }
  let jobsTimer = null;

  function openJob(id) { const v = jobView.get(id); if (v) v.details.open = true; else state.openNext = id; }

  function jobAge(iso) {
    if (!iso) return "";
    const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
    if (s < 90) return "just now";
    if (s < 5400) return `${Math.round(s / 60)} min ago`;
    if (s < 129600) return `${Math.round(s / 3600)} h ago`;
    return new Date(iso).toLocaleDateString();
  }

  const hasResult = (m) => (m.status === "done" || m.status === "partial") && m.outputs && m.outputs.class_map;

  function buildJob(j) {
    const li = el("li", "job");
    const details = el("details");
    const sum = el("summary");
    const top = el("div", "job-top"); top.append(el("span", "job-name"), el("span", "pill"));
    sum.append(top, el("div", "job-meta"), el("div", "strip"));
    const body = el("div", "job-body");
    const outdir = el("div", "job-outdir mono");
    const pathRow = el("div", "job-path");
    const copy = el("button", "btn btn-mini", "Copy"); copy.type = "button"; copy.title = "Copy the results folder path";
    const reveal = el("button", "btn btn-mini", "Show in folder"); reveal.type = "button"; reveal.hidden = !state.localClient;
    reveal.title = "Open the results folder in your file manager";
    pathRow.append(outdir, copy, reveal);
    const actions = el("div", "job-actions");
    const cancel = el("button", "btn btn-danger", "Cancel"); cancel.type = "button";
    const resume = el("button", "btn", "Resume"); resume.type = "button";
    const view = el("button", "btn btn-view", "View results"); view.type = "button"; view.hidden = true;
    const analyse = el("button", "btn btn-analyse", "Analyse"); analyse.type = "button"; analyse.hidden = true;
    analyse.title = "Open this job's area in the Statistics tab with its finished months ticked";
    actions.append(view, analyse, cancel, resume);
    const rows = el("ul", "mrows");
    const head = el("div", "log-head"); head.append(el("span", "", "Log"), el("span", "live"));
    const log = el("pre", "logbox"); log.tabIndex = 0;
    body.append(pathRow, actions, rows, head, log);
    details.append(sum, body);
    li.appendChild(details);
    const v = { li, details, outdir, pathRow, copy, reveal, log, offset: 0, timer: null, data: j, cancel, resume, rows, head, view, analyse };
    view.addEventListener("click", () => openViewer(v.data.id));
    analyse.addEventListener("click", () => analyseJob(v.data));
    copy.addEventListener("click", () => copyPath(v));
    reveal.addEventListener("click", () => revealFolder(v));
    cancel.addEventListener("click", () => jobAction(v.data.id, "cancel"));
    resume.addEventListener("click", () => jobAction(v.data.id, "resume"));
    details.addEventListener("toggle", () => { if (details.open) { pollLog(v); } else { clearTimeout(v.timer); v.timer = null; } });
    return v;
  }

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; }
    catch (_) {                          // clipboard API needs a secure context: fall back to a hidden textarea
      const t = el("textarea"); t.value = text; t.style.cssText = "position:fixed;opacity:0";
      document.body.append(t); t.select();
      let ok = false; try { ok = document.execCommand("copy"); } catch (_e) { /* blocked */ }
      t.remove();
      if (!ok) toast("Could not copy. Select the text and copy it by hand.");
      return ok;
    }
  }
  async function copyPath(v) {
    const path = v.data.output_dir;
    if (!path || !(await copyText(path))) return;
    v.copy.textContent = "Copied"; clearTimeout(v.copyTimer);
    v.copyTimer = setTimeout(() => { v.copy.textContent = "Copy"; }, 1600);
  }

  async function revealFolder(v) {
    const r = await fetch(`/api/jobs/${encodeURIComponent(v.data.id)}/reveal`, { method: "POST" }).catch(() => null);
    if (!r) { toast("Server unreachable."); return; }
    if (r.ok) {
      let d = null; try { d = await r.json(); } catch (_) { /* no body */ }
      if (d && d.opened === false && d.uri) { await copyText(d.uri); toast(`S3 results are not on this machine. Copied ${d.uri}`); }
      return;
    }
    if (r.status === 403) { state.localClient = false; document.querySelectorAll(".job-path .btn-mini:last-child:not([data-s3])").forEach((b) => { b.hidden = true; }); toast("Show in folder is only available on the server machine."); return; }
    if (r.status === 404) { v.outdir.classList.add("missing"); toast("folder not found"); pollJobs(); return; }
    let d = null; try { d = await r.json(); } catch (_) { /* no body */ }
    toast((d && d.detail) || `request failed (${r.status})`);
  }

  async function jobAction(id, what) {
    try { await postJSON(`/api/jobs/${encodeURIComponent(id)}/${what}`, {}); }
    catch (e) { toast(e.message); }
    pollJobs();
  }

  const CADENCE_LABELS = { 1: "Monthly", 6: "Every 6 months", 12: "Yearly" };
  const jobMonth = (m) => `${MONTHS[m.month - 1]} ${m.year}`;
  function cadenceSummary(j, months) {
    const span = months.length ? ` · ${jobMonth(months[0])} → ${jobMonth(months[months.length - 1])}` : "";
    return `${CADENCE_LABELS[j.every_months] || `Every ${j.every_months} months`}${span} · ${months.length} months`;
  }

  function paintJob(v, j) {
    v.data = j;
    const q = j.queue_position ? ` · queue #${j.queue_position}` : "";
    v.li.dataset.status = j.status;
    v.li.querySelector(".job-name").textContent = j.name;
    const pill = v.li.querySelector(".pill");
    pill.textContent = j.status; pill.dataset.s = j.status;
    const months = j.months || [];
    const done = months.filter((m) => m.status === "done" || m.status === "partial").length;
    const attn = months.filter((m) => m.attention).length;
    const meta = [j.every_months ? cadenceSummary(j, months) : `${done}/${months.length} months`, j.model ? j.model.id : "no model", (j.options && j.options.refine) ? "refined" : null,
      j.months_mode === "endpoints" ? "start & end" : null, attn ? `${attn} need attention` : null, jobAge(j.created) + q].filter(Boolean);
    v.li.querySelector(".job-meta").replaceChildren(...meta.map((t) => el("span", "", t)));
    v.outdir.textContent = j.output_dir ? `Results: ${j.output_dir}` + (j.output_exists === false ? " — folder not found" : "") : "";
    v.outdir.classList.toggle("missing", j.output_exists === false);
    v.outdir.title = j.output_dir || "";
    v.pathRow.classList.toggle("empty", !j.output_dir);
    v.copy.hidden = !j.output_dir;
    const onS3 = !!j.output_dir && j.output_dir.startsWith("s3://");
    v.reveal.textContent = onS3 ? "Copy S3 URI" : "Show in folder";
    v.reveal.title = onS3 ? "Copy the s3:// location of the results" : "Open the results folder in your file manager";
    v.reveal.toggleAttribute("data-s3", onS3);
    v.reveal.hidden = !j.output_dir || (!onS3 && !state.localClient);
    v.li.title = j.output_dir || "";
    v.li.querySelector(".strip").replaceChildren(...months.map((m) => {
      const i = el("i"); i.dataset.s = m.status; if (m.attention) i.dataset.attn = "1";
      i.title = `${MONTHS[m.month - 1]} ${m.year} · ${m.status}${m.reason ? ` — ${m.reason}` : ""}${m.attention ? " · over 20% unclean or missing" : ""}`;
      return i;
    }));
    v.view.hidden = !months.some(hasResult);
    v.analyse.hidden = !(j.status === "done" && months.some(hasResult));
    v.cancel.hidden = !ACTIVE.has(j.status);
    v.resume.hidden = !["interrupted", "failed", "cancelled"].includes(j.status);
    v.resume.textContent = j.status === "interrupted" ? "Resume interrupted job" : "Resume";
    v.rows.replaceChildren(...months.map((m) => {
      const li = el("li"); if (m.attention) li.dataset.attn = "1";
      const st = el("span", "st", MONTH_LABEL[m.status] || m.status); st.dataset.s = m.status;
      const bits = [];
      if (m.attention && m.stats) bits.push(`⚠ ${(m.stats.pct_fallback + m.stats.pct_nodata).toFixed(0)}% fallback or missing`);
      else if (m.stats) bits.push(`${m.stats.pct_clean.toFixed(0)}% clean`);
      if (m.reason) bits.push(m.reason);
      if (hasResult(m)) {
        li.classList.add("viewable"); li.tabIndex = 0; li.title = "Open this month in the viewer";
        bits.push("view ›");
        const open = () => openViewer(j.id, `${m.year}${String(m.month).padStart(2, "0")}`);
        li.addEventListener("click", open);
        li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
      }
      li.append(el("span", "", `${m.year}-${String(m.month).padStart(2, "0")}`), st, el("span", "why", bits.join(" · ")));
      return li;
    }));
  }

  async function pollLog(v) {
    clearTimeout(v.timer); v.timer = null;
    if (!v.details.open) return;
    const id = v.data.id;
    try {
      const resp = await fetch(`/api/jobs/${encodeURIComponent(id)}/log?offset=${v.offset}`);
      if (resp.status === 404) return; // job is gone (deleted/cleaned up): stop polling its log
      if (!resp.ok) throw new Error(`log ${resp.status}`);
      const r = await resp.json();
      if (r.text) {
        const stick = v.log.scrollTop + v.log.clientHeight >= v.log.scrollHeight - 24;
        v.log.append(document.createTextNode(r.text));
        if (stick || v.offset === 0) v.log.scrollTop = v.log.scrollHeight;
      }
      if (Number.isInteger(r.offset)) v.offset = r.offset;
    } catch (_) { /* transient: try again */ }
    v.head.lastChild.textContent = ACTIVE.has(v.data.status) ? "● live" : "";
    // live jobs stream fast; finished ones are re-read slowly so a resume started elsewhere still shows up
    if (v.details.open) v.timer = setTimeout(() => pollLog(v), ACTIVE.has(v.data.status) ? 1200 : 4000);
  }

  async function pollJobs() {
    clearTimeout(jobsTimer);
    let list = [];
    try { list = (await (await fetch("/api/jobs")).json()).jobs; }
    catch (_) { $("conn").textContent = "server unreachable"; $("conn").classList.add("bad"); jobsTimer = setTimeout(pollJobs, 4000); return; }
    $("conn").classList.remove("bad");
    const ul = $("jobs");
    const seen = new Set();
    let prev = null;
    for (const j of list) {
      seen.add(j.id);
      let v = jobView.get(j.id);
      if (!v) { v = buildJob(j); jobView.set(j.id, v); if (state.openNext === j.id) { v.details.open = true; state.openNext = null; } }
      paintJob(v, j);
      const wantAfter = prev;
      if ((wantAfter ? wantAfter.nextSibling : ul.firstChild) !== v.li) ul.insertBefore(v.li, wantAfter ? wantAfter.nextSibling : ul.firstChild);
      prev = v.li;
    }
    for (const [id, v] of jobView) if (!seen.has(id)) { clearTimeout(v.timer); v.li.remove(); jobView.delete(id); }
    $("jobs-empty").hidden = list.length > 0;
    const active = list.filter((j) => ACTIVE.has(j.status)).length;
    const badge = $("jobs-badge");
    badge.hidden = active === 0; badge.textContent = active; badge.classList.toggle("live", active > 0);
    for (const v of jobView.values()) if (v.details.open && v.timer === null) pollLog(v);
    jobsTimer = setTimeout(pollJobs, active || !$("view-jobs").hidden ? 2000 : 8000);
  }

  // ------------------------------------------------------------------ result viewer
  // The server renders each month's class map to a Web-Mercator PNG; here it is only placed
  // (an image overlay with the server's bounds) and faded. Images are never shown.
  map.createPane("clsimg").style.zIndex = 260;
  map.getPane("clsimg").classList.add("leaflet-clsimg-pane");
  map.createPane("polyveil").style.zIndex = 270;        // dims everything outside the stats polygon, over the class layer
  map.createPane("polyline").style.zIndex = 440;        // the polygon outline, above the class layer and the veil
  const ALPHA_STEP = 10;
  const vs = {            // viewer state
    data: null, idx: 0, alpha: 60, classOn: true, hidden: new Set(),
    polygon: null,                     // {id, name, geojson, area_m2}: the registered clip polygon; never persisted
    layers: { cls: null }, retired: { cls: [] }, pending: 0, timer: null,
    stats: new Map(), statSeq: 0,      // per-map pixel counts by URL; only the newest request is painted
  };

  const monthLabel = (m) => m.label || `${MONTHS[m.month - 1]} ${m.year}`;
  const imgUrl = (m, hidden) => {
    const hide = hidden.size ? `&hide=${[...hidden].sort((a, b) => a - b).join(",")}` : "";
    if (m.path) return `/api/raster/render/class.png?path=${encodeURIComponent(m.path)}&v=${m.v}${hide}`;
    return `/api/jobs/${encodeURIComponent(vs.data.id)}/render/${m.key}/class.png?v=${m.v}${hide}`;
  };
  const prettyName = (n) => String(n).replace(/_/g, " ");

  function setBusy(delta) {
    vs.pending = Math.max(0, vs.pending + delta);
    $("v-busy").hidden = vs.pending === 0;
  }

  function slotOpacity() { return vs.classOn ? vs.alpha / 100 : 0; }
  function applyOpacity() {
    if (vs.layers.cls) vs.layers.cls.layer.setOpacity(slotOpacity());
  }

  // Put `url` in a slot. The new overlay is added invisible and replaces the old one only once its image has
  // loaded, so moving the month slider never flashes an empty map.
  function swap(slot, url, bounds, pane) {
    const cur = vs.layers[slot];
    if (cur && cur.url === url) return;
    const layer = L.imageOverlay(url, bounds, { pane, opacity: 0, interactive: false }).addTo(map);
    const entry = { layer, url };
    if (cur) vs.retired[slot].push(cur.layer);
    vs.layers[slot] = entry;
    setBusy(1);
    const node = layer.getElement();
    const settle = (ok) => {
      setBusy(-1);
      if (vs.layers[slot] !== entry) return;
      if (!ok) { toast("Could not render this layer."); return; }
      layer.setOpacity(slotOpacity());
      for (const old of vs.retired[slot]) map.removeLayer(old);
      vs.retired[slot] = [];
    };
    node.addEventListener("load", () => settle(true), { once: true });
    node.addEventListener("error", () => settle(false), { once: true });
  }

  function clearSlot(slot) {
    if (vs.layers[slot]) map.removeLayer(vs.layers[slot].layer);
    for (const old of vs.retired[slot]) map.removeLayer(old);
    vs.layers[slot] = null; vs.retired[slot] = [];
  }

  function prefetch(m) {      // warm the browser cache for the neighbours of the month on screen
    if (!m) return;
    new Image().src = imgUrl(m, vs.hidden);
  }

  function showMonth() {
    if (!viewer.open) return;
    const d = vs.data, m = d.months[vs.idx];
    $("v-month").value = String(vs.idx);
    $("v-month-out").textContent = monthLabel(m);
    swap("cls", imgUrl(m, vs.hidden), m.bounds, "clsimg");
    const bits = [];
    if (m.attention && m.stats) bits.push(`${(m.stats.pct_fallback + m.stats.pct_nodata).toFixed(0)}% of the area is fallback or missing: treat this month with care.`);
    if (m.status === "partial" && m.reason) bits.push(m.reason);
    const flag = $("v-flag");
    flag.textContent = bits.join(" "); flag.hidden = !bits.length;
    $("v-ticks").querySelectorAll("i").forEach((t, i) => { t.dataset.on = i === vs.idx ? "1" : "0"; });
    loadStats();
    refreshProbe();
    clearTimeout(vs.timer);
    vs.timer = setTimeout(() => { prefetch(d.months[vs.idx + 1]); prefetch(d.months[vs.idx - 1]); }, 250);
  }

  let monthRaf = 0;
  function gotoMonth(i) {      // coalesce slider drags into one swap per frame
    vs.idx = Math.max(0, Math.min(vs.data.months.length - 1, i));
    cancelAnimationFrame(monthRaf);
    monthRaf = requestAnimationFrame(showMonth);
  }

  function setAlpha(a) {
    vs.alpha = Math.max(0, Math.min(100, Math.round(a)));
    $("v-alpha").value = String(vs.alpha);
    $("v-alpha-out").textContent = `${vs.alpha}%`;
    applyOpacity();
  }
  function setClassOn(on) {
    vs.classOn = on;
    $("v-blink").setAttribute("aria-pressed", String(on));
    applyOpacity();
  }

  // ---- "This month" statistics: pixels per class for the month on screen ----
  // Counting happens on the server (in blocks); here a month's answer is kept so scrubbing back is instant.
  // Percent is of classified pixels and never changes when classes are hidden; hidden rows only grey out.
  const fmtInt = (n) => n.toLocaleString("en-US");
  const fmtShare = (n, total) => {
    if (!total || !n) return "0.0";
    const p = (n / total) * 100;
    return p < 0.1 ? "<0.1" : p.toFixed(1);
  };
  const polyParam = () => vs.polygon ? `&poly=${encodeURIComponent(vs.polygon.id)}` : "";   // the per-URL caches key on it
  const statsUrl = (m) => (m.path
    ? `/api/raster/stats?path=${encodeURIComponent(m.path)}&v=${m.v}`
    : `/api/jobs/${encodeURIComponent(vs.data.id)}/stats/${m.key}?v=${m.v}`) + polyParam();
  const fmtHa = (m2) => { const ha = m2 / 1e4; return ha.toLocaleString("en-US", { minimumFractionDigits: ha < 10 ? 2 : 1, maximumFractionDigits: ha < 10 ? 2 : 1 }); };
  const fmtCoverage = (c) => (c > 0 && c < 0.001 ? "<0.1" : (c * 100).toFixed(1));

  function statRow(code, name, rgb, n, total, { unknown, off, haOf } = {}) {
    const tr = el("tr"); tr.dataset.off = off ? "1" : "0";
    const sw = el("td", "sw"), i = el("i"); i.style.setProperty("--c", `rgb(${rgb.join(",")})`); sw.appendChild(i);
    const nm = el("td", "nm", prettyName(name));
    nm.appendChild(el("em", "", unknown ? `${code} · not in model` : String(code)));
    if (off) tr.title = "Hidden in the legend; still counted";
    tr.append(sw, nm, el("td", "n", fmtInt(n)), el("td", "n", fmtShare(n, total)));
    if (haOf) tr.append(el("td", "n", fmtHa(haOf(n))));
    return tr;
  }

  function renderStats() {
    const d = vs.data;
    if (!d) return;
    const m = d.months[vs.idx], entry = vs.stats.get(statsUrl(m));
    const table = $("st-table"), body = $("st-body"), foot = $("st-foot");
    const polygon = entry && entry.data && entry.data.polygon;
    $("st-sub").textContent = monthLabel(m);
    $("st-busy").hidden = !(entry && entry.pending);
    $("st-err").hidden = !(entry && entry.error);
    if (entry && entry.error) $("st-err").textContent = entry.error;
    if (!entry || !entry.data) {      // nothing to show for this month yet: keep the last table, dimmed, while counting
      const otherMode = (table.dataset.poly === "1") !== !!vs.polygon;      // the old table is of the other mode: drop it
      if (otherMode) body.replaceChildren(), foot.replaceChildren();
      if (otherMode || (entry && entry.error)) { $("st-poly").hidden = true; $("st-ha-h").hidden = true; }
      table.dataset.stale = "1";
      table.hidden = !body.children.length || !!(entry && entry.error);
      return;
    }
    table.hidden = false; table.dataset.stale = "0"; table.dataset.poly = polygon ? "1" : "0";
    const { counts, nodata, total, pixel_area_m2: px } = entry.data;
    const haOf = polygon ? (n) => n * px : null;      // with a polygon each row also gets its area in hectares
    $("st-ha-h").hidden = !polygon; $("st-poly").hidden = !polygon;
    if (polygon) {
      $("st-poly-area").textContent = fmtArea(polygon.area_m2);
      $("st-poly-cls").textContent = fmtArea(total * px);
      const cov = $("st-poly-cov"), c = entry.data.coverage;
      cov.textContent = `coverage: ${fmtCoverage(c)}% of polygon has data`;
      cov.dataset.low = c < 0.95 ? "1" : "0";
    }
    const legend = new Map(d.legend.map((r) => [r.code, r]));
    const codes = [...new Set([...legend.keys(), ...Object.keys(counts).map(Number)])].sort((a, b) => a - b);
    body.replaceChildren(...codes.map((c) => {
      const row = legend.get(c), n = counts[c] || 0;
      return statRow(c, row ? row.name : `class ${c}`, row ? row.color : [125, 141, 134], n, total,
        { unknown: !row, off: vs.hidden.has(c), haOf });
    }));
    const t = el("tr"); t.append(el("td", ""), el("td", "", "Total classified"), el("td", "n", fmtInt(total)), el("td", "n", total ? "100.0" : "0.0"));
    const nd = el("tr", "nd"); nd.append(el("td", ""), el("td", "", polygon ? "No data (inside the polygon)" : "No data (outside the area)"), el("td", "n", fmtInt(nodata)), el("td", "n", ""));
    if (polygon) { t.append(el("td", "n", fmtHa(total * px))); nd.append(el("td", "n", fmtHa(nodata * px))); }
    foot.replaceChildren(t, nd);
  }

  async function loadStats() {
    const m = vs.data.months[vs.idx], url = statsUrl(m), seq = ++vs.statSeq;
    let entry = vs.stats.get(url);
    if (!entry || entry.error) { entry = { pending: true }; vs.stats.set(url, entry); }
    else if (entry.data) { if (!(vs.polygon && judgePolygon(entry))) renderStats(); return; }
    renderStats();
    if (!entry.promise) {
      const polyId = vs.polygon && vs.polygon.id;
      entry.promise = fetch(url).then(async (r) => {
        if (!r.ok) {
          const e = new Error((await r.json().catch(() => ({}))).detail || `statistics request failed (${r.status})`);
          e.polygonProblem = r.headers.get("X-Polygon-Problem");      // "unknown" / "too-small": the polygon is the cause
          throw e;
        }
        return r.json();
      }).then((data) => { entry.data = data; }, (e) => {
        entry.error = `${monthLabel(m)}: ${e.message}`;
        if (e.polygonProblem && polyId) entry.polygonProblem = { id: polyId, message: e.message };
      }).finally(() => { entry.pending = false; entry.promise = null; });
    }
    await entry.promise;
    if (!viewer.open || !vs.data) return;
    if (vs.polygon && judgePolygon(entry)) return;      // the polygon was rejected and cleared; the whole-map table follows
    if (seq === vs.statSeq) renderStats();
  }
  // The server's word on the polygon: unknown id or sub-pixel polygon, or (first response only) no data at all under it.
  function judgePolygon(entry) {
    const p = vs.polygon, bad = entry.polygonProblem;
    if (bad && bad.id === p.id) { rejectPolygon(`${p.name}: ${bad.message}`); return true; }
    const d = entry.data;
    if (d && d.polygon && d.polygon.id === p.id && !p.judged) {
      p.judged = true;
      if (d.coverage === 0) { rejectPolygon(`${p.name}: no map data under the polygon (it lies outside the map, over missing data or over classes left out of the statistics)`); return true; }
    }
    return false;
  }

  // ---------- compare: From / To pair, picked by the rule or by hand, and the per-class table ----------
  const cmp = { tab: "month", from: null, to: null, manual: false, cache: new Map(), seq: 0 };
  const mapRef = (m) => m.path ? m.path : `job:${vs.data.id}/${m.key}`;
  const fmtSigned = (n) => (n > 0 ? "+" : n < 0 ? "−" : "") + fmtInt(Math.abs(n));
  const fmtPP = (x) => (Math.abs(x) < 0.05 ? "0.0" : (x > 0 ? "+" : "−") + Math.abs(x).toFixed(1));
  const fmtPctC = (x) => (x > 0 && x < 0.1 ? "<0.1" : x.toFixed(1));
  const dir = (n) => (n > 0 ? "gain" : n < 0 ? "loss" : "flat");
  const ARROW = { gain: "▲", loss: "▼", flat: "–" };

  function compareWhy() {
    const p = vs.data && vs.data.pair;
    return p && p.from !== null && p.to !== null ? "" : (p && p.note) || "Compare needs two loaded maps.";
  }
  function setStatsTab(which) {
    if (which === "compare" && compareWhy()) which = "month";
    cmp.tab = which;
    const wide = which === "compare";
    $("st-tab-month").setAttribute("aria-selected", String(!wide));
    $("st-tab-compare").setAttribute("aria-selected", String(wide));
    $("st-month").hidden = wide; $("st-compare").hidden = !wide;
    $("rail").dataset.wide = wide ? "1" : "0";
    if (wide) loadCompare(); else renderStats();
  }
  $("st-tab-month").addEventListener("click", () => setStatsTab("month"));
  $("st-tab-compare").addEventListener("click", () => setStatsTab("compare"));

  function initCompare() {      // a fresh viewer: the pair the rule picked, no manual choice yet
    const d = vs.data, p = d.pair || {};
    cmp.cache = new Map(); cmp.manual = false;
    cmp.from = p.from ?? null; cmp.to = p.to ?? null;
    const why = compareWhy(), tab = $("st-tab-compare");
    tab.disabled = !!why; tab.title = why;
    $("st-why").textContent = why; $("st-why").hidden = !why;
    const opts = () => d.months.map((m, i) => { const o = el("option", "", monthLabel(m)); o.value = String(i); return o; });
    $("cp-from").replaceChildren(...opts()); $("cp-to").replaceChildren(...opts());
    setStatsTab("month");
  }
  function syncCompareControls() {
    const d = vs.data, rule = d.pair || {};
    $("cp-from").value = String(cmp.from); $("cp-to").value = String(cmp.to);
    const same = cmp.from === cmp.to;
    $("cp-note").textContent = cmp.manual
      ? `Chosen by hand: ${monthLabel(d.months[cmp.from])} → ${monthLabel(d.months[cmp.to])}.`
      : rule.note || "";
    $("cp-reset").hidden = !(cmp.manual && (cmp.from !== rule.from || cmp.to !== rule.to));
    return same;
  }
  function pickCompare(side, i) {
    cmp[side] = i; cmp.manual = true;
    const rule = vs.data.pair || {};
    if (cmp.from === rule.from && cmp.to === rule.to) cmp.manual = false;      // back on the rule's pair
    loadCompare();
  }
  $("cp-from").addEventListener("change", (e) => pickCompare("from", Number(e.target.value)));
  $("cp-to").addEventListener("change", (e) => pickCompare("to", Number(e.target.value)));
  $("cp-reset").addEventListener("click", () => { const p = vs.data.pair; cmp.from = p.from; cmp.to = p.to; cmp.manual = false; loadCompare(); });

  const cmpKey = () => { const m = vs.data.months; return `${mapRef(m[cmp.from])}|${mapRef(m[cmp.to])}|${m[cmp.from].v}|${m[cmp.to].v}${polyParam()}`; };

  // ---------- transitions: what became what, between the From and To maps ----------
  const tr = { mode: "px" };
  const rgbOf = (c) => `rgb(${c.color.join(",")})`;
  function setTrMode(m) {
    tr.mode = m; $("tr-px").setAttribute("aria-pressed", String(m === "px")); $("tr-pc").setAttribute("aria-pressed", String(m === "pc"));
    renderCompare();
  }
  $("tr-px").addEventListener("click", () => setTrMode("px"));
  $("tr-pc").addEventListener("click", () => setTrMode("pc"));
  function renderTransitions(r) {
    const t = r.transitions, wrap = $("tr-wrap");
    wrap.hidden = !t;
    if (!t) return;
    $("tr-msg").textContent = t.available ? "" : t.reason; $("tr-msg").hidden = t.available;
    $("tr-main").hidden = !t.available;
    if (!t.available) return;
    const info = new Map(r.classes.map((c) => [c.code, c]));
    const cls = (code) => info.get(code) || { code, name: `class ${code}`, color: [125, 141, 134] };
    const idx = new Map(t.codes.map((c, i) => [c, i]));
    // every code in either map gets a row and a column, even if all its pixels were excluded
    const codes = r.classes.map((c) => c.code);
    const cell = (a, b) => (idx.has(a) && idx.has(b) ? t.matrix[idx.get(a)][idx.get(b)] : 0);
    const rowSum = codes.map((a) => codes.reduce((s, b) => s + cell(a, b), 0));
    const colSum = codes.map((b) => codes.reduce((s, a) => s + cell(a, b), 0));
    const total = rowSum.reduce((s, x) => s + x, 0);
    const flow = (c) => { const k = cls(c), s = el("span", "fl"), i = el("i"); i.style.setProperty("--c", rgbOf(k)); s.append(i, el("span", "", prettyName(k.name))); return s; };
    $("tr-top").replaceChildren(...(t.top.length ? t.top.map((x) => {
      const li = el("li"), f = el("span", "fl");
      f.append(...flow(x.from).childNodes, el("u", "", "→"), ...flow(x.to).childNodes);
      const v = el("span", "v"); v.append(`${fmtInt(x.pixels)} px`, el("small", "", `${fmtPctC(x.share)}% of ${prettyName(cls(x.from).name)}`));
      li.append(f, v); return li;
    }) : [el("li", "", "No pixel changed class.")]));
    const head = el("tr"); head.append(el("th", "", ""));
    codes.forEach((c) => { const th = el("th"); th.scope = "col"; const k = cls(c); th.title = prettyName(k.name); th.textContent = String(c); head.appendChild(th); });
    const thT = el("th", "tot", tr.mode === "px" ? "Total" : "Row px"); thT.scope = "col"; head.appendChild(thT);
    const body = codes.map((a, i) => {
      const row = el("tr"), th = el("th"), k = cls(a), sw = el("i", "sw"); th.scope = "row";
      sw.style.setProperty("--c", rgbOf(k)); th.append(sw, `${a}`); th.title = prettyName(k.name);
      row.appendChild(th);
      codes.forEach((b) => {
        const n = cell(a, b), td = el("td");
        const share = rowSum[i] ? n / rowSum[i] : 0;
        td.textContent = tr.mode === "px" ? fmtInt(n) : (n ? fmtPctC(share * 100) + "%" : "–");
        td.title = `${prettyName(k.name)} → ${prettyName(cls(b).name)}: ${fmtInt(n)} px (${fmtPctC(share * 100)}% of ${prettyName(k.name)})`;
        if (a === b) { td.className = "diag"; td.style.background = `color-mix(in srgb, ${rgbOf(k)} ${Math.round(18 + share * 50)}%, transparent)`; }
        else if (!n) td.className = "zero";
        else td.style.background = `color-mix(in srgb, var(--accent) ${Math.round(Math.min(1, share * 3) * 55)}%, transparent)`;
        row.appendChild(td);
      });
      row.appendChild(el("td", "tot", fmtInt(rowSum[i])));
      return row;
    });
    const foot = el("tr"); foot.appendChild(el("th", "", tr.mode === "px" ? "Total" : "Col px"));
    colSum.forEach((n) => foot.appendChild(el("td", "", fmtInt(n))));
    foot.appendChild(el("td", "tot", fmtInt(total)));
    const thead = el("thead"), tbody = el("tbody"), tfoot = el("tfoot");
    thead.appendChild(head); tbody.append(...body); tfoot.appendChild(foot);
    $("tr-table").replaceChildren(thead, tbody, tfoot);
    $("tr-ex").textContent = `${fmtInt(t.excluded)} pixels left out (no data in one or both maps); ${fmtInt(t.total)} compared.`;
  }

  // with a polygon every pixel count is followed by its area in hectares; m2 is the area of one pixel
  const withHa = (text, n, m2) => (m2 ? `${text} · ${fmtHa(n * m2)} ha` : text);
  const fmtSignedHa = (m2) => `${m2 > 0 ? "+" : m2 < 0 ? "−" : ""}${fmtHa(Math.abs(m2))} ha`;      // m2: To area − From area
  function pairCell(pct, px, total, m2) {
    const td = el("td", "n"); td.append(el("b", "", total ? fmtPctC(pct) + "%" : "–"), el("small", "", withHa(fmtInt(px), px, m2)));
    return td;
  }
  // ---------- export: the workbook is built by the server from the same two maps and the loaded set ----------
  const EX = { xlsx: "ex-xlsx", bar: "ex-bar", flow: "ex-flow" };
  // why: reason every export is off; flowWhy: reason only the flow chart is off (the pair is on different grids)
  function syncExport(why, flowWhy) {
    const busy = Object.values(EX).some((id) => $(id).dataset.busy === "1");
    Object.entries(EX).forEach(([kind, id]) => {
      const reason = why || (kind === "flow" && flowWhy) || "";
      $(id).disabled = !!reason || busy; $(id).title = reason;
    });
    $("ex-why").textContent = why || (busy ? "Building file…" : flowWhy ? "Flow chart unavailable: " + flowWhy : "");
  }
  async function exportFile(kind) {
    const d = vs.data, b = $(EX[kind]);
    if (!d || cmp.from === null || cmp.from === cmp.to) return;
    b.dataset.busy = "1"; syncExport("");
    try {
      const q = new URLSearchParams();
      q.set("a", mapRef(d.months[cmp.from])); q.set("b", mapRef(d.months[cmp.to]));
      if (kind === "xlsx") {
        d.months.forEach((m) => q.append("m", mapRef(m)));
        q.set("how", cmp.manual ? "hand" : "rule");
        q.set("note", $("cp-note").textContent);
      }
      const route = { xlsx: "excel", bar: "bar", flow: "flow" }[kind];
      const polyId = vs.polygon && vs.polygon.id;
      const r = await fetch(`/api/export/${route}?${q}${polyParam()}`);      // with a polygon the file describes only what is inside it
      if (!r.ok) {
        const message = (await r.json().catch(() => ({}))).detail || `export failed (${r.status})`;
        if (r.headers.get("X-Polygon-Problem") && polyId && vs.polygon && vs.polygon.id === polyId) rejectPolygon(`${vs.polygon.name}: ${message}`);
        throw new Error(message);
      }
      const name = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "")?.[1] || (kind === "xlsx" ? "comparison.xlsx" : `${kind}.png`);
      const url = URL.createObjectURL(await r.blob());
      const a = el("a"); a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      toast(e.message);
    } finally {
      b.dataset.busy = "0"; renderCompare();
    }
  }
  Object.entries(EX).forEach(([kind, id]) => $(id).addEventListener("click", () => exportFile(kind)));

  function renderCompare() {
    const d = vs.data;
    if (!d || cmp.from === null) return;
    const same = syncCompareControls();
    const entry = same ? null : cmp.cache.get(cmpKey());
    const table = $("cp-table"), warn = $("cp-warn");
    $("cp-busy").hidden = !(entry && entry.pending);
    const err = same ? "Pick two different maps to compare." : entry && entry.error;
    $("cp-err").textContent = err || ""; $("cp-err").hidden = !err;
    const tr0 = entry && entry.data && entry.data.transitions;
    syncExport(same ? "Pick two different maps to export a comparison." : err ? "No comparison to export." : entry && entry.pending ? "Waiting for the comparison…" : "",
      tr0 && !tr0.available ? tr0.reason : "");
    if (!entry || !entry.data) { table.hidden = true; warn.hidden = true; $("tr-wrap").hidden = true; return; }
    const r = entry.data;
    warn.replaceChildren(...r.warnings.map((w) => el("li", "", w))); warn.hidden = !r.warnings.length;
    $("cp-h-from").textContent = r.from.label; $("cp-h-to").textContent = r.to.label;
    const max = Math.max(0.1, ...r.classes.map((c) => Math.abs(c.d_pp)));
    const pxA = r.polygon ? r.from.pixel_area_m2 : 0, pxB = r.polygon ? r.to.pixel_area_m2 : 0;
    $("cp-body").replaceChildren(...r.classes.map((c) => {
      const tr = el("tr"); tr.dataset.off = vs.hidden.has(c.code) ? "1" : "0";
      if (tr.dataset.off === "1") tr.title = "Hidden in the legend; still counted";
      const sw = el("td", "nm"), i = el("i", "cp-sw"); i.style.setProperty("--c", `rgb(${c.color.join(",")})`);
      const nm = el("span", "", prettyName(c.name));
      nm.appendChild(el("em", "", c.unknown ? `${c.code} · not in model` : String(c.code)));
      sw.append(i, nm);
      const k = dir(c.d_pixels), ch = el("td", "n ch"); ch.dataset.dir = k;
      const bar = el("span", "cp-bar"); bar.style.setProperty("--w", `${Math.round(Math.abs(c.d_pp) / max * 100)}%`);
      const dHa = r.polygon ? ` · ${fmtSignedHa(c.to.pixels * pxB - c.from.pixels * pxA)}` : "";      // the To side's pixels, as the change is To − From
      ch.append(el("b", "", `${ARROW[k]} ${fmtPP(c.d_pp)} pp`), el("small", "", fmtSigned(c.d_pixels) + dHa), bar);
      tr.append(sw, pairCell(c.from.pct, c.from.pixels, r.from.total, pxA), pairCell(c.to.pct, c.to.pixels, r.to.total, pxB), ch);
      return tr;
    }));
    const tot = el("tr"); tot.append(el("td", "", "Total classified"), el("td", "n", withHa(fmtInt(r.from.total), r.from.total, pxA)),
      el("td", "n", withHa(fmtInt(r.to.total), r.to.total, pxB)),
      el("td", "n", fmtSigned(r.to.total - r.from.total) + (r.polygon ? ` · ${fmtSignedHa(r.to.total * pxB - r.from.total * pxA)}` : "")));
    const nd = el("tr", "nd"); nd.append(el("td", "", r.polygon ? "No data (inside the polygon)" : "No data"),
      el("td", "n", withHa(fmtInt(r.from.nodata), r.from.nodata, pxA)), el("td", "n", withHa(fmtInt(r.to.nodata), r.to.nodata, pxB)), el("td", "n", ""));
    if (r.polygon) {      // what share of the polygon each map saw, next to the warning that flags a gap
      const cov = el("tr", "nd"); cov.append(el("td", "", "Coverage of the polygon"), el("td", "n", `${fmtCoverage(r.from.coverage)}%`),
        el("td", "n", `${fmtCoverage(r.to.coverage)}%`), el("td", "n", ""));
      $("cp-foot").replaceChildren(tot, nd, cov);
    } else $("cp-foot").replaceChildren(tot, nd);
    table.hidden = false;
    renderTransitions(r);
  }
  async function loadCompare() {
    const d = vs.data;
    if (!d || cmp.from === null) return;
    const seq = ++cmp.seq;
    if (cmp.from === cmp.to) { renderCompare(); return; }
    const key = cmpKey();
    let entry = cmp.cache.get(key);
    if (!entry || entry.error) {
      entry = { pending: true }; cmp.cache.set(key, entry);
      const a = mapRef(d.months[cmp.from]), b = mapRef(d.months[cmp.to]);
      const polyId = vs.polygon && vs.polygon.id;
      entry.promise = fetch(`/api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}${polyParam()}`).then(async (r) => {
        if (!r.ok) {
          const e = new Error((await r.json().catch(() => ({}))).detail || `comparison failed (${r.status})`);
          e.polygonProblem = r.headers.get("X-Polygon-Problem");      // the polygon, not the maps, is the cause
          throw e;
        }
        return r.json();
      }).then((data) => { entry.data = data; }, (e) => {
        entry.error = e.message;
        if (e.polygonProblem && polyId && vs.polygon && vs.polygon.id === polyId) rejectPolygon(`${vs.polygon.name}: ${e.message}`);
      }).finally(() => { entry.pending = false; entry.promise = null; });
    }
    renderCompare();
    if (entry.promise) await entry.promise;
    if (viewer.open && vs.data === d && seq === cmp.seq) renderCompare();
  }

  function renderLegend() {
    const ul = $("legend-list");
    ul.replaceChildren(...vs.data.legend.map((row) => {
      const li = el("li"); li.dataset.on = vs.hidden.has(row.code) ? "0" : "1";
      const b = el("button"); b.type = "button"; b.setAttribute("role", "switch");
      b.setAttribute("aria-checked", String(!vs.hidden.has(row.code)));
      b.title = "Click to show or hide · double-click to show only this class";
      const sw = el("i", "sw-c"); sw.style.setProperty("--c", `rgb(${row.color.join(",")})`);
      const nm = el("span", "nm", prettyName(row.name));
      if (row.refined) nm.appendChild(el("em", "", "refined"));
      b.append(sw, nm, el("span", "cd", String(row.code)));
      b.addEventListener("click", () => toggleClass(row.code));
      b.addEventListener("dblclick", () => isolateClass(row.code));
      li.appendChild(b);
      return li;
    }));
  }
  let classTimer = null;
  function classesChanged() {
    renderLegend(); renderStats(); renderCompare();
    clearTimeout(classTimer);
    classTimer = setTimeout(showMonth, 120);      // the server re-renders without the hidden classes
  }
  function toggleClass(code) { if (vs.hidden.has(code)) vs.hidden.delete(code); else vs.hidden.add(code); classesChanged(); }
  function isolateClass(code) {
    vs.hidden = new Set(vs.data.legend.map((r) => r.code).filter((c) => c !== code));
    classesChanged();
  }
  $("legend-all").addEventListener("click", () => { vs.hidden.clear(); classesChanged(); });

  function buildTicks() {
    const box = $("v-ticks"), n = vs.data.months.length;
    box.replaceChildren(...vs.data.months.map((m, i) => {
      const t = el("i"); t.style.left = n === 1 ? "50%" : `${(i / (n - 1)) * 100}%`;
      if (m.attention) t.dataset.attn = "1";
      const text = n > 14 && i % 2 ? "" : (m.label || `${MONTHS[m.month - 1]}${m.month === 1 || i === 0 ? ` ’${String(m.year).slice(2)}` : ""}`);
      t.appendChild(el("span", "", text));
      return t;
    }));
  }

  // ---- pixel inspector: click the map while the viewer is open ----
  // The server reads the class map at the clicked point, and the sibling image if there is one; the popup says
  // what the model called it and, with an image, how trustworthy the pixel was (clean, fallback, or no data).
  const probe = { latlng: null, popup: null, outline: null, seq: 0, timer: null };

  function clearProbe() {
    probe.seq++; clearTimeout(probe.timer);
    if (probe.popup) map.removeLayer(probe.popup);
    if (probe.outline) map.removeLayer(probe.outline);
    probe.popup = probe.outline = probe.latlng = null;
  }

  function probeBody(r, m) {
    const box = el("div", "probe");
    if (!r.inside) {
      box.append(el("p", "probe-miss", "Outside this month’s area."));
      return box;
    }
    const legendRow = r.class && vs.data.legend.find((x) => x.code === r.class.code);
    const head = el("div", "probe-class");
    if (r.class) {
      const sw = el("i", "sw-c");
      sw.style.setProperty("--c", legendRow ? `rgb(${legendRow.color.join(",")})` : "var(--ink-2)");
      head.append(sw, el("b", "", prettyName(r.class.name || `class ${r.class.code}`)), el("span", "mono", `code ${r.class.code}`));
    } else {
      head.append(el("b", "dim", "No class (outside the area)"));
    }
    box.append(head);
    const rows = el("dl", "probe-rows");
    const add = (k, v, cls) => { rows.append(el("dt", "", k)); const d = el("dd", cls || "", ""); if (v instanceof Node) d.append(v); else d.textContent = v; rows.append(d); };
    if (r.quality) {
      const chip = el("span", `q-chip q-${r.quality.value}`, r.quality.label);
      const note = { 0: "", 1: "gap-filled: not a clean scene", 2: "no usable observation" }[r.quality.value];
      const wrap = el("span", "q-wrap"); wrap.append(chip);
      if (note) wrap.append(el("small", "", note));
      add("Quality", wrap);
      add("Acquired", r.date || (r.day ? `day ${r.day} of the month` : "—"), "mono");
    }
    box.append(rows);
    if (r.quality && r.quality.value === 1 && r.class) {
      box.append(el("p", "probe-warn", "This class was predicted from a fallback pixel; treat it with care."));
    }
    box.append(el("p", "probe-pos mono", `${probe.latlng.lat.toFixed(5)}°N  ${probe.latlng.lng.toFixed(5)}°E` +
      (r.pixel ? `  ·  r${r.pixel[0]} c${r.pixel[1]}` : "")));
    return box;
  }

  async function runProbe() {
    if (!viewer.open || !probe.latlng) return;
    const d = vs.data, m = d.months[vs.idx], seq = ++probe.seq;
    const q = `lat=${probe.latlng.lat}&lng=${probe.latlng.lng}`;
    const url = m.path ? `/api/raster/inspect?path=${encodeURIComponent(m.path)}&${q}`
      : `/api/jobs/${encodeURIComponent(d.id)}/inspect/${m.key}?${q}`;
    let r;
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || `request failed (${resp.status})`);
      r = await resp.json();
    } catch (e) { if (seq === probe.seq) toast(e.message); return; }
    if (seq !== probe.seq || !viewer.open) return;      // a newer click or month change superseded this answer
    if (probe.outline) map.removeLayer(probe.outline);
    probe.outline = r.outline ? L.polygon(r.outline, { pane: "aoi", color: "#fff", weight: 1.5, fill: false, interactive: false, className: "probe-pixel" }).addTo(map) : null;
    const body = probeBody(r, m);
    if (probe.popup) probe.popup.setContent(body).setLatLng(probe.latlng);
    else probe.popup = L.popup({ className: "probe-pop", closeButton: true, autoPan: true, maxWidth: 300, minWidth: 230, offset: [0, -2] })
      .setLatLng(probe.latlng).setContent(body).openOn(map);
  }
  function refreshProbe() {      // stepping through months keeps the same point, so quality can be compared over time
    if (!probe.latlng) return;
    clearTimeout(probe.timer);
    probe.timer = setTimeout(runProbe, 140);
  }
  map.on("click", (e) => {
    if (!viewer.open || state.drawing) return;
    probe.latlng = e.latlng;
    runProbe();
  });
  map.on("popupclose", (e) => {
    if (e.popup !== probe.popup) return;
    probe.seq++; clearTimeout(probe.timer);
    if (probe.outline) map.removeLayer(probe.outline);
    probe.popup = probe.outline = probe.latlng = null;
  });

  function viewerFit() {      // padding that keeps the fitted area clear of the floating panel and the dock
    const wide = window.innerWidth > 820;
    return { paddingTopLeft: [wide ? 440 : 40, 70], paddingBottomRight: [wide ? 320 : 40, wide ? 230 : 190] };
  }

  async function openViewer(jobId, key, paths, keepPath) {
    let data;
    try {
      const url = paths ? `/api/raster/viewer?${paths.map((p) => `path=${encodeURIComponent(p)}`).join("&")}`
        : `/api/jobs/${encodeURIComponent(jobId)}/viewer`;
      const r = await fetch(url);
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `viewer request failed (${r.status})`);
      data = await r.json();
    } catch (e) { toast(e.message); return false; }
    if (!data.months.length) { toast("This job has no finished months to show yet."); return false; }
    const keepPolygon = keepPath && viewer.open ? vs.polygon : null;   // adding months to the same area keeps it
    if (viewer.open) closeViewer();
    viewer.open = true; map.getContainer().classList.add("probing");
    vs.polygon = keepPolygon; renderPolygon();
    vs.data = data; vs.hidden = new Set(); vs.stats = new Map(); $("st-body").replaceChildren(); $("st-foot").replaceChildren();
    pk.loadedArea = paths ? data.name : null;     // a loaded selection can be extended, within its own area
    if (keepPath) key = (data.months.find((m) => m.path === keepPath) || {}).key;
    vs.idx = key === undefined ? data.months.length - 1 : Math.max(0, data.months.findIndex((m) => m.key === key));
    $("v-title").textContent = data.name;
    $("v-model").textContent = data.path
      ? `${data.multi ? `${data.months.length} class maps` : "file · class map"}${data.refined ? " · refined" : ""}`
      : `${data.model || "model"}${data.refined ? " · refined" : ""} · ${data.months.length} month${data.months.length === 1 ? "" : "s"}`;
    $("v-kicker").textContent = data.path ? "File" : "Results";
    const slider = $("v-month");
    slider.max = String(data.months.length - 1);
    slider.disabled = data.months.length < 2;
    buildTicks(); renderLegend(); initCompare();
    setAlpha(60); setClassOn(true);
    $("viewer").hidden = false; $("legend").hidden = !data.legend.length; $("rail").hidden = false;

    // fit to the area, clear of the floating control panel and the viewer dock
    map.fitBounds(data.months[vs.idx].bounds, viewerFit());
    showMonth();
    $("v-month").focus({ preventScroll: true });
    return true;
  }

  function closeViewer() {
    if (!viewer.open) return;
    viewer.open = false; pk.loadedArea = null; map.getContainer().classList.remove("probing");
    clearTimeout(vs.timer); clearTimeout(classTimer); cancelAnimationFrame(monthRaf);
    clearSlot("cls"); clearProbe();
    setBusy(-vs.pending);
    $("viewer").hidden = true; $("legend").hidden = true; $("rail").hidden = true;
    vs.data = null; vs.stats = new Map(); cmp.cache = new Map(); cmp.seq++;
    clearPolygon();
  }

  // ---- the polygon strip: a single-polygon GeoJSON registered on the server, held in viewer state
  const MAX_POLYGON_BYTES = 5 * 1024 * 1024;
  let polySeq = 0;
  function fmtArea(m2) {      // hectares, or square kilometres once the polygon is large
    const ha = m2 / 1e4;
    if (ha >= 1000) return `${(m2 / 1e6).toLocaleString("en-US", { maximumFractionDigits: 1 })} km²`;
    return `${ha.toLocaleString("en-US", { maximumFractionDigits: ha < 10 ? 2 : ha < 100 ? 1 : 0 })} ha`;
  }
  // ---- the polygon on the map: an outline and a veil, both drawn in the browser (the class PNG is never re-rendered)
  // The veil is one path: a world rectangle plus every polygon ring, filled even-odd, so the polygon is a hole in the
  // veil, a hole in the polygon is veiled again, and an island inside that hole is clear.
  const polyRenderers = { veil: L.svg({ pane: "polyveil" }), line: L.svg({ pane: "polyline" }) };
  const WORLD_RING = [[-85.06, -180], [-85.06, 180], [85.06, 180], [85.06, -180]];   // [lat, lng]: the Web-Mercator extent
  const polyMap = { src: null, group: null };
  const polygonRings = (g) => g.type === "Polygon" ? g.coordinates : g.type === "MultiPolygon" ? g.coordinates.flat() : [];
  const veilLatLngs = (g) => [WORLD_RING, ...polygonRings(g).map((ring) => ring.map(([x, y]) => [y, x]))];
  function syncPolygonLayers() {
    const p = vs.polygon;
    if (polyMap.src === p) return;
    if (polyMap.group) map.removeLayer(polyMap.group);
    polyMap.src = p; polyMap.group = polyMap.line = null;
    if (!p) return;
    const geometry = p.geojson.type === "Feature" ? p.geojson.geometry : p.geojson;
    const veil = L.polygon(veilLatLngs(geometry), {
      pane: "polyveil", renderer: polyRenderers.veil, interactive: false, stroke: false,
      fillColor: "#fff", fillOpacity: 0.42, fillRule: "evenodd",
    });
    const line = L.geoJSON(geometry, {
      pane: "polyline", renderer: polyRenderers.line, interactive: false,
      style: { color: "#ffd24a", weight: 2.5, opacity: 1, fill: false, lineJoin: "round" },
    });
    polyMap.group = L.layerGroup([veil, line]).addTo(map);
    polyMap.line = line;
  }
  function fitPolygon() {
    if (polyMap.group && polyMap.line) map.fitBounds(polyMap.line.getBounds(), viewerFit());
  }

  function renderPolygon(msg) {
    const p = vs.polygon;
    syncPolygonLayers();
    $("poly-info").hidden = !p; $("poly-clear").hidden = !p;
    if (p) {
      $("poly-name").textContent = p.name; $("poly-name").title = p.name;
      $("poly-area").textContent = fmtArea(p.area_m2);
    }
    showError("poly-err", msg && msg.error);
    showWarnings("poly-warn", msg && msg.warnings);
  }
  function clearPolygon() {
    polySeq++; vs.polygon = null; renderPolygon();
    if (viewer.open && vs.data) { loadStats(); refreshCompare(); }      // back to whole-map statistics
  }
  function refreshCompare() { if (cmp.tab === "compare") loadCompare(); }      // the compare cache keys on the polygon
  function rejectPolygon(error) { clearPolygon(); renderPolygon({ error }); }
  function overlapsLoadedMaps(geojson) {      // cheap pre-check on the bounds the viewer already holds: [[s, w], [n, e]]
    let w = Infinity, e = -Infinity, s = Infinity, n = -Infinity;      // plain loop: a 5 MB polygon has too many vertices to spread
    for (const ring of polygonRings(geojson.type === "Feature" ? geojson.geometry : geojson)) {
      for (const [x, y] of ring) { if (x < w) w = x; if (x > e) e = x; if (y < s) s = y; if (y > n) n = y; }
    }
    return vs.data.months.some((m) => !m.bounds || (w <= m.bounds[1][1] && e >= m.bounds[0][1] && s <= m.bounds[1][0] && n >= m.bounds[0][0]));
  }
  async function loadPolygon(file) {
    const seq = ++polySeq;
    const fail = (error) => { if (seq === polySeq) renderPolygon({ error }); };
    if (file.size > MAX_POLYGON_BYTES) return fail(`${file.name}: file is too large (5 MB at most)`);
    let geojson;
    try { geojson = JSON.parse(await file.text()); }
    catch (_) { return fail(`${file.name}: invalid JSON`); }
    try {
      const res = await postJSON("/api/stats-polygon", { geojson, filename: file.name });
      if (seq !== polySeq || !viewer.open) return;      // closed, cleared or replaced while the server worked
      if (!overlapsLoadedMaps(res.geojson)) return fail(`${file.name}: the polygon does not overlap the loaded maps`);
      vs.polygon = { id: res.id, name: res.name, geojson: res.geojson, area_m2: res.area_m2, judged: false };
      renderPolygon({ warnings: res.warnings });
      fitPolygon();
      loadStats(); refreshCompare();
    } catch (e) { fail(`${file.name}: ${e.message}`); }
  }
  $("poly-load").addEventListener("click", () => $("poly-file").click());
  $("poly-file").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) loadPolygon(f); });
  $("poly-clear").addEventListener("click", clearPolygon);

  $("v-close").addEventListener("click", closeViewer);
  $("v-month").addEventListener("input", (e) => gotoMonth(Number(e.target.value)));
  $("v-alpha").addEventListener("input", (e) => { setAlpha(Number(e.target.value)); if (!vs.classOn && vs.alpha > 0) setClassOn(true); });
  $("v-blink").addEventListener("click", () => setClassOn(!vs.classOn));

  document.addEventListener("keydown", (e) => {
    if (!viewer.open || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target, tag = t && t.tagName;
    if (tag === "SELECT" || tag === "TEXTAREA" || (tag === "INPUT" && t.type !== "range" && t.type !== "checkbox")) return;
    if (e.key === "c" || e.key === "C") { e.preventDefault(); setClassOn(!vs.classOn); }
    else if (e.key === "[" || e.key === "{") { e.preventDefault(); setClassOn(true); setAlpha(vs.alpha - ALPHA_STEP); }
    else if (e.key === "]" || e.key === "}") { e.preventDefault(); setClassOn(true); setAlpha(vs.alpha + ALPHA_STEP); }
    else if (e.key === "Escape" && !state.drawing) closeViewer();
  });

  // ------------------------------------------------------------------ statistics tab: class maps by area
  // The server groups class maps by area name across every job folder. A selection stays inside one area:
  // ticking a map of another area starts a fresh selection there.
  const pk = { groups: [], loaded: false, loading: false, area: null, picked: new Set(), open: new Set(), loadedArea: null, extendSeq: 0, promise: null };

  const fmtBytes = (n) => n >= 1048576 ? `${(n / 1048576).toFixed(n >= 10485760 ? 0 : 1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
  const fmtMonth = (ym) => { const [y, m] = ym.split("-").map(Number); return `${MONTHS[m - 1]} ${y}`; };

  async function pickMap(area, path, on) {
    if (on && viewer.open && pk.loadedArea !== null) {
      // A selection is loaded: another month of its area extends it; another area is not allowed.
      if (area !== pk.loadedArea) {
        toast(`"${pk.loadedArea}" is loaded. Close the viewer to look at "${area}".`);
        renderPicker(); return;
      }
      pk.area = area; pk.picked.add(path); renderPicker();
      const seq = ++pk.extendSeq, cur = vs.data && vs.data.months[vs.idx];
      const ok = await openViewer(null, undefined, [...pk.picked], cur && cur.path);
      if (!ok && seq === pk.extendSeq) { pk.picked.delete(path); renderPicker(); }
      return;
    }
    if (on && pk.area !== null && pk.area !== area) {
      pk.picked.clear();
      toast(`Selection restarted: months of different areas cannot be loaded together.`);
    }
    if (on) { pk.area = area; pk.picked.add(path); }
    else pk.picked.delete(path);
    if (!pk.picked.size) pk.area = null;
    renderPicker();
  }

  function renderPicker() {
    const q = $("pk-filter").value.trim().toLowerCase();
    const blocks = [];
    let shown = 0;
    for (const g of pk.groups) {
      const maps = g.maps.filter((r) => !q || g.area.toLowerCase().includes(q) || `${r.job}/${r.name}`.toLowerCase().includes(q));
      if (!maps.length) continue;
      shown += maps.length;
      const det = el("details", "pk-group");
      det.open = pk.open.has(g.area) || !!q || pk.area === g.area;
      det.addEventListener("toggle", () => { if (det.open) pk.open.add(g.area); else pk.open.delete(g.area); });
      const n = maps.filter((r) => pk.picked.has(r.path)).length;
      const sum = el("summary");
      sum.append(el("b", "", g.area), el("span", "mono", `${n ? `${n} ticked · ` : ""}${maps.length} map${maps.length === 1 ? "" : "s"}`));
      const ul = el("ul", "pk-list");
      for (const r of maps) {
        const li = el("li"); const lab = el("label", "pk-row"); lab.title = r.path;
        const cb = el("input"); cb.type = "checkbox"; cb.checked = pk.picked.has(r.path);
        cb.disabled = !r.month;
        cb.addEventListener("change", () => pickMap(g.area, r.path, cb.checked));
        const main = el("span", "pk-main");
        main.append(el("b", "", r.month ? fmtMonth(r.month) : r.name), el("small", "mono", `${r.root}/${r.job === "." ? "" : r.job}`));
        const side = el("span", "pk-side mono");
        side.append(el("span", "", fmtBytes(r.bytes)));
        if (!r.month) side.append(el("span", "", "no month"));
        lab.append(cb, main, side);
        li.appendChild(lab); ul.appendChild(li);
      }
      det.append(sum, ul);
      blocks.push(det);
    }
    $("pk-groups").replaceChildren(...blocks);
    const total = pk.groups.reduce((a, g) => a + g.maps.length, 0);
    const s = $("pk-status");
    if (!pk.loaded) s.textContent = pk.loading ? "scanning…" : "";
    else if (!total) s.textContent = "No class maps found in the data or runs folders.";
    else s.textContent = `${shown} of ${total} maps · ${pk.groups.length} area${pk.groups.length === 1 ? "" : "s"}${pk.truncated ? " · scan limit reached" : ""}`;
    const n = pk.picked.size;
    $("pk-load").textContent = `Load (${n})`; $("pk-load").disabled = n === 0;
    $("pk-clear").disabled = n === 0;
  }

  function loadClassMaps() { return pk.promise || (pk.promise = scanClassMaps().finally(() => { pk.promise = null; })); }

  // "Analyse" on a finished job: open its area in the Statistics tab with the job's own finished months ticked.
  async function analyseJob(j) {
    showTab("stats");
    await loadClassMaps();
    const mine = (r) => r.job.split("/").includes(j.id);
    const g = pk.groups.find((x) => x.maps.some(mine)) || pk.groups.find((x) => x.area === j.name);
    const maps = g ? g.maps.filter((r) => r.month && (mine(r) || !g.maps.some(mine))) : [];
    if (!maps.length) { toast("No class maps found for this job yet. Try Rescan."); return; }
    $("pk-filter").value = "";
    pk.picked = new Set(maps.map((r) => r.path)); pk.area = g.area; pk.open.add(g.area);
    renderPicker();
    const det = [...$("pk-groups").querySelectorAll(".pk-group")].find((d) => d.firstChild.firstChild.textContent === g.area);
    if (det) det.scrollIntoView({ block: "nearest", behavior: "smooth" });
    $("pk-load").focus({ preventScroll: true });
  }

  async function scanClassMaps() {
    pk.loading = true; renderPicker();
    try {
      const r = await fetch("/api/class-maps");
      if (!r.ok) throw new Error(`could not list class maps (${r.status})`);
      const d = await r.json();
      pk.groups = d.groups; pk.truncated = d.truncated; pk.loaded = true;
      const have = new Set(d.groups.flatMap((g) => g.maps.map((m) => m.path)));
      for (const p of [...pk.picked]) if (!have.has(p)) pk.picked.delete(p);
      if (!pk.picked.size) pk.area = null;
    } catch (e) { toast(e.message); }
    pk.loading = false; renderPicker();
  }
  $("pk-filter").addEventListener("input", renderPicker);
  $("pk-refresh").addEventListener("click", loadClassMaps);
  $("pk-clear").addEventListener("click", () => { pk.picked.clear(); pk.area = null; renderPicker(); });
  $("pk-load").addEventListener("click", () => {
    if (pk.picked.size) openViewer(null, undefined, [...pk.picked]);
  });
  renderPicker();

  // ------------------------------------------------------------------ misc
  let toastTimer = null;
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 4500);
  }

  async function health() {
    try {
      const h = await (await fetch("/api/health")).json();
      state.confirmAbove = h.confirm_above;
      $("conn").textContent = `server · ${location.host}`;
    } catch (_) {
      $("conn").textContent = "server unreachable";
      $("conn").classList.add("bad");
    }
  }

  updateNamePreview();
  updateStart();
  health();
  loadSettings();
  loadModels();
  loadProfiles();
  pollJobs();
  try { const t = localStorage.getItem("tab"); if (t === "jobs" || t === "stats") showTab(t); } catch (_) { /* ignore */ }
  loadBasemaps().catch(() => { $("offline").hidden = false; });
  loadGrid().catch((e) => toast(`Tile grid failed to load: ${e.message}`));
})();
