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
  let show = async function show(key) {
    if (!key) return;
    current = key;
    const v = await j("/api/class-maps/viewer?map=" + encodeURIComponent(key));
    const url = "/api/class-maps/render.png?map=" + encodeURIComponent(key) + (hidden.size ? "&hide=" + [...hidden].join(",") : "");
    if (overlay) map.removeLayer(overlay);
    overlay = L.imageOverlay(url, v.bounds, { opacity: 0.85 }).addTo(map);
    map.fitBounds(v.bounds);
  };
  drawLegend(await j("/api/legend"));
  const sel = document.getElementById("maps");
  async function loadMaps(select) {
    const maps = await j("/api/class-maps");
    sel.textContent = "";
    for (const m of maps) sel.add(new Option(`${m.run} · ${m.tile} · ${m.month}`, m.key));
    document.getElementById("empty").hidden = maps.length > 0;
    if (select) sel.value = select;
    fillCompare();
    return maps;
  }
  const maps = await loadMaps();

  // mode selector -> models of that mode -> plan of the months it needs
  const $ = (id) => document.getElementById(id);
  const modes = await j("/api/modes"), cfg = await j("/api/config");
  for (const m of modes) $("mode").add(new Option(m.id, m.id));
  for (const t of cfg.tiles) $("tile").add(new Option(t, t));
  $("month").value = cfg.window.end;
  const body = () => ({ tile: $("tile").value, month: $("month").value, mode: $("mode").value, run: $("model").value });
  async function post(u) {
    const r = await fetch(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body()) });
    const d = await r.json(); if (!r.ok) throw new Error(d.detail || r.status); return d;
  }
  async function showPlan() {
    $("modeinfo").textContent = (modes.find(m => m.id === $("mode").value) || {}).description || "";
    if (!$("model").value || !$("month").value) { $("plan").textContent = ""; return; }
    try {
      const p = await post("/api/plan");
      $("plan").textContent = p.reuse ? `Class map exists (${p.map_key}): will be reused.` :
        p.composites.map(c => `${c.role} ${c.wanted}` + (c.used !== c.wanted ? ` -> ${c.used}` : "") + `: ${c.status}`).join("\n");
      $("plan").style.whiteSpace = "pre-line";
    } catch (e) { $("plan").textContent = String(e); }
  }
  async function loadModels() {
    const ms = await j("/api/models?mode=" + $("mode").value);
    $("model").textContent = "";
    for (const m of ms) $("model").add(new Option(m.run, m.run));
    await showPlan();
  }
  $("mode").onchange = loadModels;
  for (const id of ["model", "tile", "month"]) $(id).onchange = showPlan;
  $("run").onclick = async () => {
    try {
      let job = await post("/api/jobs");
      while (job.status === "queued" || job.status === "running") {
        $("plan").textContent = `Job ${job.status}...`;
        await new Promise(r => setTimeout(r, 2000));
        job = await j("/api/jobs/" + job.id);
      }
      $("plan").textContent = job.status === "done" ? (job.reused ? "Reused existing map." : "Done.") : "Failed: " + job.error;
      if (job.status === "done") { await loadMaps(job.map_key); show(job.map_key); }
    } catch (e) { $("plan").textContent = String(e); }
  };
  await loadModels();
  sel.onchange = () => show(sel.value);
  map.on("click", async (e) => {
    if (!current) return;
    const r = await j(`/api/class-maps/inspect?map=${encodeURIComponent(current)}&lat=${e.latlng.lat}&lng=${e.latlng.lng}`);
    document.getElementById("pixel").textContent = r.class ? `${r.class.name} (${r.class.code})` : (r.inside ? "no data" : "outside map");
  });

  // statistics (optionally clipped to one polygon), compare of two maps, Excel / chart exports; all on the 5 classes
  let poly = null;
  const fmt = (n) => n.toLocaleString("en-US");
  const swatch = (c) => { const s = document.createElement("span"); s.className = "sw"; s.style.cssText = `display:inline-block;vertical-align:middle;margin-right:6px;background:rgb(${c.join(",")})`; return s; };
  const jq = (u) => poly ? u + "&poly=" + poly.id : u;
  const legendRows = await j("/api/legend");
  async function showStats() {
    const t = $("stats"); t.textContent = "";
    if (!current) return;
    try {
      const s = await j(jq("/api/class-maps/stats?map=" + encodeURIComponent(current)));
      const head = t.insertRow(); for (const x of ["Class", "Pixels", "%"]) head.insertCell().textContent = x;
      for (const r of legendRows) {
        const n = s.counts[r.code] || 0, row = t.insertRow(), c0 = row.insertCell();
        c0.append(swatch(r.color), document.createTextNode(r.name));
        row.insertCell().textContent = fmt(n);
        row.insertCell().textContent = (s.total ? n / s.total * 100 : 0).toFixed(1);
      }
      const tot = t.insertRow(); tot.insertCell().textContent = "Classified"; tot.insertCell().textContent = fmt(s.total);
      tot.insertCell().textContent = poly ? `${(s.coverage * 100).toFixed(0)}% of polygon` : "";
    } catch (e) { t.insertRow().insertCell().textContent = String(e); }
  }
  $("polyfile").onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try {
      const r = await fetch("/api/stats-polygon", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ geojson: JSON.parse(await f.text()), filename: f.name }) });
      const d = await r.json(); if (!r.ok) throw new Error(d.detail || r.status);
      poly = d; $("polyinfo").textContent = `${d.name}: ${(d.area_m2 / 1e4).toFixed(1)} ha` + (d.warnings.length ? " (" + d.warnings.join("; ") + ")" : "");
      $("polyclear").hidden = false; showStats();
    } catch (err) { $("polyinfo").textContent = String(err); }
  };
  $("polyclear").onclick = () => { poly = null; $("polyfile").value = ""; $("polyinfo").textContent = ""; $("polyclear").hidden = true; showStats(); };
  function fillCompare() {
    const A = document.getElementById("cmpa"), B = document.getElementById("cmpb");
    for (const el of [A, B]) { el.textContent = ""; for (const o of sel.options) el.add(new Option(o.text, o.value)); }
    if (sel.options.length) { A.value = sel.options[0].value; B.value = sel.options[sel.options.length - 1].value; }
  }
  const pair = () => `a=${encodeURIComponent($("cmpa").value)}&b=${encodeURIComponent($("cmpb").value)}` + (poly ? "&poly=" + poly.id : "");
  $("cmprun").onclick = async () => {
    const t = $("cmp"); t.textContent = ""; $("cmpwarn").textContent = "";
    try {
      const r = await j("/api/compare?" + pair());
      const head = t.insertRow(); for (const x of ["Class", r.from.label, r.to.label, "Δ pp"]) head.insertCell().textContent = x;
      for (const c of r.classes) {
        const row = t.insertRow(); row.insertCell().append(swatch(c.color), document.createTextNode(c.name));
        row.insertCell().textContent = c.from.pct.toFixed(1) + "%"; row.insertCell().textContent = c.to.pct.toFixed(1) + "%";
        row.insertCell().textContent = (c.d_pp > 0 ? "+" : "") + c.d_pp.toFixed(1);
      }
      $("cmpwarn").textContent = r.warnings.join(" ");
      const maps = [...sel.options].map(o => "&m=" + encodeURIComponent(o.value)).join("");
      $("xl").href = "/api/export/excel?" + pair() + maps; $("bar").href = "/api/export/bar?" + pair(); $("flow").href = "/api/export/flow?" + pair();
      $("exports").hidden = false;
    } catch (e) { $("cmpwarn").textContent = String(e); $("exports").hidden = true; }
  };
  fillCompare();
  const showMap = show;
  show = async (key) => { await showMap(key); showStats(); };
  if (maps.length) showStats();
  if (maps.length) show(sel.value);
})().catch(e => { document.getElementById("pixel").textContent = String(e); });
