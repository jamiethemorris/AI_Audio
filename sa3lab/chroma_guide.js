() => {
  // Pitch guidance slider on the Inpaint and Audio → audio inputs (server side + the why: chroma_guide.py).
  // 0 = off (the default). The value lives in the segments box (#sa3-seg-data) as {"chroma": {"strength": s}}
  // next to the strength curve, and is removed again at 0, so an untouched box stays exactly as before.
  // segments.js / strength_tl.js keep keys they don't know; when the server rewrites the box (restore,
  // Extend) this re-adds the slider's value on its next tick. "settings" on a clip sets the slider from
  // that render's sidecar (GET /sa3/chroma?name=…). The slider's value is remembered across reloads in
  // localStorage ("sa3-chroma"), like the other add-ons' settings.
  const KEY = "chroma", MAX = 4, REC = 2.0, LS = "sa3-chroma";
  const HINT = "Holds the input's notes (chords and harmony, any octave) while the prompt sets the sound. 0 = off. "
    + "2.0 is the recommended value; higher pulls the sound harder onto the notes, but past about 3 it overshoots. It combines with the strength curve: "
    + "kept and held stretches stay as they are, regenerated stretches follow the notes. Silent stretches are not guided.";
  const $box = () => document.querySelector("#sa3-seg-data textarea, #sa3-seg-data input");
  const rows = {};                                  // role → row element
  let v = 0;                                        // strength, 0 = off
  try { const s = +JSON.parse(localStorage.getItem(LS) || "{}").strength; if (s > 0) v = Math.min(s, MAX); } catch (e) { /* off */ }
  const set = (s) => { v = s; try { localStorage.setItem(LS, JSON.stringify({ strength: v })); } catch (e) { /* private window */ } paint(); sync(); };
  let st = null;                                    // GET /sa3/chroma: {ok, message, probe}

  function boxObj(b) {
    try { const d = JSON.parse(b.value || "{}"); return d && typeof d === "object" && !Array.isArray(d) ? d : {}; } catch (e) { return {}; }
  }
  function sync() {                                 // box ← slider (only when they differ)
    const b = $box();
    if (!b) return;
    const d = boxObj(b), c = d[KEY];
    const cur = c && +c.strength > 0 ? +c.strength : 0;
    if (cur === v) return;
    if (v > 0) d[KEY] = { ...(c || {}), strength: v }; else delete d[KEY];
    b.value = Object.keys(d).length ? JSON.stringify(d) : "";
    b.dispatchEvent(new Event("input", { bubbles: true }));
  }
  function paint() {
    const bad = st && !st.ok;
    for (const el of Object.values(rows)) {
      const r = el.querySelector(".pg-r");
      if (+r.value !== v) r.value = v;
      r.disabled = !!bad;
      el.querySelector(".pg-v").textContent = v > 0 ? v.toFixed(1) : "off";
      el.querySelector(".pg-n").textContent = bad ? st.message : "";
      el.classList.toggle("bad", !!bad);
      el.classList.toggle("on", v > 0 && !bad);
    }
  }
  function build(blk) {
    const el = document.createElement("div");
    el.className = "sa3-pg";
    el.innerHTML = `<span class="pg-l">Pitch guidance</span><input class="pg-r" type="range" min="0" max="${MAX}" step="0.1" value="0">`
      + `<span class="pg-v">off</span><span class="pg-q">?</span><div class="pg-n"></div>`;
    el.querySelector(".pg-q").title = HINT;
    el.querySelector(".pg-r").addEventListener("input", (ev) => set(+ev.target.value));
    el.querySelector(".pg-r").addEventListener("dblclick", () => set(v > 0 ? 0 : REC));
    blk.appendChild(el);
    return el;
  }

  const prevRestore = window.sa3Restore;            // "settings" on a clip: studio.js, wrapped (keeps the original)
  if (prevRestore) {
    window.sa3Restore = (name, ...rest) => {
      const out = prevRestore(name, ...rest);
      fetch(`/sa3/chroma?name=${encodeURIComponent(name)}`).then((r) => r.json())
        .then((j) => { if (j && j.strength != null) set(j.strength) }).catch(() => {});
      return out;
    };
  }
  fetch("/sa3/chroma").then((r) => r.json()).then((j) => { st = j; paint(); }).catch(() => {});

  setInterval(() => {
    for (const role of ["inp", "a2a"]) {
      const blk = document.querySelector(`.block.sa3-seg-${role}`);
      if (!blk) continue;
      if (!rows[role] || rows[role].parentNode !== blk) { rows[role] = build(blk); paint(); }
    }
    sync();
  }, 400);
}
