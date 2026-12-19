/* Gradio HTML component lifecycle. No remote JS, DOM polling, or wall-clock playback. */
(() => {
  "use strict";
  const $ = (id) => element.querySelector("#" + id),
    root = $("galaxy"),
    audio = $("audio");
  const paths = {
    upload: "M12 16V3m-5 5 5-5 5 5M4 14v4a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3v-4",
    download: "M12 3v12m-5-5 5 5 5-5M4 15v3a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3v-3",
    queue: "M3 5h16M3 11h9M3 17h6m9-6v8a2.5 2.5 0 1 1-2.5-2.5H18M18 11l3 1",
    sliders:
      "M3 7h9m5 0h4M3 17h4m5 0h9M17 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M12 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0",
    moon: "M20.7 13.4A9 9 0 0 1 10.6 3.3a9 9 0 1 0 10.1 10.1Z",
    sun: "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19",
    expand: "M9 4H4v5m11-5h5v5m0 6v5h-5m-6 0H4v-5",
    shrink: "M4 9h5V4m6 0v5h5m0 6h-5v5m-6 0v-5H4",
    keys: "M3 5h18a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1ZM7 5v14m5-14v14m5-14v14M6 5v7h2V5m8 0v7h2V5",
    down: "m6 9 6 6 6-6",
    plus: "M5 12h14m-7-7v14",
    minus: "M5 12h14",
    tempo: "M9 4h6l5 16H4L9 4ZM12 16l7-11M8 16h8",
    mix: "M5 4v8m0 5v3m7-16v2m0 5v9m7-16v9m0 5v2M2 12h6v5H2zm7-6h6v5H9zm7 7h6v5h-6z",
    play: "M6.5 4.4c0-1.6 1.4-2.3 2.7-1.5l11.1 7.5c1.3.8 1.3 2.4 0 3.2L9.2 21c-1.3.9-2.7.1-2.7-1.4Z",
    pause: "M5 4h5v16H5zm9 0h5v16h-5z",
    back: "M5 5v14H3V5zm15 0L8 12l12 7Z",
    next: "M19 5v14h2V5zM4 5l12 7-12 7Z",
    repeat: "m16 2 3 3-3 3M19 5H8a5 5 0 0 0-5 5v1m5 11-3-3 3-3M5 19h11a5 5 0 0 0 5-5v-1",
    lyrics:
      "M5 3h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H9l-5 3v-3a2 2 0 0 1-1-2V5a2 2 0 0 1 2-2ZM7 8h10M7 12h7",
    volume: "M3 9h4l5-5v16l-5-5H3zM16 8a6 6 0 0 1 0 8m3-11a10 10 0 0 1 0 14",
    muted: "M3 9h4l5-5v16l-5-5H3zM16 9l6 6m0-6-6 6",
    close: "M6 6l12 12M6 18 18 6",
  };
  function icon(name) {
    const solid = ["play", "pause", "back", "next"].includes(name);
    return (
      '<svg aria-hidden="true" viewBox="0 0 24 24" stroke-width="' +
      (solid ? 1 : 1.85) +
      '" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="' +
      (solid ? "currentColor" : "none") +
      '"><path d="' +
      paths[name] +
      '"/></svg>'
    );
  }
  element.querySelectorAll("[data-i]").forEach((i) => (i.innerHTML = icon(i.dataset.i)));
  const fileURL = (path) => {
    const config = window.gradio_config || {};
    const base = (config.root || location.href.split(/[?#]/)[0]).replace(/\/$/, "");
    return (
      base +
      (config.api_prefix || "/gradio_api") +
      "/file=" +
      path.split("/").map(encodeURIComponent).join("/")
    );
  };
  const asset = (name) => fileURL(__ASSET_FOLDER__ + "/" + name);
  $("logo").src = asset("mark.svg");
  root.style.setProperty("--art", 'url("' + asset("galaxy.webp") + '")');
  const face = new FontFace("Galaxy", 'url("' + asset("jakarta.ttf") + '")', { weight: "200 800" });
  document.fonts.add(face);
  const system = matchMedia("(prefers-color-scheme: dark)"),
    reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const clock = (s) =>
    Math.floor(Math.max(0, s) / 60) + ":" + String(Math.floor(Math.max(0, s)) % 60).padStart(2, "0");
  const pref = {
    theme: "system",
    size: 1,
    delay: 0,
    volume: 0.85,
    speed: 1,
    stars: true,
    fold: false,
    auto: true,
  };
  try {
    Object.assign(pref, JSON.parse(localStorage.getItem("galaxy.player.v1") || "{}"));
  } catch {}
  function remember() {
    try {
      localStorage.setItem("galaxy.player.v1", JSON.stringify(pref));
    } catch {}
  }
  let song = null,
    lines = [],
    lineIndex = -2,
    activePart = -1,
    spans = [],
    lyricsLang = 0;
  let currentItem,
    queue = [],
    panelName = "",
    selected = -1,
    zoom = 1,
    repeat = false,
    A = null,
    B = null;
  let busy = 0,
    toastTimer,
    frame = 0,
    lastTime = -1,
    lastTempo = -1;
  const demo = { name: "Orbit of Our Own", demo: true },
    palette = [
      "#93a0ff",
      "#66e9ff",
      "#bc91ff",
      "#fd91d1",
      "#739cff",
      "#7ff2c2",
      "#ffbf85",
      "#ec92ff",
      "#47d0ff",
      "#edac6f",
      "#6bdaca",
      "#f293bf",
      "#c989f4",
      "#8acdef",
      "#9896ff",
      "#ff938b",
    ];
  const colorsLight = [
    "#6555d9",
    "#078cb2",
    "#8842d7",
    "#d33387",
    "#4168d4",
    "#099274",
    "#c45f10",
    "#bb4ad1",
    "#0873b9",
    "#ae650f",
    "#177c8b",
    "#cb4078",
    "#9943ba",
    "#4388bb",
    "#6758c9",
    "#d94452",
  ];
  const playing = () => !audio.paused && !audio.ended;
  const length = () => (Number.isFinite(audio.duration) ? audio.duration : (song?.duration || 0) / 1000);
  function toast(message, ms = 3600) {
    clearTimeout(toastTimer);
    $("toast").textContent = message;
    $("toast").hidden = false;
    toastTimer = setTimeout(() => ($("toast").hidden = true), ms);
  }
  function paintRange(r) {
    r.style.setProperty("--pct", (100 * (+r.value - +r.min)) / (+r.max - +r.min || 1) + "%");
  }
  function theme(value) {
    pref.theme = value;
    remember();
    const override = new URLSearchParams(location.search).get("__theme");
    const mode =
      value === "system"
        ? ["light", "dark"].includes(override)
          ? override
          : system.matches
            ? "dark"
            : "light"
        : value;
    root.dataset.theme = mode;
    $("theme").innerHTML = icon(mode === "dark" ? "moon" : "sun");
    $("theme").title = "Theme · " + value + " (" + mode + ")";
    drawRoll();
    drawStars();
  }
  function rate(speed) {
    pref.speed = speed;
    audio.defaultPlaybackRate = audio.playbackRate = speed;
    audio.preservesPitch = true;
    $("speed").textContent = speed + "×";
    remember();
  }
  function volume(v) {
    pref.volume = v;
    audio.volume = v;
    $("volume").value = v;
    paintRange($("volume"));
    remember();
    $("vol").innerHTML = icon(audio.muted || v === 0 ? "muted" : "volume");
    $("vol").setAttribute("aria-label", audio.muted || v === 0 ? "Unmute" : "Mute");
  }
  function mute() {
    audio.muted = pref.volume > 0 && !audio.muted;
    volume(pref.volume || 0.8);
  }
  function highest(array, ms, fn) {
    let l = 0,
      r = array.length;
    while (l < r) {
      const m = (l + r) >>> 1;
      if (fn(array[m]) <= ms) l = m + 1;
      else r = m;
    }
    return l - 1;
  }
  const lineAt = (t) => highest(lines, t, (line) => line[0][0]);
  const whole = (line) => line?.map((f) => f[1]).join("") || "";
  function seek(seconds) {
    if (!song) return;
    const target = clamp(seconds, 0, length());
    if (B !== null && (target < A || target > B)) setLoop(null, null);
    audio.currentTime = target;
    sync(true);
  }
  function toLine(i) {
    if (!lines[i]) return;
    seek((lines[i][0][0] + pref.delay) / 1000);
  }
  function step(dir) {
    if (!lines.length) {
      seek(audio.currentTime + dir * 10);
      return;
    }
    const t = audio.currentTime * 1000 - pref.delay,
      n = lineAt(t);
    if (dir < 0) {
      if (n < 0 || (n === 0 && t < lines[0][0][0] + 650)) seek(0);
      else toLine(n > 0 && t < lines[n][0][0] + 650 ? n - 1 : n);
    } else if (n + 1 < lines.length) toLine(n + 1);
    else seek(audio.currentTime + 10);
  }
  async function play() {
    if (!song) return;
    if (audio.ended) seek(A ?? 0);
    try {
      await audio.play();
    } catch (e) {
      if (e.name !== "AbortError") toast("Tap Play to start audio on this device.");
    }
  }
  function toggle() {
    if (playing()) audio.pause();
    else play();
  }
  function state() {
    const on = playing();
    root.classList.toggle("playing", on);
    $("play").innerHTML = icon(on ? "pause" : "play");
    $("play").title = (on ? "Pause" : "Play") + " (Space)";
    $("play").setAttribute("aria-label", on ? "Pause" : "Play");
    if ("mediaSession" in navigator) navigator.mediaSession.playbackState = on ? "playing" : "paused";
    cancelAnimationFrame(frame);
    frame = 0;
    sync(true);
    if (on) frame = requestAnimationFrame(animate);
  }
  function setLoop(a, b) {
    A = a;
    B = b;
    for (const [id, v] of [
      ["flagA", A],
      ["flagB", B],
    ]) {
      $(id).hidden = v === null;
      if (v !== null) $(id).style.left = (v / length()) * 100 + "%";
    }
  }
  function loopPoint(which) {
    if (which === "A") {
      setLoop(audio.currentTime, null);
      toast("Loop starts at " + clock(A));
    } else if (A !== null && audio.currentTime > A + 0.25) {
      setLoop(A, audio.currentTime);
      seek(A);
      toast("Looping " + clock(A) + " – " + clock(B));
    } else toast("Set A first, then choose a later B.");
  }
  function fold() {
    $("roll").classList.toggle("folded", pref.fold);
    $("fold").setAttribute("aria-expanded", !pref.fold);
    remember();
    requestAnimationFrame(resize);
  }
  const measure = document.createElement("canvas").getContext("2d");
  function fitText() {
    const h = $("stage").clientHeight,
      width = $("lyricstage").clientWidth;
    if (!h || !width) return;
    for (const id of ["before", "current", "after"]) {
      const node = $(id),
        main = id === "current";
      const ideal =
        Math.min(h * (main ? 0.146 : 0.077), width * (main ? 0.081 : 0.053), main ? 112 : 62) *
        pref.size;
      measure.font = (main ? "790" : "620") + " 100px Galaxy, sans-serif";
      const w = measure.measureText(node.textContent).width;
      const size = Math.min(
        ideal,
        Math.max(Math.min(ideal, main ? 27 : 17), (100 * width * 0.96) / Math.max(1, w)),
      );
      node.style.fontSize = size + "px";
    }
    // Large user-selected text and long CJK lines can need a second pass.
    const box = $("lyricstage");
    for (let i = 0; i < 5 && box.scrollHeight > box.clientHeight + 3; i++)
      for (const n of box.children) n.style.fontSize = parseFloat(n.style.fontSize) * 0.88 + "px";
  }
  function showLine(i) {
    lineIndex = i;
    activePart = -2;
    spans = [];
    const current = $("current"),
      prev = $("before"),
      next = $("after");
    current.replaceChildren();
    prev.replaceChildren();
    next.replaceChildren();
    for (const n of [prev, current, next]) n.dir = "auto";
    const row = lines[i];
    current.classList.remove("preview");
    if (!row) {
      prev.textContent = lines.length ? "Instrumental outro" : "Instrumental";
      next.textContent = song.artist || "MIDI playback";
      const t = document.createElement("span");
      t.className = "paint";
      t.textContent = song.title;
      current.append(t);
    } else {
      if (i === 0) {
        const meter = document.createElement("span");
        meter.className = "meter";
        meter.setAttribute("aria-hidden", "true");
        [26, 49, 72, 37, 86, 62, 32].forEach((h, j) => {
          const bar = document.createElement("em");
          bar.style.height = h + "%";
          bar.style.animationDelay = -j * 0.27 + "s";
          meter.append(bar);
        });
        prev.append(meter);
      } else prev.textContent = whole(lines[i - 1]);
      next.textContent = whole(lines[i + 1]) || "♪";
      for (const [, s] of row) {
        const span = document.createElement("span");
        span.textContent = s;
        spans.push(span);
        current.append(span);
      }
    }
    prev.onclick = () => (i > 0 ? toLine(i - 1) : seek(0));
    current.onclick = () => (row ? toLine(i) : toggle());
    next.onclick = () => (lines[i + 1] ? toLine(i + 1) : toggle());
    $("live").textContent = whole(row) || song.title;
    fitText();
    if (playing() && !reduce.matches) {
      current.classList.remove("arrive");
      void current.offsetWidth;
      current.classList.add("arrive");
    }
    highlightList();
  }
  function syncLyrics(t, force) {
    const ms = t * 1000 - pref.delay;
    let i = lineAt(ms);
    if (lines.length) i = Math.max(0, i);
    const end = lines[i]?.at(-1)[0] || 0,
      next = lines[i + 1]?.[0][0];
    const rest = next !== undefined && ms > end + 2100 && next - end > 4500;
    if (rest) i++;
    else if (i >= 0 && next === undefined && ms > end + 4200 && length() * 1000 - end > 9000) i++;
    if (i !== lineIndex) showLine(i);
    const row = lines[i];
    if (!row) {
      $("jump").hidden = true;
      return;
    }
    const until = (row[0][0] - ms) / 1000;
    const jump = $("jump");
    jump.hidden = until <= 0.12;
    if (!jump.hidden) {
      const msg =
        until > 3
          ? "Skip to vocals  ·  " + clock(Math.ceil(until)) + "  ›"
          : "Sing in " + Math.ceil(until);
      if (jump.textContent !== msg) jump.textContent = msg;
    }
    const k = highest(row, ms, (x) => x[0]);
    const preview = k < 0 || (!playing() && t < 0.01);
    if (activePart !== k || force) {
      activePart = k;
      spans.forEach(
        (s, j) => (s.className = preview ? "" : j < k ? "sung" : j === k ? "sing" : "future"),
      );
      $("current").classList.toggle("preview", preview);
    }
    if (!preview && k >= 0) {
      const start = row[k][0],
        stop = row[k + 1]?.[0] ?? next ?? start + 800;
      const elapsed = clamp((ms - start) / Math.max(1, Math.min(stop - start, 1450)), 0, 1);
      spans[k].style.setProperty("--fill", (elapsed * 100).toFixed(2) + "%");
    }
  }

  // Piano roll. Index by onset and prefix maximum end so long held notes survive seeks.
  const canvas = $("notes"),
    ctx = canvas.getContext("2d"),
    sky = $("stars"),
    dust = sky.getContext("2d");
  const stars = Array.from({ length: 120 }, () => [
    Math.random(),
    Math.random() * 0.84,
    Math.random() * 0.95 + 0.25,
    Math.random() * 7,
  ]);
  let notes = [],
    ends = [],
    low = 36,
    high = 84,
    layout = null,
    drag = null,
    lastStars = 0;
  function fitCanvas(c) {
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    c.width = Math.round(c.clientWidth * ratio);
    c.height = Math.round(c.clientHeight * ratio);
    c.getContext("2d").setTransform(ratio, 0, 0, ratio, 0, 0);
  }
  function resize() {
    fitCanvas(sky);
    fitCanvas(canvas);
    drawStars();
    fitText();
    drawRoll();
  }
  function drawStars(t = 0) {
    const w = sky.clientWidth,
      h = sky.clientHeight;
    dust.clearRect(0, 0, w, h);
    if (!pref.stars || reduce.matches || !h) return;
    for (const [x, y, r, p] of stars) {
      const k = 0.43 + 0.36 * Math.sin(p + t * 0.0018);
      dust.fillStyle = "rgba(216,220,255," + k + ")";
      dust.beginPath();
      dust.arc(x * w, y * h, r, 0, Math.PI * 2);
      dust.fill();
    }
  }
  function selectChannel() {
    selected = +$("filter").value;
    $("chosen").textContent = $("filter").selectedOptions[0].textContent;
    notes = song.notes.filter((n) => (selected < 0 ? !song.muted.includes(n[3]) : n[3] === selected));
    let e = 0;
    ends = [];
    low = 128;
    high = 0;
    for (const [s, d, p] of notes) {
      ends.push((e = Math.max(e, s + d)));
      low = Math.min(low, p);
      high = Math.max(high, p);
    }
    if (!notes.length) {
      low = 48;
      high = 72;
    }
    const pad = Math.max(2, Math.ceil((22 - (high - low)) / 2));
    high = Math.min(127, high + pad);
    low = Math.max(0, low - pad);
    drawRoll();
  }
  function zoomTo(value) {
    zoom = clamp(Math.round(value * 4) / 4, 0.25, 6);
    $("zoom").textContent = zoom + "×";
    drawRoll();
  }
  const pitchName = (p) =>
    ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][p % 12] + (Math.floor(p / 12) - 1);
  function drawRoll() {
    if (!song || pref.fold || !canvas.width || !canvas.clientWidth) return;
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      keys = w < 560 ? 32 : 48,
      rw = w - keys;
    const light = root.dataset.theme === "light",
      scheme = light ? colorsLight : palette;
    const scale = rw / (clamp(rw / 85, 6, 20) / zoom) / 1000;
    const t = audio.currentTime * 1000,
      left = drag?.left ?? Math.max(0, t - (rw * 0.31) / scale),
      right = left + rw / scale;
    const ySize = h / (high - low + 1),
      y = (p) => (high - p) * ySize,
      x = (ms) => keys + (ms - left) * scale;
    layout = { keys, left, scale, ySize };
    ctx.fillStyle = light ? "#eeeffa" : "#0b0d21";
    ctx.fillRect(0, 0, w, h);
    for (let p = low; p <= high; p++) {
      const black = [1, 3, 6, 8, 10].includes(p % 12),
        top = y(p);
      if (black) {
        ctx.fillStyle = light ? "#373e8108" : "#a5ace108";
        ctx.fillRect(keys, top, rw, ySize);
      }
      if (p % 12 === 0) {
        ctx.fillStyle = light ? "#4c539324" : "#959bc12b";
        ctx.fillRect(keys, top + ySize, rw, 1);
      }
    }
    // Real beat grid with original quarter-note phase across tempo changes.
    const ts = song.tempos;
    for (
      let j = Math.max(
        0,
        highest(ts, left, (a) => a[0]),
      );
      j < ts.length && ts[j][0] < right;
      j++
    ) {
      const [start, bpm, beat] = ts[j],
        period = 60000 / bpm;
      const step = Math.max(1, 2 ** Math.ceil(Math.log2(12 / (period * scale))));
      let n = Math.ceil((beat + (Math.max(start, left) - start) / period) / step) * step;
      const stop = Math.min(right, ts[j + 1]?.[0] ?? right);
      for (
        let point = start + (n - beat) * period;
        point < stop;
        n += step, point = start + (n - beat) * period
      ) {
        ctx.fillStyle = light ? (n % 4 ? "#4c539317" : "#4c539330") : n % 4 ? "#a5ace113" : "#a5ace12f";
        ctx.fillRect(Math.round(x(point)), 0, 1, h);
      }
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(keys, 0, rw, h);
    ctx.clip();
    for (let i = highest(ends, left, (v) => v) + 1; i < notes.length && notes[i][0] <= right; i++) {
      const [s, d, p, c, v] = notes[i],
        active = s <= t && s + d > t;
      const a = x(s),
        b = x(s + d),
        height = Math.max(2.7, ySize * 0.88);
      ctx.globalAlpha = active ? 1 : b < x(t) ? 0.36 : 0.65 + (0.35 * v) / 127;
      ctx.fillStyle = scheme[c];
      if (active) {
        ctx.shadowColor = scheme[c];
        ctx.shadowBlur = 10;
      }
      ctx.beginPath();
      const top = y(p) + (ySize - height) * 0.5,
        width = Math.max(3, b - a - 1.25);
      if (ctx.roundRect) ctx.roundRect(a, top, width, height, Math.min(3, height * 0.45));
      else ctx.rect(a, top, width, height);
      ctx.fill();
      ctx.shadowBlur = 0;
      if (active && !light) {
        ctx.fillStyle = "#ffffffa3";
        ctx.fillRect(a + 1, top, width - 2, 1);
      }
    }
    ctx.restore();
    ctx.fillStyle = light ? "#fdfdff" : "#dadcf0";
    ctx.fillRect(0, 0, keys, h);
    let whiteTop = 0;
    for (let p = high; p >= low; p--) {
      if ([1, 3, 6, 8, 10].includes(p % 12)) continue;
      const boundary = y(p) + ySize * ([0, 5].includes(p % 12) ? 1 : 1.5);
      ctx.fillStyle = "#878bab";
      ctx.fillRect(0, boundary, keys, 1);
      if (p % 12 === 0) {
        ctx.fillStyle = "#2c2e48";
        ctx.font = "bold " + (keys < 40 ? 8 : 10) + "px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(pitchName(p), keys - 2, (whiteTop + boundary) / 2 + 3);
      }
      whiteTop = boundary;
    }
    for (let p = low; p <= high; p++)
      if ([1, 3, 6, 8, 10].includes(p % 12)) {
        ctx.fillStyle = "#292b46";
        ctx.fillRect(0, y(p), keys * 0.55, Math.max(1.8, ySize * 0.99));
      }
    const playX = Math.max(keys + 1, x(t));
    ctx.fillStyle = light ? "#643cd4" : "#efeaff";
    ctx.shadowBlur = 9;
    ctx.shadowColor = "#ac84ff";
    ctx.fillRect(playX - 1, 0, 2, h);
    ctx.beginPath();
    ctx.moveTo(playX - 6, 0);
    ctx.lineTo(playX + 6, 0);
    ctx.lineTo(playX, 8);
    ctx.fill();
    ctx.shadowBlur = 0;
  }
  function point(e, view) {
    const rect = canvas.getBoundingClientRect(),
      px = e.clientX - rect.left;
    const t = clamp(view.left + (px - view.keys) / view.scale, 0, length() * 1000);
    const p = high - Math.floor((e.clientY - rect.top) / view.ySize);
    const tip = $("tip");
    tip.hidden = false;
    tip.textContent = clock(t / 1000) + " · " + pitchName(clamp(p, 0, 127));
    tip.style.left = clamp(px + 10, 5, rect.width - tip.offsetWidth - 5) + "px";
    tip.style.top = clamp(e.clientY - rect.top - 34, 2, rect.height - 30) + "px";
    return t / 1000;
  }
  canvas.onpointerdown = (e) => {
    if (!layout || drag || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { ...layout, id: e.pointerId, resume: playing() };
    audio.pause();
    seek(point(e, drag));
  };
  canvas.onpointermove = (e) => {
    if (!layout) return;
    if (drag && drag.id === e.pointerId) seek(point(e, drag));
    else if (!drag) point(e, layout);
  };
  canvas.onlostpointercapture = () => {
    if (drag?.resume) play();
    drag = null;
    drawRoll();
    $("tip").hidden = true;
  };
  canvas.onpointerleave = () => {
    if (!drag) $("tip").hidden = true;
  };
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      zoomTo(zoom + (e.deltaY > 0 ? -0.25 : 0.25));
    },
    { passive: false },
  );
  $("out").onclick = () => zoomTo(zoom - 0.25);
  $("in").onclick = () => zoomTo(zoom + 0.25);
  $("zoom").onclick = () => zoomTo(1);
  $("filter").onchange = selectChannel;
  $("fold").onclick = () => {
    pref.fold = !pref.fold;
    fold();
  };

  function sync(force = false) {
    if (!song) return;
    let t = audio.currentTime;
    if (B !== null && t >= B && playing()) audio.currentTime = t = A;
    if (!force && t === lastTime) return;
    lastTime = t;
    const v = clock(t);
    if ($("position").textContent !== v || force) {
      $("position").textContent = v;
      canvas.setAttribute("aria-valuenow", Math.round(t));
      canvas.setAttribute("aria-valuetext", v);
    }
    const slider = $("seek");
    slider.value = t;
    paintRange(slider);
    const idx = Math.max(
      0,
      highest(song.tempos, t * 1000, (a) => a[0]),
    );
    if (force || idx !== lastTempo) {
      $("bpm").textContent = Math.round(song.tempos[idx][1]) + " BPM";
      lastTempo = idx;
    }
    syncLyrics(t, force);
    drawRoll();
  }
  function animate(t) {
    if (!root.isConnected) {
      audio.pause();
      return;
    }
    if (!playing()) return;
    sync();
    if (t - lastStars > 48 && pref.stars && !reduce.matches) {
      drawStars(t);
      lastStars = t;
    }
    frame = requestAnimationFrame(animate);
  }
  function ended() {
    if (B !== null) {
      seek(A);
      play();
      return;
    }
    if (repeat) {
      seek(0);
      play();
      return;
    }
    const i = queue.indexOf(currentItem);
    if (pref.auto && i >= 0 && i < queue.length - 1) load(queue[i + 1], {}, true);
    else state();
  }
  function updateLength() {
    if (!song) return;
    $("total").textContent = clock(length());
    $("seek").max = length();
    canvas.setAttribute("aria-valuemax", Math.ceil(length()));
    sync(true);
  }
  audio.onloadedmetadata = updateLength;
  audio.ondurationchange = updateLength;
  audio.onplay = state;
  audio.onpause = state;
  audio.onended = ended;
  audio.onseeked = () => sync(true);
  audio.ontimeupdate = () => {
    if (!playing() || document.hidden) sync();
  };
  audio.onerror = () => {
    if (song) toast("Audio unavailable. Reopen the song to refresh its render.", 6000);
  };
  $("seek").oninput = () => seek(+$("seek").value);
  $("volume").oninput = () => {
    audio.muted = false;
    volume(+$("volume").value);
  };
  $("vol").onclick = mute;
  $("play").onclick = toggle;
  $("jump").onclick = () => seek(Math.max(0, (lines[lineIndex][0][0] + pref.delay) / 1000 - 0.8));
  $("prev").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("repeat").onclick = () => {
    repeat = !repeat;
    $("repeat").setAttribute("aria-pressed", repeat);
    if (repeat) setLoop(null, null);
    toast(repeat ? "Repeat song on" : "Repeat song off", 1500);
  };

  // Render queue. Only the chosen file is sent. Keep the previous song until a
  // new render succeeds, and ignore stale replies when a load is dismissed.
  const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  function encode(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(Error("Unable to read the selected file."));
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.readAsDataURL(file);
    });
  }
  async function render(item, opts, token) {
    const { shift = 0, muted = [], encoding = "auto" } = opts;
    if (item.demo && !shift && !muted.length && encoding === "auto") {
      const r = await fetch(asset("orbit.json"));
      if (!r.ok) throw Error("Demo score unavailable.");
      return { ...(await r.json()), src: asset("orbit.mp3") };
    }
    const file = item.demo ? await (await fetch(asset("orbit.mid"))).blob() : item.file;
    const payload = { name: item.name, data: await encode(file), shift, muted, encoding };
    if (token !== busy) return;
    const response = await server.begin_render(payload);
    if (!response?.key) throw Error(response?.error || "The renderer is unavailable.");
    let failed = 0;
    while (token === busy) {
      await delay(550);
      let answer;
      try {
        answer = await server.render_status(response.key);
        if (!answer) throw Error();
        failed = 0;
      } catch {
        if (++failed > 4) throw Error("The server stopped responding. Try again.");
        continue;
      }
      if (answer.error) throw Error(answer.error);
      if (answer.file) return { ...answer, src: fileURL(answer.file) };
      if (token === busy) $("working").textContent = answer.stage || "Working…";
    }
  }
  function refreshQueue() {
    $("num").textContent = queue.length;
    $("num").hidden = queue.length < 2;
  }
  function setLyrics(index) {
    lyricsLang = index;
    lines = song.vocals[index]?.lines || [];
    lineIndex = -2;
    $("prev").title = lines.length ? "Previous lyric (↑)" : "Back 10 seconds (↑)";
    $("next").title = lines.length ? "Next lyric (↓)" : "Forward 10 seconds (↓)";
    $("prev").setAttribute("aria-label", $("prev").title);
    $("next").setAttribute("aria-label", $("next").title);
  }
  async function load(item, opts = {}, autoplay = false, preserve = false, replacement = null) {
    if (!item) return;
    closePanel();
    const token = ++busy;
    const position = preserve ? audio.currentTime : 0;
    const oldLang = lyricsLang,
      resume = preserve && playing();
    audio.pause();
    $("working").textContent = item.demo ? "Opening demo" : "Opening MIDI";
    $("detail").textContent = item.name;
    $("busy").hidden = !!(item.demo && !preserve);
    try {
      const result = await render(item, opts, token);
      if (token !== busy) return;
      if (replacement) queue = replacement;
      currentItem = item;
      song = result;
      if (item.demo && !queue.includes(item)) queue = [item];
      refreshQueue();
      if (!preserve) setLoop(null, null);
      setLyrics(preserve && song.vocals[oldLang] ? oldLang : 0);
      $("song").textContent = song.title;
      $("song").title = song.title;
      const sub = song.artist || (song.vocals.length ? "Karaoke MIDI" : "Instrumental MIDI");
      $("artist").textContent =
        sub +
        (song.shift ? " · " + (song.shift > 0 ? "+" : "") + song.shift + " st" : "") +
        (song.muted.length ? " · " + song.muted.length + " muted" : "");
      $("save").href = song.src;
      $("save").download =
        song.title.replace(/[^a-zA-Z0-9 _.-]/g, "_") + (song.src.endsWith(".mp3") ? ".mp3" : ".wav");
      $("filter").replaceChildren(new Option("All channels", "-1"));
      for (const ch of song.channels) $("filter").add(new Option(ch.id + 1 + " · " + ch.name, ch.id));
      if (preserve && song.channels.some((c) => c.id === selected)) $("filter").value = selected;
      selectChannel();
      audio.src = song.src;
      audio.load();
      rate(pref.speed);
      volume(pref.volume);
      if (position) audio.currentTime = position;
      updateLength();
      $("play").disabled = false;
      sync(true);
      if ("mediaSession" in navigator && "MediaMetadata" in window) {
        navigator.mediaSession.metadata = new MediaMetadata({
          title: song.title,
          artist: sub,
          album: "Karaoke MIDI Player",
        });
      }
      if (autoplay || resume) play();
    } catch (err) {
      if (token === busy) {
        console.error(err);
        toast(err.message || "Unable to open this song.", 6500);
      }
    } finally {
      if (token === busy) $("busy").hidden = true;
    }
  }
  $("cancel").onclick = () => {
    busy++;
    $("busy").hidden = true;
    toast("Dismissed. A render already in progress may finish on the server.");
  };
  let appendFiles = false;
  function pick(append = false) {
    appendFiles = append;
    $("files").click();
  }
  function accept(files, append) {
    const chosen = Array.from(files)
      .filter((f) => /\.(mid|midi|kar)$/i.test(f.name) && f.size <= 2097152 && f.size > 0)
      .map((file) => ({ file, name: file.name }));
    if (!chosen.length) {
      toast("Choose .mid, .midi or .kar files up to 2 MiB each.");
      return;
    }
    if (chosen.length !== files.length) toast("Skipped empty, oversized or unsupported files.");
    if (append && currentItem) {
      queue.push(...chosen);
      refreshQueue();
      openPanel("queue");
    } else {
      load(chosen[0], {}, false, false, chosen);
    }
  }
  $("open").onclick = () => pick();
  $("files").onchange = (e) => {
    if (e.target.files.length) accept(e.target.files, appendFiles);
    e.target.value = "";
  };
  let dragDepth = 0;
  root.ondragenter = (e) => {
    e.preventDefault();
    dragDepth++;
    $("drop").hidden = false;
  };
  root.ondragover = (e) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  };
  root.ondragleave = () => {
    if (--dragDepth <= 0) {
      dragDepth = 0;
      $("drop").hidden = true;
    }
  };
  root.ondrop = (e) => {
    e.preventDefault();
    dragDepth = 0;
    $("drop").hidden = true;
    accept(e.dataTransfer.files, false);
  };

  // Side sheets. Metadata and lyrics always enter the document as text nodes.
  const panel = $("panel");
  let returnFocus,
    listRows = [],
    lastHighlight;
  function el(tag, text, parent = panel, cls = "") {
    const n = document.createElement(tag);
    n.className = cls;
    if (text !== undefined) n.textContent = text;
    parent.append(n);
    return n;
  }
  function button(text, action, parent = panel, cls = "wide") {
    const n = el("button", text, parent, cls);
    n.onclick = action;
    return n;
  }
  function heading(text) {
    el("h3", text);
  }
  function group() {
    return el("div", undefined, panel, "pair");
  }
  function row() {
    return el("div", undefined, panel, "row");
  }
  function field(label, values, current, action) {
    const r = row(),
      name = el("label", label, r),
      s = el("select", undefined, r);
    s.id = "field" + panel.childElementCount;
    name.htmlFor = s.id;
    for (const [value, text] of values) s.add(new Option(text, value));
    s.value = current;
    s.onchange = () => action(s.value);
  }
  function checkbox(label, on, action, parent = panel) {
    const r = el("label", undefined, parent, "row");
    el("span", label, r);
    const c = el("input", undefined, r);
    c.type = "checkbox";
    c.checked = on;
    c.onchange = () => action(c.checked);
    return c;
  }
  function range(label, min, max, step, value, format, action) {
    const r = row();
    el("span", label, r);
    const b = el("b", format(value), r);
    const input = el("input");
    input.type = "range";
    input.setAttribute("aria-label", label);
    Object.assign(input, { min, max, step, value });
    paintRange(input);
    input.oninput = () => {
      paintRange(input);
      b.textContent = format(+input.value);
      action(+input.value);
    };
    return input;
  }
  function sectionLoop() {
    heading("Practice loop");
    const g = group();
    button(
      A === null ? "Set A" : "A · " + clock(A),
      () => {
        loopPoint("A");
        openPanel(panelName);
      },
      g,
      "",
    );
    button(
      B === null ? "Set B" : "B · " + clock(B),
      () => {
        loopPoint("B");
        openPanel(panelName);
      },
      g,
      "",
    );
    button(
      "Clear",
      () => {
        setLoop(null, null);
        openPanel(panelName);
      },
      g,
      "",
    );
    el(
      "p",
      "Mark the start and end while playing, or use the [ and ] keys. Seeking outside the loop clears it.",
    );
  }
  function settingsPanel() {
    heading("Appearance");
    field(
      "Theme",
      [
        ["system", "System"],
        ["dark", "Dark"],
        ["light", "Light"],
      ],
      pref.theme,
      theme,
    );
    range(
      "Lyric size",
      0.75,
      1.45,
      0.05,
      pref.size,
      (v) => Math.round(v * 100) + "%",
      (v) => {
        pref.size = v;
        remember();
        fitText();
      },
    );
    checkbox("Twinkling stars", pref.stars, (v) => {
      pref.stars = v;
      remember();
      drawStars();
    });
    checkbox("Show piano roll", !pref.fold, (v) => {
      pref.fold = !v;
      fold();
    });
    heading("Playback");
    range(
      "Lyric delay",
      -3000,
      3000,
      25,
      pref.delay,
      (v) => (v > 0 ? "+" : "") + v + " ms",
      (v) => {
        pref.delay = v;
        remember();
        sync(true);
      },
    );
    el("p", "Positive values show lyrics later. Adjust for Bluetooth or timing offsets.");
    checkbox("Play next song automatically", pref.auto, (v) => {
      pref.auto = v;
      remember();
    });
    button("Speed & practice loop", () => openPanel("speed"));
    button("Channels, key & text encoding", () => openPanel("mix"));
    button("Full screen", () => {
      closePanel();
      fullscreen();
    });
    button("Keyboard shortcuts", () => openPanel("help"));
    button("Reset preferences", () => {
      Object.assign(pref, { size: 1, delay: 0, stars: true, fold: false, auto: true });
      theme("system");
      rate(1);
      audio.muted = false;
      volume(0.85);
      fold();
      sync(true);
      openPanel("settings");
    });
    if (song) {
      heading("Song details");
      el(
        "p",
        song.notes.length.toLocaleString() +
          " notes · " +
          song.channels.length +
          " channels · " +
          lines.length +
          " lines · " +
          song.ppq +
          " PPQ" +
          (song.elapsed ? " · rendered in " + song.elapsed + " s" : ""),
      );
    }
  }
  function speedPanel() {
    heading("Speed · preserve pitch");
    const speeds = group();
    for (const v of [0.5, 0.75, 1, 1.25, 1.5, 2])
      button(
        v + "×",
        () => {
          rate(v);
          openPanel("speed");
        },
        speeds,
        pref.speed === v ? "active" : "",
      );
    range(
      "Fine adjustment",
      0.5,
      2,
      0.05,
      pref.speed,
      (v) => v + "×",
      (v) => {
        rate(v);
        speeds
          .querySelectorAll("button")
          .forEach((n) => n.classList.toggle("active", n.textContent === v + "×"));
      },
    );
    range(
      "Volume",
      0,
      1,
      0.01,
      pref.volume,
      (v) => Math.round(v * 100) + "%",
      (v) => {
        audio.muted = false;
        volume(v);
      },
    );
    sectionLoop();
  }
  function queuePanel() {
    button("Add songs", () => pick(true), panel, "primary wide");
    heading("Up next · " + queue.length);
    for (const [i, item] of queue.entries()) {
      const r = row(),
        b = button(
          "",
          () => {
            if (item !== currentItem) load(item, {}, playing());
            else closePanel();
          },
          r,
          "listitem" + (item === currentItem ? " active" : ""),
        );
      el("time", item === currentItem ? "♪" : String(i + 1).padStart(2, "0"), b);
      el("span", item.name, b);
      if (item !== currentItem) {
        const remove = button(
          "×",
          () => {
            queue.splice(i, 1);
            refreshQueue();
            openPanel("queue");
          },
          r,
          "",
        );
        remove.setAttribute("aria-label", "Remove " + item.name);
      }
    }
    if (!queue.includes(demo)) button("Play the original demo", () => load(demo));
    el(
      "p",
      "Open MIDI replaces this queue. Add songs keeps the current track. Queued files are rendered when selected.",
    );
  }
  function highlightList() {
    if (panelName !== "lyrics") return;
    lastHighlight?.classList.remove("active");
    const item = listRows[lineIndex];
    if (!item) return;
    item.classList.add("active");
    lastHighlight = item;
    if (!panel.matches(":hover") || !playing())
      panel.scrollTop +=
        item.getBoundingClientRect().top -
        panel.getBoundingClientRect().top -
        panel.clientHeight / 2 +
        item.clientHeight / 2;
  }
  function lyricPanel() {
    listRows = [];
    if (song.vocals.length > 1)
      field(
        "Lyric track",
        song.vocals.map((v, i) => [i, v.label]),
        lyricsLang,
        (v) => {
          setLyrics(+v);
          sync(true);
          openPanel("lyrics");
        },
      );
    if (!lines.length)
      el("p", "No timed lyrics found. You can still play the arrangement and explore the piano roll.");
    else {
      el("p", "Select a line to jump to it.");
      lines.forEach((line, i) => {
        const b = button(
          "",
          () => {
            toLine(i);
            closePanel();
          },
          panel,
          "wide listitem",
        );
        el("time", clock(line[0][0] / 1000), b);
        el("span", whole(line), b).dir = "auto";
        listRows.push(b);
      });
      requestAnimationFrame(highlightList);
    }
  }
  function mixerPanel() {
    let shift = song.shift,
      encoding = song.encoding;
    const muted = new Set(song.muted),
      checks = new Map();
    heading("Transpose");
    range(
      "Key · keep drums unchanged",
      -12,
      12,
      1,
      shift,
      (v) => (v > 0 ? "+" : "") + v + " st",
      (v) => (shift = v),
    );
    heading("Audible channels");
    const guides = song.channels.filter((c) => c.guide);
    const g = group();
    button(
      "Enable all",
      () => {
        muted.clear();
        checks.forEach((c) => (c.checked = true));
      },
      g,
      "",
    );
    if (guides.length)
      button(
        "Mute guide",
        () =>
          guides.forEach((c) => {
            muted.add(c.id);
            checks.get(c.id).checked = false;
          }),
        g,
        "",
      );
    for (const c of song.channels) {
      const check = checkbox(c.id + 1 + " · " + c.name, !muted.has(c.id), (v) => {
        if (v) muted.delete(c.id);
        else muted.add(c.id);
      });
      checks.set(c.id, check);
      const label = check.previousElementSibling,
        dot = document.createElement("i");
      dot.className = "swatch";
      dot.style.background = palette[c.id];
      label.prepend(dot);
    }
    heading("Lyric text");
    field(
      "Encoding",
      [
        ["auto", "Auto · UTF-8 / Western"],
        ["utf-8", "UTF-8"],
        ["cp1252", "Western European"],
        ["cp1250", "Central European"],
        ["cp1251", "Cyrillic"],
        ["cp1253", "Greek"],
        ["cp1254", "Turkish"],
        ["cp1255", "Hebrew"],
        ["cp1256", "Arabic"],
        ["shift_jis", "Japanese"],
        ["gb18030", "Simplified Chinese"],
        ["big5", "Traditional Chinese"],
        ["cp949", "Korean"],
      ],
      encoding,
      (v) => (encoding = v),
    );
    el(
      "p",
      "Applying changes renders a new backing track with the SoundFont. Playback returns to the same position.",
    );
    button(
      "Apply & render",
      () => {
        if (song.channels.every((c) => muted.has(c.id))) {
          toast("Leave at least one channel audible.");
          return;
        }
        load(currentItem, { shift, muted: [...muted], encoding }, false, true);
      },
      panel,
      "primary wide",
    );
    button("Restore original mix", () => load(currentItem, {}, false, true));
  }
  function helpPanel() {
    for (const [key, label] of [
      ["Space", "Play or pause"],
      ["← / →", "Seek 5 seconds"],
      ["↑ / ↓", "Previous or next lyric"],
      ["[ / ]", "Set loop start or end"],
      ["Backspace", "Clear loop"],
      ["L", "Lyrics"],
      ["P", "Piano roll"],
      ["M", "Mute"],
      ["R", "Repeat"],
      ["O", "Open MIDI"],
      ["F", "Full screen"],
      ["Esc", "Close panel"],
    ]) {
      const r = row();
      el("span", label, r);
      el("b", key, r);
    }
    el(
      "p",
      "Tap a lyric to sing it again. Click or drag the piano roll to seek. Scroll over it to zoom.",
    );
  }
  const panels = {
    settings: ["Player settings", settingsPanel],
    mix: ["Channel mixer", mixerPanel],
    lyrics: ["Lyrics", lyricPanel],
    queue: ["Play queue", queuePanel],
    speed: ["Playback", speedPanel],
    help: ["Keyboard shortcuts", helpPanel],
  };
  function openPanel(name) {
    if (!song && !["settings", "queue", "help"].includes(name)) return;
    if (!panelName) returnFocus = document.activeElement;
    panelName = name;
    $("scrim").hidden = $("drawer").hidden = false;
    $("paneltitle").textContent = panels[name][0];
    panel.replaceChildren();
    panel.scrollTop = 0;
    panels[name][1]();
    $("close").focus({ preventScroll: true });
  }
  function closePanel() {
    if (!panelName) return;
    panelName = "";
    $("scrim").hidden = $("drawer").hidden = true;
    panel.replaceChildren();
    listRows = [];
    returnFocus?.focus({ preventScroll: true });
  }
  for (const name of Object.keys(panels)) if ($(name)) $(name).onclick = () => openPanel(name);
  $("close").onclick = $("scrim").onclick = closePanel;
  $("theme").onclick = () => theme(root.dataset.theme === "dark" ? "light" : "dark");
  async function fullscreen() {
    try {
      if (document.fullscreenElement || document.webkitFullscreenElement)
        await (document.exitFullscreen || document.webkitExitFullscreen).call(document);
      else await (root.requestFullscreen || root.webkitRequestFullscreen).call(root);
    } catch {
      toast(
        "Full screen is unavailable here. Open the player directly or add it to your home screen.",
        5500,
      );
    }
  }
  $("full").onclick = fullscreen;
  function fullIcon() {
    $("full").innerHTML = icon(
      document.fullscreenElement || document.webkitFullscreenElement ? "shrink" : "expand",
    );
    resize();
  }
  document.addEventListener("fullscreenchange", fullIcon);
  document.addEventListener("webkitfullscreenchange", fullIcon);
  system.addEventListener("change", () => {
    if (pref.theme === "system") theme("system");
  });
  document.addEventListener("keydown", (e) => {
    if (!root.isConnected || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Escape") {
      closePanel();
      return;
    }
    if (panelName && e.key === "Tab") {
      const focus = $("drawer").querySelectorAll("button,select,input,a[href]");
      const first = focus[0],
        last = focus[focus.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
      return;
    }
    if (e.target.matches("select,input,textarea,[contenteditable=true]") && e.key !== " ") return;
    if (e.key === " " && e.target.matches("input[type=checkbox]")) return;
    if (panelName && ![" ", "[", "]", "ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const controls = {
      " ": toggle,
      arrowleft: () => seek(audio.currentTime - 5),
      arrowright: () => seek(audio.currentTime + 5),
      arrowup: () => step(-1),
      arrowdown: () => step(1),
      m: mute,
      f: fullscreen,
      l: () => openPanel("lyrics"),
      p: () => $("fold").click(),
      o: () => pick(),
      r: () => $("repeat").click(),
      "[": () => loopPoint("A"),
      "]": () => loopPoint("B"),
      backspace: () => setLoop(null, null),
      "?": () => openPanel("help"),
    };
    const action = controls[e.key.toLowerCase()];
    if (action) {
      e.preventDefault();
      action();
    }
  });
  if ("mediaSession" in navigator) {
    for (const [action, fn] of Object.entries({
      play,
      pause: () => audio.pause(),
      seekto: (e) => seek(e.seekTime),
      seekbackward: () => seek(audio.currentTime - 10),
      seekforward: () => seek(audio.currentTime + 10),
    })) {
      try {
        navigator.mediaSession.setActionHandler(action, fn);
      } catch {}
    }
  }
  const observer = new ResizeObserver(resize);
  observer.observe($("stage"));
  observer.observe($("lane"));
  face
    .load()
    .then(resize)
    .catch(() => {});
  theme(pref.theme);
  fold();
  volume(pref.volume);
  rate(pref.speed);
  load(demo);
})();
