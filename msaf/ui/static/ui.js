"use strict";
const $ = (id) => document.getElementById(id);
const audio = $("audio");
const METRICS = { "HitRate_3F": "F@3", "HitRate_0.5F": "F@0.5", PWF: "PWF", Sf: "Sf" };
let info, song = null, songId = -1, duration = 0, lanes = [], shown = null, busy = 0;
let pending = null;  // Result that is being computed

/* ---------- Helpers ---------- */

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(body.error || "MSAF didn't answer. Is it still running?");
    throw Object.assign(error, { status: response.status });
  }
  return response;
}
const getJson = async (path, options) => (await request(path, options)).json();

/* Songs that were added to a public server. It deletes them when they have been
   analyzed, so the page plays its own copy, and sends it again if it's needed */
const uploads = new Map();

async function analyze(id, path, options) {
  const file = uploads.get(id);
  if (!file) return request(path, options);
  clearTimeout(file.timer);
  file.uses += 1;
  try {
    await file.finishing;
    for (let attempt = 0; ; attempt++) {
      try {
        return await request(path, options);
      } catch (error) {
        if (error.status !== 409 || attempt === 2) throw error;
        file.sending ??= request(`api/songs/${id}/audio`, { method: "POST", body: file.blob }).finally(() => { file.sending = null; });
        await file.sending;
      }
    }
  } finally {
    file.uses -= 1;
    // Unless something else is about to start
    if (!file.uses) file.timer = setTimeout(() => finish(id), 500);
  }
}
const analyzeJson = async (...args) => (await analyze(...args)).json();

function finish(id) {
  uploads.get(id).finishing = request(`api/songs/${id}/finish`, { method: "POST" }).catch(() => {});
}

function formatTime(seconds, decimals = 0) {
  const unit = 10 ** decimals;
  const total = Math.round(seconds * unit) / unit;
  const rest = (total % 60).toFixed(decimals).padStart(decimals ? 3 + decimals : 2, "0");
  return `${Math.floor(total / 60)}:${rest}`;
}
const percent = (seconds) => `${(100 * seconds) / duration}%`;
const color = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const stopped = () => (info?.limits ? "The server didn't answer. Try again in a moment." : "MSAF isn't running. Start it again with: msaf ui");

/* Shows that MSAF is working, and the error if it fails */
async function working(message, task) {
  busy += 1;
  $("status").textContent = message;
  $("busy").hidden = false;
  $("error").hidden = true;
  $("run-button").disabled = true;
  try {
    return await task();
  } catch (error) {
    $("error").textContent = error instanceof TypeError ? stopped() : error.message;
    $("error").hidden = false;
    return null;
  } finally {
    busy -= 1;
    if (!busy) { $("status").textContent = ""; $("busy").hidden = true; $("run-button").disabled = false; }
  }
}

/* ---------- Songs ---------- */

function fillSelect(select, options, value) {
  select.replaceChildren(...options.map(([id, text]) => element("option", { value: id, textContent: text })));
  if (value !== undefined) select.value = value;
}

async function start() {
  info = await getJson("api/info");
  $("version").textContent = `v${info.version}`;
  if (info.limits) showNotice(info.limits, info.about);
  const plain = (names) => names.map((name) => [name, name]);
  fillSelect($("boundaries"), plain(info.boundaries), info.default_boundaries);
  fillSelect($("labels"), [["", "None"], ...plain(info.labels)], "fmc2d");
  fillSelect($("feature"), plain(info.features), info.default_feature);
  fillSelect($("similarity-feature"), plain(info.features), info.default_feature);
  if (!info.bars) {
    const option = $("sync").querySelector("[value=bar]");
    option.disabled = true;
    option.textContent = "Bar (needs msaf[downbeats])";
  }
  listSongs();
  // A public page starts by asking for a song, and only suggests its examples
  if (info.limits) listExamples(); else if (info.songs.length) openSong(0);
}

function listExamples() {
  $("examples").append(...info.songs.map((name, id) => {
    const button = element("button", { textContent: name });
    button.onclick = () => openSong(id);
    return button;
  }));
  $("examples").hidden = !info.songs.length;
}

/* What the visitors of a public server need to know */
function showNotice({ megabytes, minutes }, about) {
  const link = element("a", { href: "https://github.com/urinieto/msaf", textContent: "install MSAF" });
  $("notice").replaceChildren(
    `Your songs are sent to this server, only you can open them, and they're deleted as soon as they have been analyzed. `
    + `They can have up to ${minutes} minutes and ${megabytes} MB. Only add music that you have the right to use. To keep your songs on your computer, `, link, ".");
  if (about) $("notice").append(" ", element("a", { href: about, textContent: "About this page and its songs" }), ".");
  $("notice").hidden = false;
  $("private").hidden = true;
}

function listSongs() {
  const songs = info.songs.map((name, i) => [i, name]);
  if (songId < 0) songs.unshift([-1, "Choose an example…"]);
  fillSelect($("song"), songs, songId);
  $("song-label").hidden = !info.songs.length;
}

async function addSongs(files) {
  let first = null, failed = "";
  for (const file of files) {
    const added = await working(`Adding ${file.name}…`, async () => {
      if (info.limits && file.size > info.limits.megabytes * 1e6) throw new Error(`The file has more than ${info.limits.megabytes} MB`);
      return getJson("api/songs", { method: "POST", body: file, headers: { "X-Name": encodeURIComponent(file.name) } });
    });
    if (added) {
      info.songs[added.id] = added.name;
      if (info.limits) uploads.set(added.id, { blob: file, url: URL.createObjectURL(file), uses: 0 });
      first ??= added.id;
    } else {
      failed = `${file.name}: ${$("error").textContent}`;
    }
  }
  listSongs();
  if (first !== null) await openSong(first);
  if (failed) {
    $("error").textContent = failed;
    $("error").hidden = false;
  }
}

async function openSong(id) {
  audio.pause();
  songId = id;
  song = null;
  lanes = [];
  shown = null;
  listSongs();
  $("empty").hidden = true;
  $("work").hidden = false;
  pending = null;
  $("timeline").classList.add("loading");
  const analysis = await working("Opening the song…", () => analyzeJson(id, `api/songs/${id}/analysis`));
  if (id !== songId) return;
  $("timeline").classList.toggle("loading", !analysis);
  $("opening").hidden = !analysis;
  if (!analysis) return;
  song = { ...analysis, beats: [] };
  duration = analysis.duration;
  $("audio-error").hidden = true;
  retried = false;
  audio.src = uploads.get(id)?.url || `api/songs/${id}/audio`;
  $("wave").setAttribute("aria-valuemax", Math.round(duration));
  $("similarity").querySelector("canvas").width = 0;
  $("reference-label").hidden = analysis.references.length < 2;
  fillSelect($("reference"), analysis.references.map((_, i) => [i, `annotation ${i + 1}`]), 0);
  showReference();
  drawRuler();
  drawWave();
  movePlayhead();
  await findSections();
  if (id !== songId) return;
  loadSimilarity();
  const beats = await analyzeJson(id, `api/songs/${id}/beats`).catch(() => []);
  if (id === songId) { song.beats = beats; drawWave(); }
}

/* ---------- Results ---------- */

function showReference() {
  lanes = lanes.filter((lane) => !lane.reference);
  const segments = song.references[$("reference").value];
  if (segments) lanes.unshift({ reference: true, title: "Annotation", detail: `${segments.length} sections`, segments });
  if (!shown || shown.reference) shown = lanes[0] || null;
  drawLanes();
}

async function findSections() {
  const id = songId;
  const sync = $("sync").value;
  const params = {
    boundaries_id: $("boundaries").value,
    labels_id: $("labels").value || null,
    feature: $("feature").value,
    barwise: sync === "default" ? null : sync === "bar",
  };
  const names = [...new Set([params.boundaries_id, params.labels_id].filter(Boolean))].join(" + ");
  const slow = lanes.some((lane) => !lane.reference) ? "" : " The first time takes longer.";
  const current = pending = { title: names, settings: params.feature, slow, start: Date.now() };
  drawLanes();
  const result = await working("Finding the sections…", () =>
    analyzeJson(id, `api/songs/${id}/segment`, {
      method: "POST", body: JSON.stringify(params), headers: { "Content-Type": "application/json" },
    }));
  if (id !== songId) return;
  if (pending === current) pending = null;
  if (!result) return drawLanes();
  const lane = { ...result, title: names, settings: `${result.feature}, ${result.barwise ? "bars" : "beats"}${result.labels_id ? "" : ", no labels"}` };
  const same = lanes.findIndex((other) => other.title === lane.title && other.settings === lane.settings);
  if (same >= 0) lanes[same] = lane; else lanes.push(lane);
  shown = lane;
  drawLanes();
}

/* Row of the result that is being computed, with the seconds that it takes */
function pendingRow() {
  const text = element("span");
  const { slow, start } = pending;
  const update = () => { text.textContent = `Finding the sections… ${Math.floor((Date.now() - start) / 1000)} s.${slow}`; };
  update();
  const timer = setInterval(() => (text.isConnected ? update() : clearInterval(timer)), 500);
  return [
    element("div", { className: "name lane-name" },
      element("div", { className: "title" }, element("strong", { textContent: pending.title })),
      element("div", { className: "detail", textContent: pending.settings })),
    element("div", { className: "track lane pending", ariaHidden: "true" }, element("span", { className: "spinner" }), text),
  ];
}

/* Same color for the sections of different lanes that overlap the most: the
   labels of the algorithms are arbitrary */
function assignColors() {
  const anchor = lanes.find((lane) => lane.segments.some((segment) => segment.label));
  const sorted = anchor ? [anchor, ...lanes.filter((lane) => lane !== anchor)] : lanes;
  for (const lane of sorted) {
    const names = [...new Set(lane.segments.map((segment) => segment.label))].filter(Boolean);
    lane.colors = new Map();
    if (lane !== anchor && anchor) {
      const pairs = new Map();
      for (const a of lane.segments) for (const b of anchor.segments) {
        const overlap = Math.min(a.end, b.end) - Math.max(a.start, b.start);
        if (overlap <= 0 || !a.label || !b.label) continue;
        const key = JSON.stringify([a.label, b.label]);
        pairs.set(key, (pairs.get(key) || 0) + overlap);
      }
      const used = new Set();
      for (const [key] of [...pairs].sort((x, y) => y[1] - x[1])) {
        const [name, other] = JSON.parse(key);
        const slot = anchor.colors.get(other);
        if (!slot || used.has(slot) || lane.colors.has(name)) continue;
        lane.colors.set(name, slot);
        used.add(slot);
      }
    }
    // The rest, in order. After eight colors, gray: the name identifies them
    const free = [1, 2, 3, 4, 5, 6, 7, 8].filter((slot) => ![...lane.colors.values()].includes(slot));
    for (const name of names) if (!lane.colors.has(name)) lane.colors.set(name, free.shift() || 0);
  }
}

function describeScores(lane) {
  const scores = lane.scores?.[$("reference").value];
  if (!scores) return "";
  return Object.entries(METRICS)
    .filter(([key]) => scores[key] !== undefined && scores[key] !== null)
    .map(([key, name]) => `${name} ${scores[key].toFixed(2).replace(/^0/, "")}`)
    .join(" · ");
}

function drawLanes() {
  assignColors();
  $("lanes").replaceChildren(...lanes.flatMap((lane) => {
    const pick = element("button", { className: "pick", textContent: lane.title, title: "Show its boundaries below" });
    pick.onclick = () => { shown = lane; drawLanes(); };
    const tools = element("span", { className: "tools" });
    if (!lane.reference) {
      const csv = element("button", { textContent: "CSV", title: "Save as CSV" });
      csv.onclick = () => saveCsv(lane);
      const jams = element("a", { textContent: "JAMS", title: "Save as JAMS", href: `api/songs/${songId}/jams/${lane.id}` });
      const remove = element("button", { textContent: "✕", title: "Remove", ariaLabel: `Remove ${lane.title}` });
      remove.onclick = () => {
        lanes = lanes.filter((other) => other !== lane);
        if (shown === lane) shown = lanes[lanes.length - 1] || null;
        drawLanes();
      };
      tools.append(csv, jams, remove);
    }
    const scores = describeScores(lane);
    const name = element("div", { className: "name lane-name" },
      element("div", { className: "title" }, pick, tools),
      element("div", { className: "detail", textContent: lane.detail || lane.settings }));
    if (scores) name.append(element("div", { className: "detail", textContent: scores, title: scores }));
    name.classList.toggle("shown", lane === shown);

    const track = element("div", { className: "track lane" });
    lane.nodes = lane.segments.map((segment) => {
      const node = element("button", { className: "segment", textContent: segment.label });
      node.style.setProperty("--color", `var(--c${segment.label ? lane.colors.get(segment.label) : 0})`);
      node.style.left = percent(segment.start);
      node.style.width = `max(1px, calc(${percent(Math.min(segment.end, duration) - segment.start)} - 2px))`;
      const text = [segment.label || "Section", `${formatTime(segment.start, 1)} – ${formatTime(segment.end, 1)}`];
      node.ariaLabel = text.join(", ");
      node.onclick = () => { seek(segment.start); play(); };
      node.onpointermove = (event) => showTooltip(event.clientX, event.clientY, ...text);
      node.onfocus = () => {
        const box = node.getBoundingClientRect();
        if (node.matches(":focus-visible")) showTooltip(box.left, box.bottom, ...text);
      };
      node.onpointerleave = node.onblur = hideTooltip;
      return node;
    });
    track.append(...lane.nodes);
    return [name, track];
  }), ...(pending ? pendingRow() : []));
  drawGrid();
  movePlayhead();
}

function saveCsv(lane) {
  const quoted = (text) => `"${text.replaceAll('"', '""')}"`;
  const rows = lane.segments.map((s) => `${s.start.toFixed(3)},${s.end.toFixed(3)},${quoted(s.label)}`);
  const url = URL.createObjectURL(new Blob([["start,end,label", ...rows, ""].join("\n")], { type: "text/csv" }));
  element("a", { href: url, download: `${info.songs[songId]} (${lane.title}).csv` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------- Drawings ---------- */

function drawRuler() {
  const step = [5, 10, 15, 30, 60, 120, 300, 600].find((s) => duration / s <= 14) || 1200;
  const marks = [];
  for (let time = 0; time < duration - step / 4; time += step) {
    const mark = element("span", { textContent: formatTime(time) });
    mark.style.left = percent(time);
    marks.push(mark);
  }
  $("ruler").replaceChildren(...marks);
}

function drawWave() {
  if (!song) return;
  const canvas = $("wave").querySelector("canvas");
  const { width, height } = $("wave").getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  const middle = (height - 8) / 2;
  context.fillStyle = color("--c1");
  const n = Math.floor(width);
  for (let x = 0; x < n; x++) {
    const from = Math.floor((x * song.waveform.length) / n);
    const to = Math.max(from + 1, Math.floor(((x + 1) * song.waveform.length) / n));
    const peak = Math.max(...song.waveform.slice(from, to)) * middle;
    context.fillRect(x, middle - peak, 1, Math.max(1, 2 * peak));
  }
  context.fillStyle = color("--ink-2");
  // Only if they can be told apart
  const visible = width / Math.max(1, song.beats.length) > 3;
  for (const beat of visible ? song.beats : []) context.fillRect((beat / duration) * width, height - 5, 1, 5);
}

async function loadSimilarity() {
  const id = songId, feature = $("similarity-feature").value;
  $("similarity").classList.add("loading");
  const matrix = await working("Comparing all the moments of the song…", async () =>
    new Uint8Array(await (await analyze(id, `api/songs/${id}/similarity?feature=${encodeURIComponent(feature)}`)).arrayBuffer()));
  if (!matrix || id !== songId || feature !== $("similarity-feature").value) return;
  song.similarity = matrix;
  drawSimilarity();
  drawGrid();
  $("similarity").classList.remove("loading");
}

/* Evenly spaced colors of the viridis colormap */
const VIRIDIS = ["440154", "481a6c", "472f7d", "414487", "39568c", "31688e", "2a788e", "23888e",
  "1f988b", "22a884", "35b779", "54c568", "7ad151", "a5db36", "d2e21b", "fde725"]
  .map((hex) => [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16)));

function drawSimilarity() {
  if (!song?.similarity) return;
  const n = Math.sqrt(song.similarity.length);
  const canvas = $("similarity").querySelector("canvas");
  canvas.width = canvas.height = n;
  const image = new ImageData(n, n);
  song.similarity.forEach((value, i) => {
    const position = (value / 255) ** 1.5 * (VIRIDIS.length - 1);
    const step = Math.min(Math.floor(position), VIRIDIS.length - 2);
    const from = VIRIDIS[step], to = VIRIDIS[step + 1];
    for (let c = 0; c < 3; c++) image.data[4 * i + c] = from[c] + (to[c] - from[c]) * (position - step);
    image.data[4 * i + 3] = 255;
  });
  canvas.getContext("2d").putImageData(image, 0, 0);
}

function drawGrid() {
  $("clicks-title").textContent = shown ? ` of ${shown.title}` : "";
  $("shown").textContent = shown ? `The white lines are the boundaries of ${shown.title}.` : "";
  const visible = shown && song?.similarity;
  $("grid").replaceChildren(...(visible ? shown.segments.slice(1) : []).flatMap(({ start }) => {
    const row = element("i"), column = element("i");
    Object.assign(row.style, { top: percent(start), left: 0, right: 0, height: "1px" });
    Object.assign(column.style, { left: percent(start), top: 0, bottom: 0, width: "1px" });
    return [row, column];
  }));
}

function showTooltip(x, y, title, detail) {
  const tooltip = $("tooltip");
  tooltip.replaceChildren(element("strong", { textContent: title }), detail);
  tooltip.hidden = false;
  const box = tooltip.getBoundingClientRect();
  tooltip.style.left = `${Math.max(4, Math.min(x + 12, innerWidth - box.width - 8))}px`;
  tooltip.style.top = `${y + 18 + box.height > innerHeight ? y - box.height - 10 : y + 18}px`;
}
function hideTooltip() { $("tooltip").hidden = true; }

/* ---------- Player ---------- */

function seek(time) {
  audio.currentTime = Math.max(0, Math.min(time, duration - 0.01));
  movePlayhead();
}

function movePlayhead() {
  if (!duration) return;
  const time = Math.min(audio.currentTime, duration);
  $("playhead").style.left = percent(time);
  $("time").textContent = `${formatTime(time)} / ${formatTime(duration)}`;
  $("wave").setAttribute("aria-valuenow", Math.round(time));
  $("wave").setAttribute("aria-valuetext", formatTime(time));
  for (const lane of lanes) {
    lane.segments.forEach((segment, i) =>
      lane.nodes?.[i].classList.toggle("now", time >= segment.start && time < segment.end));
  }
}

/* Clicks at the boundaries of the selected result. They're scheduled slightly
   before, so that they don't depend on when the screen is drawn */
const CLICKS_AHEAD = 0.15;
let retried = false;  // Whether the audio was loaded again after an error
let clickContext = null, clicks = [], clicksUntil = 0;

/* Browsers only allow sounds after the user clicks or presses something */
function allowClicks() {
  if (!$("clicks").checked) return;
  clickContext ??= new AudioContext();
  if (clickContext.state !== "running") clickContext.resume();
}

function playClick(delay) {
  const start = clickContext.currentTime + Math.max(0, delay);
  const oscillator = clickContext.createOscillator(), gain = clickContext.createGain();
  oscillator.frequency.value = 1500;
  gain.gain.setValueAtTime(0.5, start);
  gain.gain.exponentialRampToValueAtTime(0.001, start + 0.08);
  oscillator.connect(gain).connect(clickContext.destination);
  oscillator.start(start);
  oscillator.stop(start + 0.09);
  oscillator.onended = () => { clicks = clicks.filter((other) => other !== oscillator); };
  clicks.push(oscillator);
}

function scheduleClicks(time) {
  // Late frames don't skip any click, but the ones of long ago don't sound
  const from = Math.max(clicksUntil, time - 0.5), until = time + CLICKS_AHEAD;
  if (until <= from) return;
  clicksUntil = until;
  if (!$("clicks").checked || !shown || clickContext?.state !== "running") return;
  for (const { start } of shown.segments.slice(1)) if (start >= from && start < until) playClick(start - time);
}

/* When it stops, or jumps somewhere else */
function resetClicks() {
  for (const click of clicks) click.stop();
  clicks = [];
  // Starting from a boundary also sounds, although the position is rounded
  clicksUntil = audio.currentTime - 0.02;
}

function animate() {
  if (audio.paused) return;
  if (!audio.seeking) scheduleClicks(audio.currentTime);
  movePlayhead();
  requestAnimationFrame(animate);
}

audio.onplay = () => { $("play").textContent = "Pause"; $("play").ariaLabel = "Pause"; resetClicks(); animate(); };
audio.onpause = () => { $("play").textContent = "Play"; $("play").ariaLabel = "Play"; resetClicks(); movePlayhead(); };
audio.onseeked = () => { resetClicks(); movePlayhead(); };
/* Loads the song again, from the same moment */
function reloadAudio(playing) {
  const time = audio.currentTime;
  audio.src = audio.src;
  audio.currentTime = time;
  if (playing) audio.play().catch(() => {});
}

function play() {
  if (audio.error) {
    retried = false;
    reloadAudio(false);
  }
  audio.play().catch(() => {}); // See onerror
}

/* Why the song can't be read, if that's the problem */
async function findAudioProblem() {
  const upload = uploads.get(songId);
  if (upload) {
    return upload.blob.slice(0, 1).arrayBuffer().then(() => null, () => "The file was moved or changed. Add it again to listen to it.");
  }
  return request(audio.src, { headers: { Range: "bytes=0-0" } }).then(() => null, (error) => (error instanceof TypeError ? stopped() : error.message));
}

audio.onerror = async () => {
  if (!song) return;
  const { src, error, paused } = audio;
  const problem = await findAudioProblem();
  if (audio.src !== src || audio.error !== error) return;
  if (!problem && !retried) {
    // Maybe the connection failed, and it's back
    retried = true;
    reloadAudio(!paused);
    return;
  }
  const lost = error.code === MediaError.MEDIA_ERR_NETWORK;
  $("audio-error").textContent = problem || (lost ? "The connection failed. Press Play to try again." : "Your browser can't play this type of file, but MSAF can still analyze it.");
  $("audio-error").hidden = false;
};
audio.oncanplay = () => { $("audio-error").hidden = true; };
const togglePlay = () => (audio.paused || audio.error ? play() : audio.pause());
$("play").onclick = togglePlay;

/* ---------- Events ---------- */

const timeAt = (event, track, axis = "x") => {
  const box = track.getBoundingClientRect();
  const position = axis === "x" ? (event.clientX - box.left) / box.width : (event.clientY - box.top) / box.height;
  return Math.max(0, Math.min(1, position)) * duration;
};
$("wave").onclick = (event) => seek(timeAt(event, $("wave")));
$("similarity").onclick = (event) => { seek(timeAt(event, $("similarity"))); play(); };
$("wave").onpointermove = (event) => {
  const time = timeAt(event, $("wave"));
  $("cursor").hidden = false;
  $("cursor").style.left = percent(time);
  showTooltip(event.clientX, event.clientY, formatTime(time, 1), "Click to go there");
};
$("similarity").onpointermove = (event) => {
  const x = timeAt(event, $("similarity")), y = timeAt(event, $("similarity"), "y");
  $("cursor").hidden = false;
  $("cursor").style.left = percent(x);
  let similarity = "";
  if (song?.similarity) {
    const n = Math.sqrt(song.similarity.length);
    const index = (time) => Math.min(n - 1, Math.floor((time / duration) * n));
    similarity = `Similarity: ${Math.round(song.similarity[index(y) * n + index(x)] / 2.55)}%`;
  }
  showTooltip(event.clientX, event.clientY, `${formatTime(x, 1)} and ${formatTime(y, 1)}`, similarity);
};
$("wave").onpointerleave = $("similarity").onpointerleave = () => { $("cursor").hidden = true; hideTooltip(); };

document.addEventListener("keydown", (event) => {
  if (!song || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.target.closest("select, input, a, .button")) return;
  if (event.key === " " && !event.target.closest("button")) togglePlay();
  else if (event.key === "ArrowLeft") seek(audio.currentTime - 5);
  else if (event.key === "ArrowRight") seek(audio.currentTime + 5);
  else return;
  event.preventDefault();
});
for (const type of ["click", "keydown"]) document.addEventListener(type, allowClicks, true);
$("clicks").onchange = () => { allowClicks(); resetClicks(); };
$("add-label").onkeydown = $("choose").onkeydown = (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); $("add").click(); } };

$("run").onsubmit = (event) => { event.preventDefault(); if (song) findSections(); };
$("song").onchange = () => openSong(Number($("song").value));
$("reference").onchange = showReference;
$("similarity-feature").onchange = loadSimilarity;
$("add").onchange = () => { addSongs([...$("add").files]); $("add").value = ""; };
document.addEventListener("dragover", (event) => { event.preventDefault(); document.body.classList.add("drop"); });
document.addEventListener("dragleave", (event) => { if (!event.relatedTarget) document.body.classList.remove("drop"); });
document.addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("drop");
  addSongs([...event.dataTransfer.files]);
});
new ResizeObserver(drawWave).observe($("wave"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawWave);

/* When the page is closed before finishing */
window.addEventListener("pagehide", () => { for (const id of uploads.keys()) navigator.sendBeacon(`api/songs/${id}/finish`); });

start();
