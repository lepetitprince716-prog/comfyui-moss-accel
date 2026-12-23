const { test, versions, scenes } = window.MOSS_DATA;
const REPO = { en: "https://github.com/lepetitprince716-prog/comfyui-moss-accel", zh: "https://github.com/lepetitprince716-prog/comfyui-moss-accel/blob/main/README.zh-CN.md" };
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const clamp = (x, low, high) => Math.min(Math.max(x, low), high);
const best = (list, score) => list.reduce((a, b) => (score(b) > score(a) ? b : a));

const original = versions.find((v) => !v.workflow);
const judged = versions.filter((v) => v.usable != null);
const slowest = best(versions, (v) => v.seconds);
const quick = judged.filter((v) => v !== original);
const steady = best(quick, (v) => v.usable);
const everyday = best(quick.filter((v) => v.usable >= steady.usable * 0.75), (v) => -v.seconds);
const light = everyday.extra ? best(quick.filter((v) => !v.extra), (v) => -v.seconds) : null;
const finest = best(quick, (v) => v.detail?.finer ?? 0);
const secondsFor = (v, scene) => (scene.loras ? v.secondsTwoLoras : v.seconds);
const broken = (v) => Math.round((v.hands[0] / v.hands[1]) * 100);
const nearest = best(quick, (v) => v.closest ?? 0);
const keepsLayout = everyday.closest != null && nearest === everyday;
const pace = original ? original.seconds / everyday.seconds : 1;
const sec = (x) => x.toFixed(1);
const layouts = quick.filter((v) => v.layout).sort((a, b) => b.layout - a.layout);
const counted = versions.filter((v) => v.hands);
const topUsable = [...new Set([steady, original].map((v) => v.usable))];

// Where the thing worth checking sits in each picture (fractions of width and height), and where the face sits for tall crops. A third number fixes the zoom, so the whole line of lettering stays in view.
const LOOK = {
  violinist: [0.34, 0.68], painter: [0.45, 0.66], restorer: [0.32, 0.42], glasshouse: [0.44, 0.42], fencers: [0.55, 0.38], sextant: [0.42, 0.74],
  calligrapher: [0.22, 0.26], "snow-platform": [0.52, 0.27], "express-sign": [0.585, 0.288, 1], "red-ribbon": [0.7, 0.22], "soda-bar": [0.42, 0.34],
};
const FACE = {
  painter: "72% 20%", "snow-platform": "50% 24%", violinist: "50% 20%", calligrapher: "62% 26%", restorer: "55% 22%", fencers: "78% 40%", sextant: "45% 0%",
  glasshouse: "78% 70%", "express-sign": "22% 40%", "red-ribbon": "60% 10%", "soda-bar": "50% 32%",
};
const RACE = ["painter", "snow-platform", "violinist", "calligrapher", "restorer"];
const REEL = ["fencers", "snow-platform", "violinist", "calligrapher", "sextant", "painter", "express-sign", "restorer", "glasshouse"];
// Heights that keep whole heads when a picture is stretched across the sheet.
const WIDE = { fencers: "50% 20%", painter: "50% 7%", glasshouse: "50% 60%" };
const TRACED = { scene: "painter", x: 0.24, y: 0, size: 0.74 };
const CLOSE = { scene: "calligrapher", x: 70, y: 830, w: 250, h: 200 };
// Every version keeps one paper colour through the whole page; a new version takes the next free one.
const spare = ["green", "blue", "orange", "pink"];
const paper = new Map(versions.map((v) => [v, v === original ? "white" : v === everyday ? "yellow" : spare.shift() ?? "white"]));
const SIGN = { scene: "express-sign", x: 454, y: 186, w: 450, h: 96 };

const COPY = {
  zh: {
    title: original
      ? `<span>单张采样时间，</span><span>从 ${sec(original.seconds)} 秒缩短至 <em>${sec(everyday.seconds)} 秒</em></span>`
      : `<span>单张采样时间，</span><span><em>仅需 ${sec(everyday.seconds)} 秒</em></span>`,
    sub: "动漫图像模型 MOSS-Image 的 ComfyUI 加速工作流。减少模型 forward 次数（NFE），由 Guide LoRA 提升细节。",
    again: "切换画面",
    raceNote: "按各版本实测的采样时间播放。噪点逐渐清晰的过程为模拟效果，并非真实的中间步。用时仅含采样，不含模型载入、text encoder 与 VAE decode。",
    unit: "秒",
    count: (v) => (v.zh.startsWith(`${v.calls} NFE`) ? v.zh : `${v.zh}，${v.calls} NFE`),
    speed: pace >= 1.5 ? `原版生成 1 张的时间，${everyday.zh} 可生成 ${pace.toFixed(1)} 张` : "NFE 越少，生成越快",
    speedSub: "每一格为 1 NFE，即模型 forward 一次。",
    plain: "无画风 LoRA",
    loras: "两个画风 LoRA",
    lorasNote: {
      dev: "LoRA 用时取自开发版，当前公开版每张增加 0.3 至 1 秒。",
      stock: "使用 ComfyUI 自带的 LoRA Loader，取采样时间的中位数。更换 LoRA 后的首张用时较长。",
    },
    compare: "拖动分界线，对比两个版本",
    stripNote: `从 ${test.scenes} 组测试中人工选取 ${scenes.length} 组，分别侧重手部、小字、暗部与远景等细节。同组各版本使用相同的提示词与 seed。`,
    lookAt: (s) => `查看细节：${s.loras ? "面部" : s.lookZh}`,
    modes: ["完整画面", "100%", "200%"],
    left: "左侧版本", right: "右侧版本", slider: "分界线",
    quality: keepsLayout ? `${everyday.zh} 构图最接近原版，细节有所损失` : "画面更精细，构图有所不同",
    closest: `${test.scenes} 组画面中，${nearest.zh} 有 ${nearest.closest} 组最接近原版`,
    closestSub: `${quick.length} 个加速版本中，构图与原版最相似的组数。`,
    closestNote: `相似度为长边 96 像素缩略图的 SSIM，中位数：${layouts.map((v) => `${v.layout}（${v.zh}）`).join("、")}。仅反映整体构图，不反映细节。`,
    closestValue: (v) => `${v.closest} 组`,
    traced: "线稿提取自同一组成图。",
    first: "原版",
    usable: original?.usable * 2 < test.scenes ? `原版可直接使用的图像也仅有 ${original.usable} 张` : `${test.scenes} 张中，${steady.zh} 有 ${steady.usable} 张可直接使用`,
    usableSub: `${test.scenes} 张中，两位 VLM 评审均判定无需修改的数量。`,
    usableNote: `${topUsable.join("、")} 张之间差距较小，不足以区分优劣。${test.scenes} 组中有 ${test.tuned} 组曾用于调校。另测 40 条新提示词：对 24 NFE，80 组中胜出 65 组；与原版对比 21 组，基本持平（其他硬件，BF16 text encoder）。`,
    usableValue: (v) => `${v.usable} 张`,
    hands: "手部仍可能出错",
    handsSub: "每 100 只可见的手中，画错的数量。",
    handsNote: `合并两位 VLM 评审的计数：${counted.map((v) => `${v.hands.join("/")}（${v === original ? "原版" : v.zh}）`).join("、")}。同一只手可能被各计一次。`,
    handsValue: (v) => `${broken(v)}%`,
    detail: (softer) => (softer ? "放大后，加速版细节多数不及原版" : `放大后，${finest.zh} 的细节多数胜过原版`),
    detailSub: `每组由两位 VLM 盲评，以 100% 尺寸与原版对比同一位置，每个版本 ${test.detailPages} 票。`,
    votes: ["更精细", "相当", "不及原版"],
    signs: `小字可能出错，重要文字建议使用 ${steady.zh}`,
    signsSub: "招牌文字应为 HARBOR LINE。",
    signsNote: `图为一个示例。另一项测试的 132 次字词判定中，${steady.zh} 正确 117 次，24 NFE 95 次，17 NFE 80 次。`,
    choose: light ? `推荐使用 ${everyday.zh}，无需额外权重选 ${light.zh}` : everyday === steady ? `推荐使用 ${everyday.zh}` : `追求速度选 ${everyday.zh}，注重细节与小字选 ${steady.zh}`,
    light: light && `适合自定义负向提示词，或需要接近原版的构图。每张 ${sec(light.seconds)} 秒。`,
    everyday: `适合多数画面${everyday.extra ? "，需另行下载 149 MB 的 LoRA" : ""}。每张 ${sec(everyday.seconds)} 秒${keepsLayout ? "，构图最接近原版" : ""}。`,
    steady: `适合含重要小字或细节要求较高的画面。每张 ${sec(steady.seconds)} 秒。`,
    get: "获取工作流与 LoRA",
    foot: `测试环境：${test.gpu}，${test.app}，${test.weights} 权重。共 ${test.prompts} 条提示词、${test.scenes} 组画面，其中 ${test.scenes - test.prompts} 条各用两个 seed，分辨率 1.0 至 1.4 MP。原版为同一 ${test.weights} 权重运行 50 步，共 ${original.calls} NFE。用时为预热后采样时间的中位数。每张图由两位 VLM 盲评，两者均判定可用方计为可用。画质数据来自 2026 年 12 月 23 日的四版本盲评。`,
    thanks: "致谢",
    by: "Astra · Opus 5.6 · Neon 联合制作",
    fonts: "字体：Archivo、Noto Sans SC，SIL Open Font License 1.1",
    page: "MOSS-Image 加速",
  },
  en: {
    title: original
      ? `<span>Sampling: ${sec(original.seconds)} s</span> <span>to <em>${sec(everyday.seconds)} s</em> per picture</span>`
      : `<em>${sec(everyday.seconds)} seconds</em> per picture`,
    sub: "Faster ComfyUI workflows for the anime model MOSS-Image. Fewer model forwards (NFE), with a Guide LoRA for finer detail.",
    again: "Next picture",
    raceNote: "Played at measured sampling time. The clearing noise is simulated, not real intermediate steps. Model loading, text encoding and VAE decode are excluded.",
    unit: "s",
    count: (v) => (v.en.startsWith(`${v.calls} NFE`) ? v.en : `${v.en}, ${v.calls} NFE`),
    speed: pace >= 1.5 ? `${pace.toFixed(1)} pictures in the time of one` : "Fewer NFE, faster pictures",
    speedSub: "Each stripe is 1 NFE, one model forward.",
    plain: "No style LoRA",
    loras: "Two style LoRAs",
    lorasNote: {
      dev: "LoRA times are from a development build. The public release takes 0.3 to 1 s longer.",
      stock: "ComfyUI’s built-in LoRA loader, median sampling time. The first picture after a LoRA change takes longer.",
    },
    compare: "Drag to compare two versions",
    stripNote: `${scenes.length} of ${test.scenes} test scenes, picked by hand to cover hands, lettering, shadows and distance. Same prompt and seed within each scene.`,
    lookAt: (s) => `Detail: ${s.loras ? "face" : s.lookEn.toLowerCase()}`,
    modes: ["Fit", "100%", "200%"],
    left: "Left version", right: "Right version", slider: "Divider",
    quality: keepsLayout ? `${everyday.en}: closest composition, softer detail` : "Finer detail, a different composition",
    closest: `${nearest.en}: closest to the original in ${nearest.closest} of ${test.scenes} scenes`,
    closestSub: "Scenes where each fast version has the most similar composition.",
    closestNote: `SSIM on 96 px thumbnails. Medians: ${layouts.map((v) => `${v.layout} (${v.en})`).join(", ")}. Measures composition, not detail.`,
    closestValue: (v) => `${v.closest} scenes`,
    traced: "Line drawings traced from one test scene.",
    first: "Original",
    usable: original?.usable * 2 < test.scenes ? `Even the original is usable as is in only ${original.usable} of ${test.scenes}` : `${steady.en}: ${steady.usable} of ${test.scenes} usable as is`,
    usableSub: "Pictures both VLM judges would use without repair.",
    usableNote: `${topUsable.join(" and ")} are too close to rank. ${test.tuned} of the ${test.scenes} scenes were also used in tuning. On 40 new prompts it won 65 of 80 pairs against 24 NFE and was about even with the original in 21 (other hardware, BF16 text encoder).`,
    usableValue: (v) => `${v.usable} of ${test.scenes}`,
    hands: "Hands can still break",
    handsSub: "Broken hands per 100 visible.",
    handsNote: `Both VLM judges’ counts, pooled: ${counted.map((v) => `${v.hands.join("/")} (${v === original ? "original" : v.en})`).join(", ")}. A hand can be counted twice.`,
    handsValue: (v) => `${broken(v)}%`,
    detail: (softer) => (softer ? "Up close, the fast versions are mostly softer" : `Up close, ${finest.en} mostly beats the original`),
    detailSub: `Two blind VLM judges per scene, same spot at actual size. ${test.detailPages} votes per version.`,
    votes: ["Finer", "Same", "Less fine"],
    signs: `Small lettering can break. Use ${steady.en} for text`,
    signsSub: "The sign should read HARBOR LINE.",
    signsNote: `One example. In a separate test, 117 of 132 word checks were correct with ${steady.en}, 95 at 24 NFE and 80 at 17 NFE.`,
    choose: light ? `Use ${everyday.en}, or ${light.en} without extra weights` : everyday === steady ? `Use ${everyday.en}` : `${everyday.en} for speed, ${steady.en} for detail and text`,
    light: light && `Your own negative prompt, or a composition close to the original. ${sec(light.seconds)} s each.`,
    everyday: `Most pictures.${everyday.extra ? " Needs a 149 MB LoRA." : ""} ${sec(everyday.seconds)} s each${keepsLayout ? ", closest composition" : ""}.`,
    steady: `Small text and finer detail. ${sec(steady.seconds)} s each.`,
    get: "Get the workflows and LoRA",
    foot: `${test.gpu}, ${test.app}, ${test.weights} weights. ${test.prompts} prompts, ${test.scenes} scenes (${test.scenes - test.prompts} prompts with two seeds), 1.0 to 1.4 megapixels. The original is the same ${test.weights} weights at 50 steps, ${original.calls} NFE. Times are median sampling times after warm-up. Two VLM judges rated each picture blind; usable means both agreed. Quality data: four-version blind round, 23 December 2026.`,
    thanks: "Thanks to",
    by: "Made by Astra · Opus 5.6 · Neon",
    fonts: "Fonts: Archivo and Noto Sans SC, SIL Open Font License 1.1",
    page: "MOSS-Image, faster",
  },
};

const stored = (() => { try { return localStorage.getItem("lang"); } catch { return null; } })();
let lang = stored ?? (navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en");
const t = () => COPY[lang];
const name = (v) => v[lang];
const sceneById = (id) => scenes.find((s) => s.id === id);
// Firefox and Safari draw a picture without a source as a line of text, which collapses its box.
const BLANK = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
const PEGS = `<div class="pegs" aria-hidden="true"><i></i><i></i><i></i></div>`;

const raceScenes = RACE.map(sceneById).filter((s) => s && !s.loras);
const still = matchMedia("(prefers-reduced-motion: reduce)");
let raceAt = 0;
let raceRun = 0;
let opened;

const CELL = { across: 10, dx: 16, dy: 12, w: 13, h: 9 };
const cellPath = (n) => Array.from({ length: n }, (_, i) => `M${(i % CELL.across) * CELL.dx} ${Math.floor(i / CELL.across) * CELL.dy}h${CELL.w}v${CELL.h}h-${CELL.w}z`).join("");
const cellsHtml = (n) => `<svg class="cells" viewBox="0 0 ${CELL.across * CELL.dx} ${Math.ceil(n / CELL.across) * CELL.dy}" aria-hidden="true"><path class="todo" d="${cellPath(n)}"/><path class="ran" d=""/></svg>`;
const laneHtml = (v) => `
  <figure class="lane on-${paper.get(v)}" data-lane="${v.id}">${v === everyday ? "" : PEGS}
    <div class="frame"><img alt="" src="${BLANK}"><canvas aria-hidden="true"></canvas></div>
    <figcaption><span class="clock"><span>0.0</span><small>${t().unit}</small></span><span class="count">${t().count(v)}</span>${cellsHtml(v.calls)}</figcaption>
  </figure>`;
const openHtml = () => `
  <section class="open">
    <div class="lead on-yellow">${PEGS}
      <h1>${t().title}</h1>
      <div class="say"><p>${t().sub}</p><button type="button" class="act" data-again>${t().again}</button></div>
      ${laneHtml(everyday)}
      <p class="note">${t().raceNote}</p>
    </div>
    <div class="rest" style="--n:${versions.length - 1}">${versions.filter((v) => v !== everyday).map(laneHtml).join("")}</div>
  </section>`;

function noiseField(lane) {
  const frame = $(".frame", lane), img = $("img", lane), canvas = $("canvas", lane);
  const w = canvas.width = Math.max(24, Math.round(frame.clientWidth / 6));
  const h = canvas.height = Math.max(16, Math.round(frame.clientHeight / 6));
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  const scale = Math.max(w / img.naturalWidth, h / img.naturalHeight);
  const [px, py] = getComputedStyle(img).objectPosition.split(" ").map((p) => parseFloat(p) / 100);
  const iw = img.naturalWidth * scale, ih = img.naturalHeight * scale;
  pen.imageSmoothingQuality = "high";
  pen.drawImage(img, (w - iw) * px, (h - ih) * py, iw, ih);
  const clean = pen.getImageData(0, 0, w, h);
  const bell = (size) => (Math.random() + Math.random() + Math.random() - 1.5) * size;
  const noise = new Float32Array(w * h * 4);
  for (let i = 0; i < noise.length; i += 4) {
    const light = bell(76);
    for (let c = 0; c < 3; c++) noise[i + c] = light + bell(46);
  }
  const out = pen.createImageData(w, h);
  return (part) => {
    const keep = part ** 1.3, grain = Math.sqrt(1 - keep * keep);
    for (let i = 0; i < out.data.length; i += 4) {
      for (let c = 0; c < 3; c++) out.data[i + c] = 122 + (clean.data[i + c] - 122) * keep + noise[i + c] * grain;
      out.data[i + 3] = 255;
    }
    pen.putImageData(out, 0, 0);
    const sharp = clamp((part - 0.55) / 0.45, 0, 1);
    canvas.style.opacity = 1 - sharp * sharp;
  };
}

// A dropped connection gets two more tries before the picture counts as missing.
async function fetchPicture(url, tries = 3) {
  const picture = new Image();
  picture.src = url;
  try { await picture.decode(); return true; } catch {
    if (tries === 1) return false;
    await new Promise((done) => setTimeout(done, 300));
    return fetchPicture(url, tries - 1);
  }
}
const loadFull = async (url, wanted, show) => { if (await fetchPicture(url) && wanted()) show(url); };

// The opening's pictures load first; the rest follow near the screen, a few at a time.
const waiting = [];
let loading = 0;
function loadNext() {
  while (loading < 3 && waiting.length) {
    const img = waiting.shift();
    if (!img.isConnected) continue;
    loading++;
    fetchPicture(img.dataset.src).then(() => { img.src = img.dataset.src; loading--; loadNext(); });
  }
}
const near = new IntersectionObserver((seen) => {
  seen.filter((entry) => entry.isIntersecting).forEach((entry) => { near.unobserve(entry.target); waiting.push(entry.target); });
  loadNext();
}, { rootMargin: "1200px 600px" });

async function race(run) {
  const mine = ++raceRun;
  const scene = raceScenes[raceAt % raceScenes.length] ?? scenes[0];
  const lanes = versions.map((v) => $(`[data-lane="${v.id}"]`));
  await Promise.all(lanes.map(async (lane, i) => {
    const img = $("img", lane);
    $("canvas", lane).style.opacity = 1;
    lane.style.setProperty("--at", FACE[scene.id] ?? "50% 30%");
    img.alt = `${scene[lang]}, ${name(versions[i])}`;
    const { small } = scene.pictures[versions[i].id];
    await fetchPicture(small);
    img.src = small;
    await img.decode().catch(() => {});
  }));
  if (mine !== raceRun) return;
  // The run starts on the small pictures; on a slow link the full ones take several seconds more.
  const sharpen = () => lanes.forEach((lane, i) => loadFull(scene.pictures[versions[i].id].full, () => mine === raceRun, (url) => { $("img", lane).src = url; }));
  const settle = (lane, v) => {
    $("canvas", lane).style.opacity = 0;
    $(".ran", lane).setAttribute("d", cellPath(v.calls));
    $(".clock span", lane).textContent = sec(v.seconds);
    lane.classList.add("done");
  };
  if (!run || still.matches) {
    lanes.forEach((lane, i) => settle(lane, versions[i]));
    return sharpen();
  }
  const field = lanes.map(noiseField);
  sharpen();
  const ran = lanes.map(() => -1);
  lanes.forEach((lane) => lane.classList.remove("done"));
  const start = performance.now();
  const tick = (now) => {
    if (mine !== raceRun) return;
    const spent = Math.max(0, now - start) / 1000;
    lanes.forEach((lane, i) => {
      const v = versions[i];
      if (ran[i] === v.calls) return;
      const step = Math.min(v.calls, Math.floor((spent / v.seconds) * v.calls));
      $(".clock span", lane).textContent = sec(Math.min(spent, v.seconds));
      if (step === ran[i]) return;
      ran[i] = step;
      $(".ran", lane).setAttribute("d", cellPath(step));
      if (step === v.calls) settle(lane, v);
      else field[i](step / v.calls);
    });
    if (spent < slowest.seconds + 0.1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// Time runs along the sheet, and a picture is as wide as the time it took. The sheet ends when the slowest version is done.
const longest = Math.max(...versions.map((v) => Math.max(v.seconds, v.secondsTwoLoras)));
function trackHtml(v, key, span, picks) {
  const runs = Math.ceil(span / v[key] - 0.001), across = v[key] / span;
  const shown = picks.slice(0, runs).filter((_, k) => (k + 0.5) * across < 1);
  return `<div class="track" data-calls="${v.calls}" data-each="${across}" data-runs="${picks.length ? runs : 1}" style="--size:${across}" aria-hidden="true">
    ${shown.map((s, k) => `<img alt="" src="${BLANK}" data-src="${s.pictures[v.id][across > 0.5 ? "full" : "small"]}" style="--at:${k * across};object-position:${(across > 0.5 ? WIDE : FACE)[s.id] ?? "50% 30%"}">`).join("")}<svg><path/></svg></div>`;
}
function speedHtml() {
  const plain = REEL.map(sceneById).filter((s) => s && !s.loras);
  const many = Array.from({ length: 40 }, (_, i) => plain[i % plain.length]);
  const loraScene = scenes.filter((s) => s.loras).slice(-1)[0];
  const row = (v, key, span, picks) => `<div class="time on-${paper.get(v)}${v === original ? " first" : ""}"><p><b>${name(v)}</b><span class="figure">${sec(v[key])}<small>${t().unit}</small></span></p>${trackHtml(v, key, span, picks)}</div>`;
  return `<section class="speed on-pink">${PEGS}
    <div class="sheet plain">
      <h2>${t().speed}</h2>
      <div class="intro"><h3>${t().plain}</h3><p>${t().speedSub}</p></div>
      <div class="times">${versions.map((v) => row(v, "seconds", slowest.seconds, many)).join("")}</div>
    </div>
    <div class="sheet loras">
      <div class="intro"><h3>${t().loras}</h3><p class="note">${t().lorasNote[test.loraTimes]}</p></div>
      <div class="times">${versions.map((v) => row(v, "secondsTwoLoras", longest, [])).join("")}</div>
      ${loraScene ? `<figure><img src="${BLANK}" data-src="${loraScene.pictures[everyday.id].full}" alt="${loraScene[lang]}"><figcaption class="on-${paper.get(everyday)}">${name(everyday)}</figcaption></figure>` : ""}
    </div></section>`;
}
// Cells land on whole device pixels, so a hundred of them keep one width.
function layCells() {
  const dot = 1 / devicePixelRatio, snap = (x) => Math.round(x / dot) * dot;
  $$(".track").forEach((track) => {
    const svg = $("svg", track), down = svg.clientHeight > svg.clientWidth;
    const long = down ? svg.clientHeight : svg.clientWidth, thick = down ? svg.clientWidth : svg.clientHeight;
    const calls = +track.dataset.calls, each = track.dataset.each * long, pitch = each / calls;
    const fill = Math.max(dot, Math.floor((pitch * 0.7) / dot) * dot);
    let d = "";
    for (let k = 0; k < +track.dataset.runs; k++) for (let i = 0; i < calls; i++) {
      const at = snap(k * each + i * pitch);
      if (at + fill > long) break;
      d += down ? `M0 ${at}h${thick}v${fill}h-${thick}z` : `M${at} 0h${fill}v${thick}h-${fill}z`;
    }
    $("path", svg).setAttribute("d", d);
  });
}

const figure = (text) => `<span class="figure">${text.replace(/^(\d+)\s*([^%\d].*)$/, "$1<small>$2</small>")}</span>`;
const leaf = (n) => "<i></i>".repeat(Math.max(n, 0));
const cropHtml = (cls, { scene, x, y, w, h }, v) => {
  const s = sceneById(scene);
  return `<span class="${cls}"><img alt="" src="${BLANK}" data-src="${s.pictures[v.id].full}" style="aspect-ratio:${s.width / s.height};width:${(s.width / w) * 100}%;left:${(-x / w) * 100}%;top:${(-y / h) * 100}%"></span>`;
};
const closeHtml = (v) => (sceneById(CLOSE.scene) ? `<button type="button" class="close-up" data-open="${CLOSE.scene}" data-version="${v.id}" aria-label="${t().lookAt(sceneById(CLOSE.scene))}, ${name(v)}">${cropHtml("bit", CLOSE, v)}</button>` : "");
const topSheet = (v) => `<div class="top-sheet${v.closest ? "" : " none"}"><canvas data-trace="${v.id}" aria-hidden="true"></canvas><p><b class="first">${t().first}</b><b class="second">${name(v)}</b></p></div>`;

// Tracing: dark lines are where a picture is darker than its own slightly wider blur. The original is drawn in blue pencil, the fast version in red; where both agree the line turns to ink.
function blurred(from, w, h, radius) {
  let src = from;
  for (const [step, line, count, along] of [[1, w, h, w], [w, 1, w, h]]) {
    const out = new Float32Array(w * h);
    for (let row = 0; row < count; row++) {
      const base = row * line;
      let sum = 0;
      for (let k = -radius; k <= radius; k++) sum += src[base + clamp(k, 0, along - 1) * step];
      for (let k = 0; k < along; k++) {
        out[base + k * step] = sum / (2 * radius + 1);
        sum += src[base + Math.min(k + radius + 1, along - 1) * step] - src[base + Math.max(k - radius, 0) * step];
      }
    }
    src = out;
  }
  return src;
}
async function traceOf(url) {
  if (!await fetchPicture(url)) return null;
  const img = new Image();
  img.src = url;
  await img.decode();
  const w = img.naturalWidth, h = img.naturalHeight, canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  pen.drawImage(img, 0, 0);
  const { data } = pen.getImageData(0, 0, w, h);
  const near = Math.max(1, Math.round(h / 600));
  const light = new Float32Array(w * h);
  for (let i = 0; i < light.length; i++) light[i] = 0.3 * data[i * 4] + 0.59 * data[i * 4 + 1] + 0.11 * data[i * 4 + 2];
  const wide = blurred(blurred(light, w, h, near * 3), w, h, near * 3), fine = blurred(light, w, h, near);
  return { w, h, line: light.map((_, i) => clamp((wide[i] - fine[i] - 13) / 22, 0, 1)) };
}
const traces = new Map();
const traced = (url) => traces.get(url) ?? traces.set(url, traceOf(url)).get(url);
const pencil = (element, prop) => getComputedStyle(element).getPropertyValue(prop).trim().match(/[\da-f]{2}/gi).map((x) => parseInt(x, 16));
// Lines a pixel apart count as the same line. Where the two agree the line stays pale, so every difference stands out.
function widened({ w, h, line }, reach) {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let most = 0;
    for (let v = Math.max(0, y - reach); v <= Math.min(h - 1, y + reach); v++) for (let u = Math.max(0, x - reach); u <= Math.min(w - 1, x + reach); u++) most = Math.max(most, line[v * w + u]);
    out[y * w + x] = most;
  }
  return out;
}
async function drawTrace(canvas) {
  const alone = canvas.dataset.alone, s = sceneById(alone ?? TRACED.scene);
  if (!s) return;
  const size = alone ? "full" : "small";
  const [under, over] = await Promise.all([(original ?? steady).id, canvas.dataset.trace].map((id) => traced(s.pictures[id][size])));
  if (!under || !over || !canvas.isConnected) return;
  const { w, h } = under, pen = canvas.getContext("2d");
  const cut = alone ? { x: 0, y: 0, size: 1 } : TRACED;
  Object.assign(canvas, { width: Math.round(w * cut.size), height: Math.round(h * cut.size) });
  const [underNear, overNear] = alone ? [under.line, over.line] : [widened(under, 2), widened(over, 2)];
  const calm = alone ? 1 : 0.6;
  const first = pencil(canvas, "--first"), second = pencil(canvas, "--second"), both = pencil(canvas, "--both"), out = pen.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const a = under.line[i], b = over.line[i], blue = alone ? 0 : a * clamp(1.2 - overNear[i] * 1.8, 0, 1), red = alone ? 0 : b * clamp(1.2 - underNear[i] * 1.8, 0, 1), ink = Math.max(a, b) - Math.max(blue, red), sum = blue + red + ink || 1;
    for (let c = 0; c < 3; c++) out.data[i * 4 + c] = (blue * first[c] + red * second[c] + ink * both[c]) / sum;
    out.data[i * 4 + 3] = (ink * calm + Math.min(1, (blue + red) * 2.5)) * 255;
  }
  pen.putImageData(out, -Math.round(w * cut.x), -Math.round(h * cut.y));
}
const tracing = new IntersectionObserver((seen) => seen.filter((entry) => entry.isIntersecting).forEach(({ target }) => {
  tracing.unobserve(target);
  drawTrace(target).catch(() => {});
}), { rootMargin: "900px" });
const drawTraces = () => $$("[data-trace]").forEach((canvas) => { tracing.unobserve(canvas); tracing.observe(canvas); });
function handsSvg(bad) {
  // A whole hand has four fingers and a thumb; a broken one gets a finger too many.
  const reach = (list) => list.map(([x, y, tx, ty]) => `M${x} ${y}L${tx} ${ty}`).join("");
  const whole = `${reach([[7, 15, 4, 6.5], [9.4, 14, 8.6, 3.4], [12, 14, 13.2, 3.4], [14.2, 15, 17.6, 6], [13.500, 19, 20.6, 13.4]])}M8 16h5v3.600h-5z`;
  const extra = `${reach([[6.5, 16, 1.600, 9.4], [7.600, 14.6, 5, 4.6], [9.8, 14, 9.4, 2.4], [12, 14, 13.8, 2.8], [14.2, 15, 18.2, 6], [13.500, 19, 21.4, 13.2]])}M8 16h5v3.600h-5z`;
  return `<svg class="palms" aria-hidden="true">${Array.from({ length: 100 }, (_, i) => `<path class="${i < bad ? "bad" : ""}" data-at="${i}" d="${i < bad ? extra : whole}"/>`).join("")}</svg>`;
}
function layHands() {
  $$(".palms").forEach((svg) => {
    const wide = svg.clientWidth, across = innerWidth <= 900 ? 20 : 10, step = wide / across, size = (step / 24) * 0.96;
    const tall = step * 1.08;
    svg.style.height = `${(100 / across) * tall}px`;
    $$("path", svg).forEach((path) => { const i = +path.dataset.at; path.setAttribute("transform", `translate(${(i % across) * step} ${Math.floor(i / across) * tall}) scale(${size})`); });
  });
}

function qualityHtml() {
  const sign = sceneById(SIGN.scene);
  const detailed = versions.filter((v) => v.detail), judgedBy = (key) => versions.filter((v) => v[key] != null);
  const words = (key, title = t()[key]) => `<div class="words"><h3>${title}</h3><p>${t()[`${key}Sub`]}</p>${t()[`${key}Note`] ? `<p class="note">${t()[`${key}Note`]}</p>` : ""}</div>`;
  const stacks = judgedBy("closest").sort((a, b) => b.closest - a.closest);
  return `<section class="quality on-desk">${PEGS}<h2>${t().quality}</h2>
    ${stacks.length ? `<div class="closest"><div class="words"><h3>${t().closest}</h3><p>${t().closestSub}${lang === "en" ? " " : ""}${sceneById(TRACED.scene) ? t().traced : ""}</p><p class="note">${t().closestNote}</p></div>
      <div class="stacks" style="--groups:${stacks.length};--sheets:${stacks.reduce((sum, v) => sum + Math.max(v.closest - 1, 0), 0)}">${stacks.map((v) => `<div class="stack on-${paper.get(v)}" style="--count:${Math.max(v.closest, 1)}"><div class="fan">${leaf(v.closest - 1)}${topSheet(v)}</div><p><b>${name(v)}</b>${figure(t().closestValue(v))}</p></div>`).join("")}</div></div>` : ""}
    ${detailed.length ? `<div class="detail">${words("detail", t().detail(detailed.every((v) => v.detail.softer * 2 > test.detailPages)))}
      ${original ? `<div class="sample on-${paper.get(original)}">${closeHtml(original)}<b>${name(original)}</b></div>` : ""}
      <div class="strips">${detailed.map((v) => {
        const votes = ["finer", "same", "softer"].map((kind) => [kind, v.detail[kind]]);
        return `<div class="strip on-${paper.get(v)}">${closeHtml(v)}<b>${name(v)}</b><div class="votes">${votes.map(([kind, n], i) => (n ? `<div class="vote ${kind}" style="--share:${n}"><span>${t().votes[i]} ${n}</span><div aria-hidden="true">${leaf(n)}</div></div>` : "")).join("")}</div></div>`;
      }).join("")}</div></div>` : ""}
    ${judged.length ? `<div class="usable"><div class="piles" style="--n:${judged.length}">${judged.map((v) => `<div class="pile on-${paper.get(v)}"><div aria-hidden="true">${"<i class=\"bare\"></i>".repeat(test.scenes - v.usable)}${leaf(v.usable)}</div>${figure(t().usableValue(v))}<b>${name(v)}</b></div>`).join("")}</div>${words("usable")}</div>` : ""}
  </section>
  ${counted.length ? `<section class="hands on-white">${PEGS}${words("hands")}
    <div class="palmset" style="--n:${counted.length}">${counted.map((v) => `<div><p><b>${name(v)}</b>${figure(t().handsValue(v))}</p>${handsSvg(broken(v))}</div>`).join("")}</div></section>` : ""}
  ${sign ? `<section class="signs on-desk">${words("signs")}
    <div class="boards${versions.length % 2 ? " odd" : ""}">${versions.map((v) => `<button type="button" class="on-${paper.get(v)}" data-open="${SIGN.scene}" data-version="${v.id}">${cropHtml("crop", SIGN, v)}<b>${name(v)}</b></button>`).join("")}</div></section>` : ""}`;
}

const view = { scene: 0, a: (original ?? steady).id, b: everyday.id, zoom: 0, cut: 50, x: 0.5, y: 0.5 };
if (view.a === view.b) view.a = versions.find((v) => v.id !== view.b).id;

const compareHtml = () => `
  <section class="compare">${PEGS}<h2>${t().compare}</h2>
    <div class="booth">
      ${["a", "b"].map((side) => {
        const label = side === "a" ? t().left : t().right;
        return `<div class="side ${side}" role="radiogroup" aria-label="${label}">
          ${versions.map((v) => `<button type="button" role="radio" data-side="${side}" data-id="${v.id}">${name(v)}<span class="figure"></span></button>`).join("")}
          <select aria-label="${label}" data-side="${side}">${versions.map((v) => `<option value="${v.id}">${name(v)}</option>`).join("")}</select></div>`;
      }).join(`<div class="stage"></div>`)}
    </div>
    <div class="under"><h3></h3><button type="button" class="act" data-look></button>
      <div class="modes">${t().modes.map((m, i) => `<button type="button" class="mode" data-zoom="${i}">${m}</button>`).join("")}</div></div>
    <div class="scenes">${scenes.map((s, i) => `<button type="button" data-scene="${i}" style="--ar:${s.width / s.height}"><img src="${BLANK}" data-src="${s.pictures[everyday.id].small}" alt="${s[lang]}"></button>`).join("")}</div>
    <p class="note">${t().stripNote}</p>
  </section>`;

const GRIP = `<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M19 16l-8 8 8 8M29 16l8 8-8 8" fill="none" stroke="#fff" stroke-width="4"/></svg>`;

async function showPicture(img, picture) {
  img.dataset.full = picture.full;
  await opened;
  if (!await fetchPicture(picture.small) || img.dataset.full !== picture.full) return;
  img.style.backgroundImage = `url(${picture.small})`;
  img.src = picture.small;
  loadFull(picture.full, () => img.dataset.full === picture.full, (url) => { img.src = url; });
}

function placePanes() {
  const s = scenes[view.scene];
  const w = s.width * view.zoom, h = s.height * view.zoom;
  $$(".pane").forEach((pane) => {
    const fit = (size, room, at) => (size <= room ? (room - size) / 2 : clamp(room / 2 - at * size, room - size, 0));
    const img = $("img", pane);
    img.style.width = `${w}px`;
    img.style.height = `${h}px`;
    img.style.transform = `translate(${fit(w, pane.clientWidth, view.x)}px, ${fit(h, pane.clientHeight, view.y)}px)`;
  });
}
function moveView(dx, dy) {
  const s = scenes[view.scene], pane = $(".pane");
  const half = [pane.clientWidth / s.width / view.zoom / 2, pane.clientHeight / s.height / view.zoom / 2];
  view.x = half[0] > 0.5 ? 0.5 : clamp(view.x - dx / s.width / view.zoom, half[0], 1 - half[0]);
  view.y = half[1] > 0.5 ? 0.5 : clamp(view.y - dy / s.height / view.zoom, half[1], 1 - half[1]);
  placePanes();
}
function setCut(cut) {
  view.cut = clamp(cut, 0, 100);
  const wipe = $(".wipe");
  wipe.style.setProperty("--cut", `${view.cut}%`);
  $(".grip").setAttribute("aria-valuenow", Math.round(view.cut));
  parkSheet();
}
// The two papers under the stage meet exactly where the two pictures meet.
function parkSheet() {
  const box = $(".stage").getBoundingClientRect();
  $(".compare").style.setProperty("--split", `${box.left + (box.width * (view.zoom ? 50 : view.cut)) / 100}px`);
}

function drag(target, { move, tap }) {
  target.addEventListener("pointerdown", (down) => {
    if (down.button) return;
    let last = down, travelled = 0;
    target.setPointerCapture(down.pointerId);
    const onMove = (e) => {
      travelled += Math.abs(e.clientX - last.clientX) + Math.abs(e.clientY - last.clientY);
      if (travelled > 4) move(e, e.clientX - last.clientX, e.clientY - last.clientY);
      last = e;
    };
    const end = (e) => {
      target.removeEventListener("pointermove", onMove);
      target.removeEventListener("pointerup", end);
      target.removeEventListener("pointercancel", end);
      if (e.type === "pointerup" && travelled <= 4) tap?.(e);
    };
    target.addEventListener("pointermove", onMove);
    target.addEventListener("pointerup", end);
    target.addEventListener("pointercancel", end);
  });
}

function drawStage() {
  const s = scenes[view.scene], stage = $(".stage");
  const pair = [view.a, view.b].map((id) => versions.find((v) => v.id === id));
  stage.style.setProperty("--ar", s.width / s.height);
  stage.classList.toggle("close", view.zoom > 0);
  $(".compare").style.setProperty("--left", `var(--sheet-${paper.get(pair[0])})`);
  $(".compare").style.setProperty("--right", `var(--sheet-${paper.get(pair[1])})`);
  $(".compare").style.setProperty("--left-ink", `var(--ink-${paper.get(pair[0])}, var(--ink))`);
  $(".compare").style.setProperty("--right-ink", `var(--ink-${paper.get(pair[1])}, var(--ink))`);
  if (view.zoom) {
    stage.innerHTML = pair.map((v) => `<div class="pane" tabindex="0" role="group" aria-label="${s[lang]}, ${name(v)}"><img src="${BLANK}" alt="${s[lang]}, ${name(v)}"><span class="on-${paper.get(v)}">${name(v)}</span></div>`).join("");
    $$(".pane").forEach((pane) => {
      drag(pane, { move: (_, dx, dy) => moveView(dx, dy) });
      pane.addEventListener("dblclick", () => zoomTo(0));
      pane.addEventListener("keydown", (e) => {
        const step = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] }[e.key];
        if (step) { e.preventDefault(); moveView(...step); }
      });
    });
    moveView(0, 0);
    parkSheet();
  } else {
    stage.innerHTML = `<div class="wipe">${pair.map((v) => `<img src="${BLANK}" alt="${s[lang]}, ${name(v)}">`).join("")}
      <div class="grip" role="slider" tabindex="0" aria-label="${t().slider}" aria-valuemin="0" aria-valuemax="100">${GRIP}</div></div>`;
    const wipe = $(".wipe");
    drag(wipe, {
      move: (e) => { const box = wipe.getBoundingClientRect(); setCut(((e.clientX - box.left) / box.width) * 100); },
      tap: (e) => {
        if (e.target.closest(".grip")) return;
        const box = wipe.getBoundingClientRect();
        zoomTo(closeUp(), (e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height);
      },
    });
    $(".grip").addEventListener("keydown", (e) => {
      const to = { ArrowLeft: view.cut - 4, ArrowRight: view.cut + 4, Home: 0, End: 100 }[e.key];
      if (to != null) { e.preventDefault(); setCut(to); }
    });
    setCut(view.cut);
  }
  $$("img", stage).forEach((img, i) => showPicture(img, s.pictures[pair[i].id]));
}

const closeUp = () => ($(".stage").clientHeight / scenes[view.scene].height > 0.7 ? 2 : 1);
function zoomTo(zoom, x = view.x, y = view.y) {
  Object.assign(view, { zoom, x, y });
  drawCompare();
}

function lookCloser() {
  const [x, y, zoom = view.zoom || closeUp()] = LOOK[scenes[view.scene].id] ?? [0.5, 0.5];
  zoomTo(zoom, x, y);
}

function drawCompare() {
  const s = scenes[view.scene];
  drawStage();
  $(".under h3").textContent = s[lang];
  $("[data-look]").textContent = t().lookAt(s);
  $$("[data-zoom]").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.zoom === view.zoom));
  $$("[data-scene]").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.scene === view.scene));
  $$("[role=radio]").forEach((b) => {
    const on = view[b.dataset.side] === b.dataset.id;
    b.setAttribute("aria-checked", on);
    b.tabIndex = on ? 0 : -1;
    $(".figure", b).innerHTML = `${sec(secondsFor(versions.find((v) => v.id === b.dataset.id), s))}<small>${t().unit}</small>`;
  });
  $$(".side select").forEach((box) => { box.value = view[box.dataset.side]; });
}

function choose(side, id) {
  const other = side === "a" ? "b" : "a";
  if (view[other] === id) view[other] = view[side];
  view[side] = id;
  drawCompare();
}
function openScene(i) {
  view.scene = i;
  [view.x, view.y] = LOOK[scenes[i].id] ?? [0.5, 0.5];
  drawCompare();
}

function chooseHtml() {
  // The heading names two versions in two phrases; each phrase stands on the sheet of its own version.
  const phrases = everyday === steady && !light ? [t().choose] : t().choose.split(/[，,]\s*/);
  const grow = (phrase) => phrase.replace(/\d+(?: NFE)?/, (found) => `<b>${found}</b>`);
  const pick = (v, sceneId, text, i) => {
    const s = sceneById(sceneId) ?? scenes[0];
    return `<article class="on-${paper.get(v)}">${PEGS}<img src="${BLANK}" data-src="${s.pictures[v.id].full}" alt="${s[lang]}"><div><h2>${grow(phrases[i])}</h2><p>${text}</p><code>${v.workflow}</code></div></article>`;
  };
  return `<section class="choose">
    <div class="picks">${pick(everyday, "snow-platform", t().everyday, 0)}${light ? pick(light, "painter", t().light, 1) : everyday === steady ? "" : pick(steady, SIGN.scene, t().steady, 1)}</div>
    <nav class="get" aria-label="${t().get}"><h2>${t().get}</h2>${[["GitHub", REPO[lang]], ["Hugging Face", "https://huggingface.co/kefallrain/comfyui-moss-accel"], ["Civitai", "https://civitai.com/models/3072907"]].map(([site, url]) => `<a href="${url}">${site}<svg viewBox="0 0 48 32" aria-hidden="true"><path d="M0 16h42M28 2l14 14-14 14" fill="none" stroke="currentColor" stroke-width="5"/></svg></a>`).join("")}</nav></section>`;
}

// Chinese has no word breaks, so lines would otherwise split a number from its unit or a heading in mid-phrase.
function keepWords(root) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) walk.currentNode.data = walk.currentNode.data.replace(/(\d) (?=[张秒步处组条]|(?:s|px|GB|MP|NFE)\b)/g, "$1\u00a0");
  if (lang === "en") return;
  $$("h2, h3", root).filter((title) => !title.children.length).forEach((title) => {
    title.replaceChildren(...(title.textContent.match(/[^，]+，?/g) ?? []).map((phrase) => Object.assign(document.createElement("span"), { textContent: phrase })));
  });
}

function draw(run) {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.title = t().page;
  $(".top nav a").href = REPO[lang];
  $$("[data-lang]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.lang === lang));
  $("main").innerHTML = `${openHtml()}${speedHtml()}${compareHtml()}${qualityHtml()}${chooseHtml()}`;
  $("#foot").innerHTML = `${PEGS}<div><p class="by">${t().by}</p><p>${t().foot}</p><p>${t().thanks} <a href="https://arxiv.org/abs/2503.07274">AGD</a>${lang === "zh" ? "、" : " and "}<a href="https://arxiv.org/abs/2609.38154">LongLive-Plug</a></p><p>${t().fonts}</p></div><canvas data-trace="${(original ?? steady).id}" data-alone="snow-platform" aria-hidden="true"></canvas>`;
  keepWords(document.body);
  layCells();
  layHands();
  near.disconnect();
  tracing.disconnect();
  opened = race(run);
  drawCompare();
  opened.then(() => { $$("img[data-src]").forEach((img) => near.observe(img)); drawTraces(); });
}

document.addEventListener("click", (e) => {
  const hit = (selector) => e.target.closest(selector);
  let el;
  if ((el = hit("[data-lang]"))) {
    lang = el.dataset.lang;
    try { localStorage.setItem("lang", lang); } catch { /* private window */ }
    draw(false);
  } else if (hit("[data-again]")) {
    raceAt++;
    race(true);
  } else if ((el = hit("[role=radio]"))) {
    choose(el.dataset.side, el.dataset.id);
  } else if ((el = hit("[data-scene]"))) {
    openScene(+el.dataset.scene);
  } else if ((el = hit("[data-zoom]"))) {
    zoomTo(+el.dataset.zoom);
  } else if (hit("[data-look]")) {
    lookCloser();
  } else if ((el = hit("[data-open]"))) {
    view.b = el.dataset.version;
    if (view.a === view.b || el.dataset.open !== SIGN.scene) view.a = (view.b === original?.id ? everyday : original ?? steady).id;
    openScene(scenes.findIndex((s) => s.id === el.dataset.open));
    lookCloser();
    $(".booth").scrollIntoView();
  }
});
document.addEventListener("change", (e) => {
  if (e.target.matches(".side select")) choose(e.target.dataset.side, e.target.value);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && view.zoom) zoomTo(0);
  const radio = e.target.closest?.("[role=radio]");
  const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
  if (!radio || !step) return;
  e.preventDefault();
  const at = versions.findIndex((v) => v.id === radio.dataset.id);
  const next = versions[(at + step + versions.length) % versions.length].id;
  choose(radio.dataset.side, next);
  $(`[role=radio][data-side=${radio.dataset.side}][data-id="${next}"]`).focus();
});
addEventListener("resize", () => { layCells(); layHands(); parkSheet(); if (view.zoom) moveView(0, 0); });

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawTraces);

[view.x, view.y] = LOOK[scenes[0].id] ?? [0.5, 0.5];
draw(true);
