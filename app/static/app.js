/* TrashVision front-end: upload / camera -> detect -> canvas overlay + lists */

const state = {
  meta: null,
  file: null,
  image: null,        // HTMLImageElement of the current picture
  objectUrl: null,
  result: null,
  activeId: null,
  conf: 0.25,
  iou: 0.5,
  busy: false,
  kbCategory: "all",
  kbQuery: "",
};

const $ = (sel) => document.querySelector(sel);
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");

/* --------------------------------------------------------------- bootstrap */
async function loadMeta() {
  try {
    state.meta = await (await fetch("/api/meta")).json();
    renderCategoryCards();
    renderChips();
    renderKnowledge();
    $("#footerStat").textContent =
      `类别 ${state.meta.classes.length} 类 · 速查 ${state.meta.knowledge.length} 条`;
  } catch (err) {
    console.error("meta 加载失败", err);
  }
}

async function pollHealth() {
  const badge = $("#modelBadge");
  const check = async () => {
    try {
      const h = await (await fetch("/api/health")).json();
      if (h.model.loaded) {
        badge.className = "badge badge--ok";
        badge.textContent = `模型就绪 · ${h.model.params_m}M 参数`;
        badge.title = h.weights;
        return true;
      }
      if (h.status === "model-missing") {
        badge.className = "badge badge--error";
        badge.textContent = "模型未就绪";
        badge.title = h.model.error || "";
        return true;
      }
      badge.className = "badge badge--loading";
      badge.textContent = "模型加载中…";
      return false;
    } catch {
      badge.className = "badge badge--error";
      badge.textContent = "后端未连接";
      return false;
    }
  };
  if (await check()) return;
  const timer = setInterval(async () => {
    if (await check()) clearInterval(timer);
  }, 2500);
}

/* ------------------------------------------------------------------- image */
function setImage(file, { autodetect = true } = {}) {
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.file = file;
  state.objectUrl = URL.createObjectURL(file);
  state.result = null;
  state.activeId = null;

  const img = new Image();
  img.onload = () => {
    state.image = img;
    $("#stage").classList.remove("is-empty");
    $(".canvas-wrap").hidden = false;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    draw();
    $("#btnDetect").disabled = false;
    $("#btnReset").disabled = false;
    if (autodetect) detect();
  };
  img.onerror = () => showHint("图片解码失败，请换一张图片试试。");
  img.src = state.objectUrl;
}

function reset() {
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.file = state.image = state.result = null;
  state.objectUrl = null;
  state.activeId = null;
  $("#fileInput").value = "";
  $(".canvas-wrap").hidden = true;
  $("#stage").classList.add("is-empty");
  $(".stage-empty").textContent = "识别结果会显示在这里";
  $("#btnDetect").disabled = true;
  $("#btnReset").disabled = true;
  $("#items").innerHTML = "";
  $("#inferTime").textContent = "";
  renderCategoryCards();
  showHint("上传或拍摄一张图片，系统会用 YOLO 检测其中的垃圾物品，并依据《生活垃圾分类标志》归入四分类。");
}

/* ------------------------------------------------------------------ detect */
async function detect() {
  if (!state.file || state.busy) return;
  state.busy = true;
  const btn = $("#btnDetect");
  btn.disabled = true;
  btn.textContent = "识别中…";

  const form = new FormData();
  form.append("file", state.file, state.file.name || "capture.jpg");
  form.append("conf", state.conf);
  form.append("iou", state.iou);

  try {
    const resp = await fetch("/api/detect", { method: "POST", body: form });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }
    state.result = await resp.json();
    renderResult();
  } catch (err) {
    showHint(`识别失败：${err.message}`);
  } finally {
    state.busy = false;
    btn.disabled = false;
    btn.textContent = "开始识别";
  }
}

/* ------------------------------------------------------------------ render */
function renderResult() {
  const r = state.result;
  if (!r) return;
  draw();

  $("#inferTime").textContent = `${r.inference_ms} ms · ${r.width}×${r.height}`;

  if (!r.items.length) {
    $("#items").innerHTML = "";
    showHint("没有检测到置信度足够高的垃圾物品。可以调低「置信度阈值」再试一次，或换一张主体更清晰的图片。", "warn");
  } else {
    const cats = r.items
      .map((it) => it.category_cn)
      .filter((v, i, a) => a.indexOf(v) === i);
    if (r.count >= 5) {
      // 实测：每图 5 个以上物体时召回明显下降，主动提示用户靠近拍
      showHint(
        `共识别到 ${r.count} 个物品，涉及 ${cats.join("、")}。场景较杂时密集、偏小的物品容易漏检，靠近分别拍摄会更准。`,
        "warn"
      );
    } else {
      showHint(`共识别到 ${r.count} 个物品，涉及 ${cats.join("、")}。点击列表项可在图中定位对应框。`);
    }
    renderItems();
  }
  renderCategoryCards();
}

function renderCategoryCards() {
  const host = $("#summary");
  const meta = state.meta;
  if (!meta) return;
  const summary = (state.result && state.result.summary) || {};
  host.innerHTML = "";
  for (const cat of meta.categories) {
    const count = summary[cat.key] || 0;
    const card = document.createElement("div");
    card.className = "cat-card" + (count > 0 ? " is-hit" : "");
    card.style.setProperty("--cat-color", cat.color);
    card.innerHTML = `
      <div class="cat-name">${cat.cn}</div>
      <div class="cat-count" style="color:${cat.color}">${count}</div>`;
    card.title = cat.desc;
    host.appendChild(card);
  }
}

function renderItems() {
  const host = $("#items");
  host.innerHTML = "";
  const items = state.result.items;
  items.forEach((it, i) => {
    const li = document.createElement("li");
    li.className = "item";
    li.style.setProperty("--cat-color", it.color);
    li.dataset.id = it.id;
    li.innerHTML = `
      <span class="idx">${i + 1}</span>
      <span>
        <span class="name">${it.class_cn}</span>
        <span class="meta"> · ${it.category_cn} · ${it.hint}</span>
      </span>
      <span class="conf">${(it.conf * 100).toFixed(0)}%</span>`;
    li.addEventListener("mouseenter", () => { state.activeId = it.id; draw(); });
    li.addEventListener("mouseleave", () => { state.activeId = null; draw(); });
    li.addEventListener("click", () => {
      state.activeId = state.activeId === it.id ? null : it.id;
      draw();
      [...host.children].forEach((n) =>
        n.classList.toggle("is-active", Number(n.dataset.id) === state.activeId)
      );
    });
    host.appendChild(li);
  });
}

function showHint(text, tone) {
  const box = $("#resultHint");
  box.textContent = text || "";
  box.classList.toggle("is-warn", tone === "warn");
}

/* ------------------------------------------------------------------ canvas */
function draw() {
  if (!state.image) return;
  const img = state.image;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);

  const items = (state.result && state.result.items) || [];
  const stroke = Math.max(2, Math.round(Math.min(canvas.width, canvas.height) / 260));
  const fontSize = Math.max(13, Math.round(Math.min(canvas.width, canvas.height) / 34));

  for (const it of items) {
    const [x1, y1, x2, y2] = it.box;
    const active = state.activeId === it.id;
    ctx.lineWidth = active ? stroke * 2 : stroke;
    ctx.strokeStyle = it.color;
    ctx.globalAlpha = active ? 1 : 0.85;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (active) {
      ctx.globalAlpha = 0.14;
      ctx.fillStyle = it.color;
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    }
    ctx.globalAlpha = 1;

    const label = `${it.class_cn} ${(it.conf * 100).toFixed(0)}%`;
    ctx.font = `600 ${fontSize}px "Microsoft YaHei", sans-serif`;
    const pad = fontSize * 0.4;
    const w = ctx.measureText(label).width + pad * 2;
    const h = fontSize * 1.6;
    let ly = y1 - h;
    if (ly < 0) ly = y1;
    ctx.fillStyle = it.color;
    roundRect(ctx, x1, ly, w, h, 6);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x1 + pad, ly + h / 2 + 1);
  }
}

function roundRect(c, x, y, w, h, r) {
  c.beginPath();
  c.moveTo(x + r, y);
  c.arcTo(x + w, y, x + w, y + h, r);
  c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r);
  c.arcTo(x, y, x + w, y, r);
  c.closePath();
}

/* ------------------------------------------------------------------ camera */
let mediaStream = null;
async function toggleCamera() {
  const wrap = $(".camera-wrap");
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
    wrap.classList.remove("is-live");
    $("#btnCamera").textContent = "开启摄像头";
    $("#btnCapture").disabled = true;
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 } },
      audio: false,
    });
    $("#video").srcObject = mediaStream;
    await $("#video").play();
    wrap.classList.add("is-live");
    $("#btnCamera").textContent = "关闭摄像头";
    $("#btnCapture").disabled = false;
  } catch (err) {
    showHint(`无法访问摄像头：${err.message}。可改用「上传图片」。`);
  }
}

function captureFrame() {
  const video = $("#video");
  if (!mediaStream || !video.videoWidth) return;
  const off = document.createElement("canvas");
  off.width = video.videoWidth;
  off.height = video.videoHeight;
  off.getContext("2d").drawImage(video, 0, 0);
  off.toBlob((blob) => {
    if (!blob) return;
    document.querySelector('[data-tab="upload"]').click();
    setImage(new File([blob], "camera.jpg", { type: "image/jpeg" }));
  }, "image/jpeg", 0.92);
}

/* --------------------------------------------------------------- knowledge */
function renderChips() {
  const host = $("#kbFilter");
  const cats = [{ key: "all", cn: "全部", color: "#0f8a5f" }, ...state.meta.categories];
  host.innerHTML = "";
  for (const c of cats) {
    const b = document.createElement("button");
    b.className = "chip" + (state.kbCategory === c.key ? " is-active" : "");
    b.style.setProperty("--chip-color", c.color);
    b.textContent = c.cn;
    b.onclick = () => {
      state.kbCategory = c.key;
      renderChips();
      renderKnowledge();
    };
    host.appendChild(b);
  }
}

function renderKnowledge() {
  const host = $("#knowledge");
  if (!state.meta) return;
  const q = state.kbQuery.trim().toLowerCase();
  const colorOf = Object.fromEntries(state.meta.categories.map((c) => [c.key, c.color]));
  const nameOf = Object.fromEntries(state.meta.categories.map((c) => [c.key, c.cn]));
  const rows = state.meta.knowledge.filter(
    (k) =>
      (state.kbCategory === "all" || k.category === state.kbCategory) &&
      (!q || k.name.toLowerCase().includes(q) || k.tip.includes(q))
  );
  host.innerHTML = "";
  if (!rows.length) {
    host.innerHTML = '<li style="display:block;color:#8b97a5">没有匹配的物品</li>';
    return;
  }
  for (const k of rows) {
    const li = document.createElement("li");
    li.innerHTML = `
      <span>
        <span class="kb-name">${k.name}</span>
        <div class="kb-tip">${k.tip}</div>
      </span>
      <span class="kb-cat" style="background:${colorOf[k.category]}">${nameOf[k.category]}</span>`;
    host.appendChild(li);
  }
}

/* ---------------------------------------------------------------- bindings */
function bindTabs() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("is-active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("is-active"));
      tab.classList.add("is-active");
      $(`#tab${tab.dataset.tab === "upload" ? "Upload" : "Camera"}`).classList.add("is-active");
    });
  });
}

function bindUpload() {
  const dz = $("#dropzone");
  dz.addEventListener("click", () => $("#fileInput").click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") $("#fileInput").click();
  });
  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("is-over");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("is-over");
    })
  );
  dz.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) setImage(file);
  });
  $("#fileInput").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) setImage(file);
  });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) setImage(item.getAsFile());
  });
}

function bindSamples() {
  fetch("/api/samples")
    .then((r) => r.json())
    .then(({ samples }) => {
      const host = $("#sampleList");
      if (!samples.length) {
        host.innerHTML = '<span class="muted">把图片放到 data/samples 目录即可出现在这里</span>';
        return;
      }
      for (const name of samples.slice(0, 8)) {
        const img = document.createElement("img");
        img.src = `/api/samples/${encodeURIComponent(name)}`;
        img.alt = name;
        img.title = name;
        img.onclick = async () => {
          const blob = await (await fetch(img.src)).blob();
          setImage(new File([blob], name, { type: blob.type || "image/jpeg" }));
        };
        host.appendChild(img);
      }
      // Deep link: /?sample=sample_01.jpg opens a demo image straight away.
      const wanted = new URLSearchParams(location.search).get("sample");
      if (wanted && samples.includes(wanted)) {
        fetch(`/api/samples/${encodeURIComponent(wanted)}`)
          .then((r) => r.blob())
          .then((blob) => setImage(new File([blob], wanted, { type: blob.type || "image/jpeg" })));
      }
    })
    .catch(() => {});
}

function bindControls() {
  $("#conf").addEventListener("input", (e) => {
    state.conf = Number(e.target.value);
    $("#confValue").textContent = state.conf.toFixed(2);
  });
  $("#iou").addEventListener("input", (e) => {
    state.iou = Number(e.target.value);
    $("#iouValue").textContent = state.iou.toFixed(2);
  });
  $("#btnDetect").addEventListener("click", detect);
  $("#btnReset").addEventListener("click", reset);
  $("#btnCamera").addEventListener("click", toggleCamera);
  $("#btnCapture").addEventListener("click", captureFrame);

  $("#kbSearch").addEventListener("input", (e) => {
    state.kbQuery = e.target.value;
    renderKnowledge();
  });

  const dlg = $("#aboutDialog");
  $("#btnAbout").addEventListener("click", () => dlg.showModal());
  $("#btnCloseAbout").addEventListener("click", () => dlg.close());
}

bindTabs();
bindUpload();
bindControls();
bindSamples();
loadMeta();
pollHealth();
