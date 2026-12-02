"use strict";

const ages = [15, 25, 35, 45, 55, 65];
const maxFileSize = 10 * 1024 * 1024;
const maxImagePixels = 24_000_000;
const byId = (id) => document.getElementById(id);
const dropZone = byId("drop-zone");
const fileInput = byId("file-input");
const chooseFile = byId("choose-file");
const replaceFile = byId("replace-file");
const uploadPreview = byId("upload-preview");
const generateButton = byId("generate-button");
const generateLabel = byId("generate-label");
const spinner = generateButton.querySelector(".spinner");
const statusNote = byId("studio-status");
const resultsSection = byId("results");
const resultsGrid = byId("results-grid");
const dialog = byId("image-dialog");

let file = null;
let previewUrl = "";
let previewRevision = 0;
let busy = false;
let currentResults = [];
let activeResult = 0;

function showStatus(message, kind = "") {
  statusNote.textContent = message;
  statusNote.classList.toggle("is-error", kind === "error");
  statusNote.classList.toggle("is-success", kind === "success");
}

function setBusy(isBusy) {
  busy = isBusy;
  generateButton.disabled = isBusy || !file;
  chooseFile.disabled = isBusy;
  replaceFile.disabled = isBusy;
  fileInput.disabled = isBusy;
  spinner.hidden = !isBusy;
  generateLabel.textContent = isBusy ? "正在生成人像" : "生成六张人像";
}

function clearResults() {
  resultsSection.hidden = true;
  resultsGrid.replaceChildren();
  byId("download-all").removeAttribute("href");
  currentResults = [];
}

function showPreview(show) {
  byId("drop-content").hidden = show;
  byId("preview-content").hidden = !show;
  dropZone.classList.toggle("has-photo", show);
}

async function selectFile(candidate) {
  const revision = ++previewRevision;
  file = null;
  clearResults();
  setBusy(false);
  showPreview(false);
  uploadPreview.removeAttribute("src");
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = "";
  }

  if (!candidate || (candidate.type ? !["image/jpeg", "image/png"].includes(candidate.type)
    : !/\.(jpe?g|png)$/i.test(candidate.name))) {
    showStatus("请选择一张 JPG 或 PNG 照片。", "error");
    return;
  }
  if (candidate.size > maxFileSize) {
    showStatus("照片超过 10 MB，请缩小后再上传。", "error");
    return;
  }

  showStatus("正在读取照片…");
  const nextUrl = URL.createObjectURL(candidate);
  previewUrl = nextUrl;
  uploadPreview.src = nextUrl;
  try {
    await uploadPreview.decode();
  } catch {
    if (revision === previewRevision) {
      URL.revokeObjectURL(nextUrl);
      previewUrl = "";
      uploadPreview.removeAttribute("src");
      showStatus("这张照片无法读取，请换一张试试。", "error");
    }
    return;
  }
  if (revision !== previewRevision) return;
  if (uploadPreview.naturalWidth * uploadPreview.naturalHeight > maxImagePixels) {
    URL.revokeObjectURL(nextUrl);
    previewUrl = "";
    uploadPreview.removeAttribute("src");
    showStatus("照片超过 2400 万像素，请缩小尺寸后再上传。", "error");
    return;
  }
  file = candidate;
  showPreview(true);
  setBusy(false);
  showStatus("照片已就绪，可以生成六个目标年龄。");
}

chooseFile.addEventListener("click", () => fileInput.click());
replaceFile.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) void selectFile(fileInput.files[0]);
  fileInput.value = "";
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = busy ? "none" : "copy";
    if (!busy) dropZone.classList.add("is-dragging");
  });
}
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("is-dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("is-dragging");
  if (busy || !event.dataTransfer.files.length) return;
  if (event.dataTransfer.files.length !== 1) {
    showStatus("每次请选择一张照片。", "error");
    return;
  }
  void selectFile(event.dataTransfer.files[0]);
});

async function requestJson(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error?.message || `请求失败（HTTP ${response.status}）。`);
  return data;
}

const sleep = (delay) => new Promise((resolve) => window.setTimeout(resolve, delay));

async function waitForTask(taskId) {
  const deadline = Date.now() + 180000;
  let droppedPolls = 0;
  showStatus("已提交，等待模型处理…");
  while (Date.now() < deadline) {
    await sleep(650);
    let task;
    try {
      task = await requestJson(`/api/tasks/${encodeURIComponent(taskId)}`);
      droppedPolls = 0;
    } catch (error) {
      if (!(error instanceof TypeError) || ++droppedPolls > 3) throw error;
      showStatus("连接短暂中断，正在重新获取进度…");
      continue;
    }
    if (task.status === "completed") return task;
    if (task.status === "failed") throw new Error(task.error?.message || "模型未能完成生成。");
    if (task.status === "processing") showStatus("模型正在生成六张人像，请稍等…");
    else if (task.status !== "queued") throw new Error("暂时无法读取生成进度，请重试。");
  }
  throw new Error("等待时间较长，请稍后重新尝试。");
}

generateButton.addEventListener("click", async () => {
  if (busy || !file) return;
  setBusy(true);
  clearResults();
  showStatus("正在上传照片…");
  try {
    const form = new FormData();
    form.set("image", file);
    const initial = await requestJson("/api/generate", { method: "POST", body: form });
    if (!initial.task_id) throw new Error("服务未返回任务编号，请重试。");
    const result = await waitForTask(initial.task_id);
    renderResults(result);
    showStatus("已生成六张人像。", "success");
    byId("results-title").focus({ preventScroll: true });
    resultsSection.scrollIntoView({ block: "start" });
  } catch (error) {
    const message = error instanceof TypeError ? "无法连接到模型服务，请确认服务正在运行。" : error.message;
    showStatus(message, "error");
  } finally {
    setBusy(false);
  }
});

function renderResults(payload) {
  const byAge = new Map((payload.results ?? []).map((result) => [result.age, result]));
  if (!payload.zip_url || byAge.size !== ages.length || ages.some((age) => !byAge.get(age)?.url)) {
    throw new Error("服务返回的年龄结果不完整，请重试。");
  }

  const cards = document.createDocumentFragment();
  currentResults = ages.map((age) => byAge.get(age));
  currentResults.forEach((result, index) => {
    const card = document.createElement("article");
    card.className = "result-card";
    const imageButton = document.createElement("button");
    imageButton.className = "result-image-button";
    imageButton.type = "button";
    imageButton.setAttribute("aria-label", `查看 ${result.age} 岁大图`);
    imageButton.addEventListener("click", () => {
      updateDialog(index);
      dialog.showModal();
    });
    const image = document.createElement("img");
    image.width = 1024;
    image.height = 1024;
    image.alt = `${result.age} 岁模拟人像`;
    image.src = result.url;
    imageButton.append(image);

    const meta = document.createElement("div");
    meta.className = "result-meta";
    const age = document.createElement("strong");
    age.textContent = `${result.age} 岁`;
    const download = document.createElement("a");
    download.className = "mini-button";
    download.href = result.download_url || result.url;
    download.download = `${result.age}.png`;
    download.textContent = "下载";
    download.setAttribute("aria-label", `下载 ${result.age} 岁 PNG`);
    meta.append(age, download);
    card.append(imageButton, meta);
    cards.append(card);
  });
  resultsGrid.replaceChildren(cards);
  const zip = byId("download-all");
  zip.href = payload.zip_url;
  zip.download = "age-portraits.zip";
  resultsSection.hidden = false;
}

function updateDialog(index) {
  const length = currentResults.length;
  activeResult = (index + length) % length;
  const result = currentResults[activeResult];
  const image = byId("dialog-image");
  image.alt = `${result.age} 岁模拟人像`;
  image.src = result.url;
  byId("image-dialog-title").textContent = `${result.age} 岁模拟人像`;
  const download = byId("download-current");
  download.href = result.download_url || result.url;
  download.download = `${result.age}.png`;
}

byId("previous-result").addEventListener("click", () => updateDialog(activeResult - 1));
byId("next-result").addEventListener("click", () => updateDialog(activeResult + 1));
dialog.addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    updateDialog(activeResult + (event.key === "ArrowLeft" ? -1 : 1));
  }
});
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close();
});

const exampleButtons = [...document.querySelectorAll(".example-controls button")];
const demoGenerated = byId("demo-generated");
const demoOriginal = byId("demo-original");
let exampleRevision = 0;

function noteMissingExample() {
  byId("example-missing").hidden = false;
  for (const button of exampleButtons) button.disabled = true;
}

function watchImage(image, onMissing) {
  const hide = () => { image.hidden = true; onMissing(); };
  image.addEventListener("error", hide);
  if (image.complete && !image.naturalWidth) hide();
}

watchImage(demoOriginal, noteMissingExample);
watchImage(demoGenerated, noteMissingExample);
const heroVisual = document.querySelector(".hero-visual");
for (const image of heroVisual.querySelectorAll("img")) {
  watchImage(image, () => {
    heroVisual.classList.add("assets-unavailable");
    heroVisual.setAttribute("aria-label", "三个目标年龄");
    heroVisual.querySelector(".hero-caption").textContent = "目标年龄";
  });
}

for (const button of exampleButtons) {
  button.addEventListener("click", async () => {
    if (button.getAttribute("aria-pressed") === "true") {
      ++exampleRevision;
      return;
    }
    const revision = ++exampleRevision;
    const age = button.dataset.age;
    const next = new Image();
    next.src = `assets/portrait-${age}.webp`;
    try {
      await next.decode();
    } catch {
      if (revision === exampleRevision) noteMissingExample();
      return;
    }
    if (revision !== exampleRevision) return;
    demoGenerated.src = next.src;
    demoGenerated.alt = `${age} 岁模拟人像`;
    byId("demo-target").textContent = `${age} 岁模拟`;
    for (const choice of exampleButtons) choice.setAttribute("aria-pressed", String(choice === button));
  });
}
