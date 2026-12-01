const TARGET_AGES = [15, 25, 35, 45, 55, 65];
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const POLL_INTERVAL_MS = 500;
const TASK_TIMEOUT_MS = 90_000;
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const JPEG_SIGNATURE = [0xff, 0xd8, 0xff];

const input = document.querySelector('#portrait-input');
const dropZone = document.querySelector('#drop-zone');
const uploadEmpty = document.querySelector('#upload-empty');
const originalImage = document.querySelector('#original-image');
const fileName = document.querySelector('#file-name');
const fileError = document.querySelector('#file-error');
const chooseButton = document.querySelector('#choose-photo');
const removeButton = document.querySelector('#remove-photo');
const generateButton = document.querySelector('#generate');
const generationError = document.querySelector('#generation-error');
const results = document.querySelector('#results');
const resultStatus = document.querySelector('#result-status');
const ageTemplate = document.querySelector('#age-card');

const ageCards = TARGET_AGES.map((age) => {
  const item = ageTemplate.content.firstElementChild.cloneNode(true);
  const image = item.querySelector('img');
  item.querySelector('strong').textContent = age;
  results.append(item);
  return {
    age,
    image,
    empty: item.querySelector('.result-empty'),
    label: item.querySelector('.placeholder-label'),
  };
});

let selectedPhoto = null;
let selection = 0;
let activeRequest = null;

function renderResults(entries = [], placeholder = false) {
  const urls = new Map(entries.map(({ age, url }) => [age, url]));
  for (const card of ageCards) {
    const url = urls.get(card.age);
    if (url) {
      card.image.alt = placeholder ? `${card.age} 岁卡片的原图占位预览` : `${card.age} 岁人像`;
      card.image.src = url;
    } else {
      card.image.removeAttribute('src');
    }
    card.image.hidden = !url;
    card.label.hidden = !url || !placeholder;
    card.empty.hidden = Boolean(url);
  }
  resultStatus.textContent = entries.length ? `已显示 ${entries.length} 张${placeholder ? '占位图' : '结果图'}` : '等待生成';
  resultStatus.classList.toggle('has-results', entries.length > 0);
}

function clearPhoto() {
  activeRequest?.abort();
  activeRequest = null;
  originalImage.hidden = true;
  originalImage.removeAttribute('src');
  uploadEmpty.hidden = false;
  dropZone.classList.remove('has-image');
  fileName.hidden = true;
  fileName.textContent = '';
  fileError.textContent = '';
  generationError.textContent = '';
  removeButton.hidden = true;
  chooseButton.textContent = '选择照片';
  generateButton.disabled = true;
  generateButton.textContent = '生成预览';
  renderResults();
  if (selectedPhoto) {
    URL.revokeObjectURL(selectedPhoto.url);
    selectedPhoto = null;
  }
}

async function readImageType(file) {
  const header = new Uint8Array(await file.slice(0, PNG_SIGNATURE.length).arrayBuffer());
  if (PNG_SIGNATURE.every((byte, index) => header[index] === byte)) return 'image/png';
  if (JPEG_SIGNATURE.every((byte, index) => header[index] === byte)) return 'image/jpeg';
  return null;
}

async function selectPhoto(files) {
  if (files.length === 0) return;
  const request = ++selection;
  clearPhoto();

  if (files.length !== 1) {
    fileError.textContent = '每次只处理一张照片，请重新选择。';
    return;
  }
  const file = files[0];
  if (file.size > MAX_IMAGE_BYTES) {
    fileError.textContent = '照片超过 10 MB，请压缩后重新选择。';
    return;
  }

  fileName.textContent = '正在读取照片…';
  fileName.hidden = false;
  let candidateUrl;
  try {
    const type = await readImageType(file);
    if (request !== selection) return;
    if (!type) {
      fileName.hidden = true;
      fileError.textContent = '请选择有效的 JPG 或 PNG 照片。';
      return;
    }

    candidateUrl = URL.createObjectURL(file.slice(0, file.size, type));
    const image = new Image();
    image.src = candidateUrl;
    await image.decode();
    if (request !== selection) {
      URL.revokeObjectURL(candidateUrl);
      return;
    }
  } catch {
    if (candidateUrl) URL.revokeObjectURL(candidateUrl);
    if (request === selection) {
      fileName.hidden = true;
      fileError.textContent = '无法读取这张照片，请换一张清晰的 JPG 或 PNG。';
    }
    return;
  }

  selectedPhoto = { file, url: candidateUrl };
  originalImage.src = candidateUrl;
  originalImage.hidden = false;
  uploadEmpty.hidden = true;
  dropZone.classList.add('has-image');
  fileName.textContent = file.name;
  removeButton.hidden = false;
  chooseButton.textContent = '更换照片';
  generateButton.disabled = false;
}

async function requestJson(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    options.signal.throwIfAborted();
    throw new Error('无法连接本机服务，请确认服务已启动。');
  }

  const payload = await response.json().catch(() => null);
  options.signal.throwIfAborted();
  if (!response.ok) {
    throw new Error(payload?.error?.message ?? `请求失败（HTTP ${response.status}），请重试。`);
  }
  if (!payload) throw new Error('服务没有返回有效数据，请重试。');
  return payload;
}

async function waitForResults(task, signal) {
  const taskId = task.task_id;
  if (typeof taskId !== 'string' || !taskId) throw new Error('服务没有返回任务编号，请重试。');

  while (true) {
    if (task.status === 'completed') return task;
    if (task.status === 'failed') throw new Error(task.error?.message ?? '未能生成预览，请重试。');
    if (task.status !== 'queued' && task.status !== 'processing') {
      throw new Error('服务返回了无法识别的任务状态，请重试。');
    }

    resultStatus.textContent = task.status === 'queued' ? '等待处理' : '正在生成预览';
    await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
    signal.throwIfAborted();
    task = await requestJson(`/api/tasks/${encodeURIComponent(taskId)}`, { signal });
  }
}

async function generatePreview() {
  if (!selectedPhoto || activeRequest) return;
  renderResults();
  generationError.textContent = '';
  if (location.protocol === 'file:') {
    generationError.textContent = '请先启动本机服务，再用服务地址打开网页（启动方式见 README）。';
    return;
  }

  const controller = new AbortController();
  activeRequest = controller;
  const { signal } = controller;
  const timer = setTimeout(() => controller.abort(new Error('等待生成超时，请重试。')), TASK_TIMEOUT_MS);
  generateButton.disabled = true;
  generateButton.textContent = '处理中…';
  resultStatus.textContent = '正在上传照片';

  const body = new FormData();
  body.append('image', selectedPhoto.file);
  try {
    const accepted = await requestJson('/api/generate', { method: 'POST', body, signal });
    const finished = await waitForResults(accepted, signal);
    signal.throwIfAborted();
    if (!Array.isArray(finished.results) || finished.results.length !== TARGET_AGES.length ||
        !TARGET_AGES.every((age) => finished.results.some((entry) => entry?.age === age && typeof entry.url === 'string' && entry.url))) {
      throw new Error('服务返回的年龄结果不完整，请重试。');
    }
    renderResults(finished.results, finished.placeholder === true);
  } catch (error) {
    if (activeRequest !== controller) return;
    resultStatus.textContent = '生成失败';
    generationError.textContent = error.message || '未能生成预览，请重试。';
  } finally {
    clearTimeout(timer);
    if (activeRequest === controller) {
      activeRequest = null;
      generateButton.disabled = false;
      generateButton.textContent = '生成预览';
    }
  }
}

chooseButton.addEventListener('click', () => input.click());
input.addEventListener('change', () => {
  const files = Array.from(input.files);
  input.value = '';
  selectPhoto(files);
});

dropZone.addEventListener('dragover', (event) => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  dropZone.classList.add('is-dragging');
});
dropZone.addEventListener('dragleave', (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove('is-dragging');
});
dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropZone.classList.remove('is-dragging');
  selectPhoto(Array.from(event.dataTransfer.files));
});

removeButton.addEventListener('click', () => {
  ++selection;
  clearPhoto();
  chooseButton.focus();
});

generateButton.addEventListener('click', generatePreview);
