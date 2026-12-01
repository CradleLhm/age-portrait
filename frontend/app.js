const TARGET_AGES = [15, 25, 35, 45, 55, 65];
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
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
const results = document.querySelector('#results');
const resultStatus = document.querySelector('#result-status');
const ageTemplate = document.querySelector('#age-card');

const ageCards = TARGET_AGES.map((age) => {
  const item = ageTemplate.content.firstElementChild.cloneNode(true);
  const image = item.querySelector('img');
  item.querySelector('strong').textContent = age;
  image.alt = `${age} 岁卡片的原图占位预览`;
  results.append(item);
  return {
    image,
    empty: item.querySelector('.result-empty'),
    label: item.querySelector('.placeholder-label'),
  };
});

let imageUrl = null;
let selection = 0;

function renderResults(url = null) {
  for (const card of ageCards) {
    if (url) {
      card.image.src = url;
    } else {
      card.image.removeAttribute('src');
    }
    card.image.hidden = !url;
    card.label.hidden = !url;
    card.empty.hidden = Boolean(url);
  }
  resultStatus.textContent = url ? `已显示 ${TARGET_AGES.length} 张占位图` : '等待生成';
  resultStatus.classList.toggle('has-results', Boolean(url));
}

function clearPhoto() {
  originalImage.hidden = true;
  originalImage.removeAttribute('src');
  uploadEmpty.hidden = false;
  dropZone.classList.remove('has-image');
  fileName.hidden = true;
  fileName.textContent = '';
  fileError.textContent = '';
  removeButton.hidden = true;
  chooseButton.textContent = '选择照片';
  generateButton.disabled = true;
  renderResults();
  if (imageUrl) {
    URL.revokeObjectURL(imageUrl);
    imageUrl = null;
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

  imageUrl = candidateUrl;
  originalImage.src = imageUrl;
  originalImage.hidden = false;
  uploadEmpty.hidden = true;
  dropZone.classList.add('has-image');
  fileName.textContent = file.name;
  removeButton.hidden = false;
  chooseButton.textContent = '更换照片';
  generateButton.disabled = false;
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

generateButton.addEventListener('click', () => {
  if (imageUrl) renderResults(imageUrl);
});
