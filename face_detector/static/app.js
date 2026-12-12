const form = document.querySelector("form");
const result = document.getElementById("result");
const fileInput = document.getElementById("file");
const dropZone = document.getElementById("dropZone");
const fileName = document.getElementById("fileName");
const fileRequired = document.getElementById("fileRequired");
const imagePreview = document.getElementById("imagePreview");
const detectButton = document.getElementById("detectButton");
let imageUrl;
let previewUrl;

const showFileName = () => {
  const file = fileInput.files[0];
  fileName.textContent = file?.name ?? "画像ファイルを選択してください";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  imagePreview.classList.add("d-none");
  imagePreview.removeAttribute("src");
  if (file?.type.startsWith("image/")) {
    previewUrl = URL.createObjectURL(file);
    imagePreview.src = previewUrl;
    imagePreview.classList.remove("d-none");
  }
};

fileInput.addEventListener("change", showFileName);
fileInput.addEventListener("change", () => {
  fileRequired.classList.remove("d-block");
  dropZone.classList.remove("border-danger");
  fileInput.removeAttribute("aria-invalid");
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragover");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragover");
  });
}

dropZone.addEventListener("drop", (event) => {
  const files = event.dataTransfer?.files;
  if (!files?.length) return;
  if (!files[0].type.startsWith("image/")) {
    fileName.textContent = "画像ファイルをドロップしてください";
    return;
  }
  fileInput.files = files;
  fileInput.dispatchEvent(new Event("change", {bubbles: true}));
});

for (const element of form.elements) {
  if (element.name && element.type !== "file") {
    const saved = localStorage.getItem(`face-detector:${element.name}`);
    if (saved !== null) element.value = saved;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!fileInput.files.length) {
    fileRequired.classList.add("d-block");
    dropZone.classList.add("border-danger");
    fileInput.setAttribute("aria-invalid", "true");
    dropZone.scrollIntoView({behavior: "smooth", block: "center"});
    return;
  }
  detectButton.disabled = true;
  detectButton.textContent = "検出中…";
  const formData = new FormData(form);
  for (const [key, value] of formData) {
    if (typeof value === "string") {
      localStorage.setItem(`face-detector:${key}`, value);
    }
  }

  try {
    const startedAt = performance.now();
    const response = await fetch(form.action, {method: "POST", body: formData});
    const elapsed = Math.round(performance.now() - startedAt);
    if (!response.ok) {
      const error = await response.json();
      result.innerHTML = `<div class="alert alert-danger" role="alert"></div>`;
      result.firstElementChild.textContent = `エラー (${response.status}): ${error.error}`;
      result.scrollIntoView({behavior: "smooth", block: "start"});
      return;
    }

    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = URL.createObjectURL(await response.blob());
    result.replaceChildren();
    const image = document.createElement("img");
    image.className = "img-fluid";
    image.src = imageUrl;
    image.alt = "Detected Face";
    const dimensions = document.createElement("p");
    dimensions.textContent = `Width: ${response.headers.get("X-Image-Width")}px, Height: ${response.headers.get("X-Image-Height")}px`;
    const score = document.createElement("p");
    score.textContent = `検出スコア: ${response.headers.get("X-Face-Score")}`;
    const brightness = document.createElement("p");
    const brightnessValue = response.headers.get("X-Face-Brightness");
    brightness.textContent = brightnessValue
      ? `顔候補の平均輝度: ${brightnessValue}`
      : "顔候補の平均輝度: 未計算";
    const timing = document.createElement("p");
    timing.textContent = `Elapsed Time: ${elapsed} ms`;
    result.append(image, dimensions, score, brightness, timing);
    result.scrollIntoView({behavior: "smooth", block: "start"});
  } catch (error) {
    result.innerHTML = `<div class="alert alert-danger" role="alert"></div>`;
    result.firstElementChild.textContent = `エラー: ${error.message}`;
    result.scrollIntoView({behavior: "smooth", block: "start"});
  } finally {
    detectButton.disabled = false;
    detectButton.textContent = "検出";
  }
});
