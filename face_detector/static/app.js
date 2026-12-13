const form = document.querySelector("form");
const result = document.getElementById("result");
const resultRows = document.getElementById("resultRows");
const resultSummary = document.getElementById("resultSummary");
const fileInput = document.getElementById("files");
const directoryInput = document.getElementById("directory");
const dropZone = document.getElementById("dropZone");
const fileName = document.getElementById("fileName");
const imagePreview = document.getElementById("imagePreview");
const detectButton = document.getElementById("detectButton");
const cancelButton = document.getElementById("cancelButton");
const chooseFilesButton = document.getElementById("chooseFiles");
const chooseDirectoryButton = document.getElementById("chooseDirectory");
let selectedInput = fileInput;
let previewUrl;
let activeController;
const resultImageUrls = [];

const selectedFiles = () => Array.from(selectedInput.files ?? []);
const filePath = (file) => file.relativePath || file.webkitRelativePath || file.name;
const sortFilesByPath = (files) =>
  files.sort((left, right) =>
    filePath(left).localeCompare(filePath(right), undefined, {
      numeric: true,
      sensitivity: "base",
    }),
  );

const readEntryFiles = async (entry, parentPath = "") => {
  if (entry.isFile) {
    const file = await new Promise((resolve, reject) => {
      entry.file(resolve, reject);
    });
    file.relativePath = `${parentPath}${file.name}`;
    return [file];
  }

  if (!entry.isDirectory) return [];
  const reader = entry.createReader();
  const entries = [];
  while (true) {
    const batch = await new Promise((resolve, reject) => {
      reader.readEntries(resolve, reject);
    });
    if (!batch.length) break;
    entries.push(...batch);
  }

  const directoryPath = `${parentPath}${entry.name}/`;
  const nestedFiles = await Promise.all(
    entries.map((nestedEntry) => readEntryFiles(nestedEntry, directoryPath)),
  );
  return nestedFiles.flat();
};

const updateSelection = () => {
  const files = sortFilesByPath(selectedFiles());
  fileName.textContent = files.length
    ? `${files.length} 件選択中: ${filePath(files[0])}${files.length > 1 ? " …" : ""}`
    : "画像ファイルまたはディレクトリを選択してください";

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  imagePreview.classList.add("d-none");
  imagePreview.removeAttribute("src");
  const firstImage = files.find((file) => file.type.startsWith("image/"));
  if (firstImage) {
    previewUrl = URL.createObjectURL(firstImage);
    imagePreview.src = previewUrl;
    imagePreview.classList.remove("d-none");
  }
};

const clearPreviousResults = () => {
  for (const url of resultImageUrls) URL.revokeObjectURL(url);
  resultImageUrls.length = 0;
  resultRows.replaceChildren();
};

const appendCell = (row, content) => {
  const cell = document.createElement("td");
  if (content instanceof Node) cell.append(content);
  else cell.textContent = content;
  row.append(cell);
  return cell;
};

const createResultRow = (file) => {
  const row = document.createElement("tr");
  const fileCell = document.createElement("td");
  const sourceImage = document.createElement("img");
  const sourceImageUrl = URL.createObjectURL(file);
  resultImageUrls.push(sourceImageUrl);
  sourceImage.src = sourceImageUrl;
  sourceImage.alt = `${file.name} の元画像`;
  sourceImage.className = "img-fluid rounded d-block mb-2";
  sourceImage.style.maxWidth = "180px";
  sourceImage.style.maxHeight = "120px";
  const sourceFileName = document.createElement("div");
  sourceFileName.textContent = filePath(file);
  fileCell.append(sourceImage, sourceFileName);
  row.append(fileCell);
  const status = document.createElement("span");
  status.className = "badge text-bg-secondary";
  status.textContent = "処理中";
  appendCell(row, status);
  const imageCell = appendCell(row, "—");
  const detailsCell = appendCell(row, "");
  resultRows.append(row);
  return {status, imageCell, detailsCell};
};

const addDetail = (cell, text) => {
  const line = document.createElement("div");
  line.textContent = text;
  cell.append(line);
};

fileInput.addEventListener("change", () => {
  selectedInput = fileInput;
  directoryInput.value = "";
  updateSelection();
  dropZone.focus({preventScroll: true});
});

directoryInput.addEventListener("change", () => {
  selectedInput = directoryInput;
  fileInput.value = "";
  updateSelection();
  dropZone.focus({preventScroll: true});
});

chooseFilesButton.addEventListener("click", () => fileInput.click());
chooseDirectoryButton.addEventListener("click", () => directoryInput.click());
cancelButton.addEventListener("click", () => {
  if (!activeController || activeController.signal.aborted) return;

  cancelButton.disabled = true;
  cancelButton.textContent = "中止中…";
  activeController.abort();
});

dropZone.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.repeat || event.isComposing) return;
  if (!selectedFiles().length || detectButton.disabled) return;

  event.preventDefault();
  form.requestSubmit(detectButton);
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

dropZone.addEventListener("drop", async (event) => {
  const items = Array.from(event.dataTransfer?.items ?? []);
  const entries = items
    .map((item) => item.webkitGetAsEntry?.())
    .filter(Boolean);
  let files;
  try {
    files = entries.length
      ? (await Promise.all(entries.map((entry) => readEntryFiles(entry)))).flat()
      : Array.from(event.dataTransfer?.files ?? []);
  } catch {
    fileName.textContent = "ドロップしたディレクトリを読み込めませんでした";
    return;
  }
  if (!files.length) return;

  const transfer = new DataTransfer();
  for (const file of files) transfer.items.add(file);
  selectedInput = fileInput;
  directoryInput.value = "";
  fileInput.files = transfer.files;
  updateSelection();
  dropZone.focus({preventScroll: true});
});

for (const element of form.elements) {
  if (element.name && element.type !== "file") {
    const saved = localStorage.getItem(`face-detector:${element.name}`);
    if (saved !== null) element.value = saved;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (detectButton.disabled) return;

  const files = sortFilesByPath(selectedFiles());
  if (!files.length) {
    fileName.textContent = "画像ファイルまたはディレクトリを選択してください";
    dropZone.classList.add("border-danger");
    dropZone.scrollIntoView({behavior: "smooth", block: "center"});
    return;
  }

  dropZone.classList.remove("border-danger");
  const controller = new AbortController();
  activeController = controller;
  detectButton.disabled = true;
  detectButton.textContent = `検出中… (0/${files.length})`;
  cancelButton.disabled = false;
  cancelButton.textContent = "検出を中止";
  cancelButton.classList.remove("d-none");
  result.classList.remove("d-none");
  resultSummary.textContent = `0/${files.length} 件処理済み`;
  result.scrollIntoView({behavior: "smooth", block: "start"});
  clearPreviousResults();

  const options = new FormData(form);
  for (const [key, value] of options) {
    if (typeof value === "string") {
      localStorage.setItem(`face-detector:${key}`, value);
    }
  }

  let succeeded = 0;
  let failed = 0;
  let processed = 0;
  let cancelled = false;
  try {
    for (let index = 0; index < files.length; index += 1) {
      const file = files[index];
      const row = createResultRow(file);
      detectButton.textContent = `検出中… (${index + 1}/${files.length})`;
      const formData = new FormData();
      for (const [key, value] of options) {
        if (typeof value === "string") formData.append(key, value);
      }
      formData.append("file", file, file.name);

      try {
        const startedAt = performance.now();
        const response = await fetch(form.action, {
          method: "POST",
          body: formData,
          signal: controller.signal,
        });
        const elapsed = Math.round(performance.now() - startedAt);
        if (!response.ok) {
          const error = await response.json().catch(() => ({}));
          row.status.className = "badge text-bg-danger";
          row.status.textContent = "失敗";
          row.imageCell.textContent = "—";
          addDetail(row.detailsCell, `HTTP ${response.status}: ${error.error ?? "処理に失敗しました"}`);
          addDetail(row.detailsCell, `${elapsed} ms`);
          failed += 1;
        } else {
          const imageUrl = URL.createObjectURL(await response.blob());
          resultImageUrls.push(imageUrl);
          const image = document.createElement("img");
          image.src = imageUrl;
          image.alt = `${file.name} の検出結果`;
          image.className = "img-fluid rounded";
          image.style.maxWidth = "180px";
          row.imageCell.replaceChildren(image);
          row.status.className = "badge text-bg-success";
          row.status.textContent = "成功";
          addDetail(
            row.detailsCell,
            `スコア: ${Number(response.headers.get("X-Face-Score")).toFixed(2)}`,
          );
          addDetail(row.detailsCell, `サイズ: ${response.headers.get("X-Image-Width")} × ${response.headers.get("X-Image-Height")} px`);
          addDetail(
            row.detailsCell,
            `候補枠下半分のRGB 80未満割合: ${(Number(response.headers.get("X-Face-Low-RGB-Ratio")) * 100).toFixed(2)}%`,
          );
          addDetail(row.detailsCell, `${elapsed} ms`);
          succeeded += 1;
        }
      } catch (error) {
        if (error.name === "AbortError") {
          row.status.className = "badge text-bg-warning";
          row.status.textContent = "中止";
          row.imageCell.textContent = "—";
          addDetail(row.detailsCell, "リクエストを中止しました");
          cancelled = true;
          processed = index + 1;
          break;
        }

        row.status.className = "badge text-bg-danger";
        row.status.textContent = "失敗";
        row.imageCell.textContent = "—";
        addDetail(row.detailsCell, `通信エラー: ${error.message}`);
        failed += 1;
      }

      processed = index + 1;
      resultSummary.textContent = `${index + 1}/${files.length} 件処理済み（成功 ${succeeded}、失敗 ${failed}）`;
    }
  } finally {
    activeController = undefined;
    detectButton.disabled = false;
    detectButton.textContent = "選択した画像を検出";
    cancelButton.disabled = false;
    cancelButton.textContent = "検出を中止";
    cancelButton.classList.add("d-none");
    if (cancelled) {
      resultSummary.textContent = `${processed}/${files.length} 件で中止（成功 ${succeeded}、失敗 ${failed}）`;
    }
  }
});
