const state = {
  dataset: null,
  selectedTaskId: null,
  profile: null,
  running: false,
};

const elements = {
  datasetInput: document.getElementById("dataset-input"),
  dropZone: document.getElementById("drop-zone"),
  uploadButton: document.getElementById("upload-button"),
  loadPublicButton: document.getElementById("load-public-button"),
  uploadStatus: document.getElementById("upload-status"),
  datasetTitle: document.getElementById("dataset-title"),
  taskCount: document.getElementById("task-count"),
  taskList: document.getElementById("task-list"),
  taskMeta: document.getElementById("task-meta"),
  profileOutput: document.getElementById("profile-output"),
  routeLabel: document.getElementById("route-label"),
  runButton: document.getElementById("run-button"),
  runStatus: document.getElementById("run-status"),
  resultSummary: document.getElementById("result-summary"),
  predictionOutput: document.getElementById("prediction-output"),
  traceOutput: document.getElementById("trace-output"),
  model: document.getElementById("model"),
  apiBase: document.getElementById("api-base"),
  apiKey: document.getElementById("api-key"),
  maxSteps: document.getElementById("max-steps"),
  timeout: document.getElementById("timeout"),
};

function setStatus(text) {
  elements.uploadStatus.textContent = text;
}

function setRunStatus(text) {
  elements.runStatus.textContent = text;
}

function renderJson(value) {
  return JSON.stringify(value, null, 2);
}

function metric(label, value) {
  const item = document.createElement("div");
  item.className = "metric";
  item.innerHTML = `<span>${label}</span><strong title="${String(value ?? "-")}">${value ?? "-"}</strong>`;
  return item;
}

function chipsFromCounts(counts) {
  const wrapper = document.createElement("div");
  wrapper.className = "chips";
  Object.entries(counts || {}).forEach(([key, value]) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `${key}:${value}`;
    wrapper.appendChild(chip);
  });
  return wrapper;
}

function renderDataset(dataset) {
  state.dataset = dataset;
  state.selectedTaskId = null;
  state.profile = null;
  elements.datasetTitle.textContent = `${dataset.task_count} 个任务 · ${dataset.root_path}`;
  elements.taskCount.textContent = `${dataset.task_count} tasks`;
  elements.taskList.className = "task-list";
  elements.taskList.innerHTML = "";

  dataset.tasks.forEach((task) => {
    const button = document.createElement("button");
    button.className = "task-card";
    button.type = "button";
    button.dataset.taskId = task.task_id;

    const title = document.createElement("strong");
    title.textContent = `${task.task_id} · ${task.difficulty}`;
    const question = document.createElement("p");
    question.textContent = task.question;

    button.appendChild(title);
    button.appendChild(question);
    button.appendChild(chipsFromCounts(task.file_kind_counts));
    button.addEventListener("click", () => selectTask(task.task_id));
    elements.taskList.appendChild(button);
  });

  elements.profileOutput.textContent = "选择左侧任务查看解析结果";
  elements.taskMeta.innerHTML = "";
  elements.routeLabel.textContent = "-";
  elements.runButton.disabled = true;
  elements.predictionOutput.textContent = "等待运行";
  elements.traceOutput.textContent = "等待运行";
  elements.resultSummary.innerHTML = "";

  if (dataset.tasks.length > 0) {
    selectTask(dataset.tasks[0].task_id);
  }
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok || payload.error) {
    throw new Error(payload.error || `Request failed: ${response.status}`);
  }
  return payload;
}

async function uploadDataset() {
  const files = Array.from(elements.datasetInput.files || []);
  if (files.length === 0) {
    setStatus("请选择 public/input 或 task_<id> 目录");
    return;
  }

  setStatus(`正在上传 ${files.length} 个文件...`);
  const form = new FormData();
  files.forEach((file) => {
    const relativePath = file.webkitRelativePath || file.name;
    form.append("dataset_files", file, relativePath);
  });

  try {
    const payload = await requestJson("/api/upload", {
      method: "POST",
      body: form,
    });
    setStatus(`解析完成：${payload.dataset.task_count} 个任务`);
    renderDataset(payload.dataset);
  } catch (error) {
    setStatus(`解析失败：${error.message}`);
  }
}

async function loadProjectPublic() {
  setStatus("正在加载 data/public/input...");
  try {
    const payload = await requestJson("/api/project-public");
    setStatus(`已加载本地 public：${payload.dataset.task_count} 个任务`);
    renderDataset(payload.dataset);
  } catch (error) {
    setStatus(`加载失败：${error.message}`);
  }
}

async function selectTask(taskId) {
  if (!state.dataset) return;
  state.selectedTaskId = taskId;
  document.querySelectorAll(".task-card").forEach((card) => {
    card.classList.toggle("active", card.dataset.taskId === taskId);
  });
  elements.profileOutput.textContent = "正在解析任务上下文...";
  elements.taskMeta.innerHTML = "";
  elements.runButton.disabled = true;
  try {
    const payload = await requestJson(
      `/api/profile?upload_id=${encodeURIComponent(state.dataset.upload_id)}&task_id=${encodeURIComponent(taskId)}`,
    );
    state.profile = payload.profile;
    elements.routeLabel.textContent = payload.profile.primary_route || "-";
    elements.taskMeta.innerHTML = "";
    elements.taskMeta.appendChild(metric("Task", payload.profile.task_id));
    elements.taskMeta.appendChild(metric("Difficulty", payload.profile.difficulty));
    elements.taskMeta.appendChild(metric("Route", payload.profile.primary_route));
    elements.taskMeta.appendChild(metric("Files", payload.profile.files.length));
    elements.profileOutput.textContent = renderJson(payload.profile);
    elements.runButton.disabled = false;
  } catch (error) {
    elements.profileOutput.textContent = `解析失败：${error.message}`;
  }
}

function currentRunPayload() {
  return {
    upload_id: state.dataset.upload_id,
    task_id: state.selectedTaskId,
    model: elements.model.value.trim(),
    api_base: elements.apiBase.value.trim(),
    api_key: elements.apiKey.value,
    max_steps: Number(elements.maxSteps.value || 16),
    timeout_seconds: Number(elements.timeout.value || 600),
  };
}

async function runSelectedTask() {
  if (!state.dataset || !state.selectedTaskId || state.running) return;
  state.running = true;
  elements.runButton.disabled = true;
  setRunStatus("Running");
  elements.predictionOutput.textContent = "任务执行中，模型会读取 context 并写出 prediction.csv...";
  elements.traceOutput.textContent = "等待 trace...";
  elements.resultSummary.innerHTML = "";

  try {
    const payload = await requestJson("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentRunPayload()),
    });
    const result = payload.result;
    setRunStatus(result.succeeded ? "Succeeded" : "Failed");
    elements.resultSummary.innerHTML = "";
    elements.resultSummary.appendChild(metric("Run", result.run_id));
    elements.resultSummary.appendChild(metric("Steps", result.step_count));
    elements.resultSummary.appendChild(metric("Status", result.succeeded ? "ok" : "fail"));
    elements.resultSummary.appendChild(metric("Reason", result.failure_reason || "-"));
    elements.predictionOutput.textContent = result.prediction_csv || "未生成 prediction.csv";
    elements.traceOutput.textContent = renderJson(result.trace || {});
  } catch (error) {
    setRunStatus("Failed");
    elements.predictionOutput.textContent = `执行失败：${error.message}`;
    elements.traceOutput.textContent = "";
  } finally {
    state.running = false;
    elements.runButton.disabled = !state.selectedTaskId;
  }
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
      tab.classList.add("active");
      const activeTab = tab.dataset.tab;
      elements.predictionOutput.classList.toggle("hidden", activeTab !== "prediction");
      elements.traceOutput.classList.toggle("hidden", activeTab !== "trace");
    });
  });
}

function setupDropZone() {
  ["dragenter", "dragover"].forEach((eventName) => {
    elements.dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      elements.dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    elements.dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      elements.dropZone.classList.remove("dragover");
    });
  });
}

elements.uploadButton.addEventListener("click", uploadDataset);
elements.loadPublicButton.addEventListener("click", loadProjectPublic);
elements.runButton.addEventListener("click", runSelectedTask);
elements.datasetInput.addEventListener("change", () => {
  const files = Array.from(elements.datasetInput.files || []);
  setStatus(files.length ? `已选择 ${files.length} 个文件` : "等待上传");
});
setupTabs();
setupDropZone();
