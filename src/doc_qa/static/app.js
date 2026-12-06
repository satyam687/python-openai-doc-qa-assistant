(() => {
  const keyStatus = document.getElementById("key-status");
  const toggleKeyBtn = document.getElementById("toggle-key-btn");
  const apiKeyPanel = document.getElementById("api-key-panel");
  const apiKeyInput = document.getElementById("api-key-input");

  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const uploadStatus = document.getElementById("upload-status");

  const askForm = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const askButton = document.getElementById("ask-button");
  const answerPanel = document.getElementById("answer-panel");
  const answerText = document.getElementById("answer-text");
  const answerLatency = document.getElementById("answer-latency");
  const contextDetails = document.getElementById("context-details");
  const contextList = document.getElementById("context-list");
  const askError = document.getElementById("ask-error");

  let activeDocId = null;

  function authHeaders() {
    const key = apiKeyInput.value.trim();
    return key ? { "X-OpenAI-API-Key": key } : {};
  }

  function showUploadStatus(message, kind) {
    uploadStatus.textContent = message;
    uploadStatus.className = `status-box ${kind}`;
  }

  function showAskError(message) {
    askError.textContent = message;
    askError.classList.remove("hidden");
  }

  function clearAskError() {
    askError.textContent = "";
    askError.classList.add("hidden");
  }

  function maybeRevealApiKeyPanel(errorMessage) {
    const lower = (errorMessage || "").toLowerCase();
    if (lower.includes("api key") || lower.includes("invalid_api_key") || lower.includes("401")) {
      apiKeyPanel.classList.remove("hidden");
      keyStatus.textContent = "API key needed";
      keyStatus.className = "badge badge-warn";
      apiKeyInput.focus();
    }
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.has_server_api_key) {
        keyStatus.textContent = `Ready (${data.chat_model})`;
        keyStatus.className = "badge badge-ok";
        apiKeyPanel.classList.add("hidden");
      } else if (data.active_backend === "local") {
        keyStatus.textContent = "Ready (Local Offline Mode)";
        keyStatus.className = "badge badge-ok";
        apiKeyPanel.classList.add("hidden");
      } else {
        keyStatus.textContent = "API key needed";
        keyStatus.className = "badge badge-warn";
        apiKeyPanel.classList.remove("hidden");
      }
    } catch {
      keyStatus.textContent = "Server offline";
      keyStatus.className = "badge badge-warn";
    }
  }

  async function uploadFile(file) {
    if (!file) return;

    clearAskError();
    answerPanel.classList.add("hidden");
    showUploadStatus(`Indexing "${file.name}"…`, "status-loading");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        headers: authHeaders(),
        body: formData,
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Upload failed.");
      }

      activeDocId = data.doc_id;
      const pageLabel = data.page_count ? ` · ${data.page_count} page(s)` : "";
      const modeLabel = data.backend === "local" ? " · Local Offline" : " · OpenAI";
      showUploadStatus(
        `Indexed "${data.filename}" (${data.chunk_count} chunks${pageLabel}${modeLabel}) in ${data.index_time_ms} ms.`,
        "status-ok"
      );

      questionInput.disabled = false;
      askButton.disabled = false;
      questionInput.placeholder = `Ask a question about ${data.filename}…`;
      questionInput.focus();
    } catch (err) {
      activeDocId = null;
      questionInput.disabled = true;
      askButton.disabled = true;
      showUploadStatus(err.message, "status-error");
      maybeRevealApiKeyPanel(err.message);
    }
  }

  async function askQuestion(event) {
    event.preventDefault();
    if (!activeDocId) return;

    const question = questionInput.value.trim();
    if (!question) return;

    clearAskError();
    askButton.disabled = true;
    askButton.textContent = "Thinking…";

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders(),
        },
        body: JSON.stringify({ doc_id: activeDocId, question }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to answer question.");
      }

      answerText.textContent = data.answer;
      answerLatency.textContent = `${(data.latency_ms / 1000).toFixed(2)}s`;

      contextList.innerHTML = "";
      if (Array.isArray(data.matched_chunks) && data.matched_chunks.length > 0) {
        for (const chunk of data.matched_chunks) {
          const li = document.createElement("li");
          li.textContent = `Chunk #${chunk.index + 1} (score ${chunk.score}): ${chunk.preview}`;
          contextList.appendChild(li);
        }
        contextDetails.classList.remove("hidden");
      } else {
        contextDetails.classList.add("hidden");
      }

      answerPanel.classList.remove("hidden");
    } catch (err) {
      showAskError(err.message);
      maybeRevealApiKeyPanel(err.message);
    } finally {
      askButton.disabled = false;
      askButton.textContent = "Ask";
    }
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadFile(file);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) uploadFile(file);
    fileInput.value = "";
  });

  toggleKeyBtn.addEventListener("click", () => {
    apiKeyPanel.classList.toggle("hidden");
    if (!apiKeyPanel.classList.contains("hidden")) {
      apiKeyInput.focus();
    }
  });

  askForm.addEventListener("submit", askQuestion);

  checkHealth();
})();
