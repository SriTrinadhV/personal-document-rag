const uploadForm = document.getElementById("upload-form");
const pdfInput = document.getElementById("pdf-input");
const uploadLoading = document.getElementById("upload-loading");
const uploadError = document.getElementById("upload-error");
const documentStatus = document.getElementById("document-status");
const documentName = document.getElementById("document-name");
const documentReadyLabel = document.getElementById("document-ready-label");

const askForm = document.getElementById("ask-form");
const questionInput = document.getElementById("question-input");
const askLoading = document.getElementById("ask-loading");
const askError = document.getElementById("ask-error");

const answerSection = document.getElementById("answer-section");
const answerText = document.getElementById("answer-text");
const sourcesList = document.getElementById("sources-list");

function showError(el, message) {
  el.textContent = message;
  el.classList.remove("hidden");
}

function hideError(el) {
  el.classList.add("hidden");
  el.textContent = "";
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideError(uploadError);
  answerSection.classList.add("hidden");

  if (!pdfInput.files.length) {
    showError(uploadError, "No PDF selected.");
    return;
  }

  const formData = new FormData();
  formData.append("pdf", pdfInput.files[0]);

  uploadLoading.classList.remove("hidden");
  try {
    const response = await fetch("/upload", { method: "POST", body: formData });
    const data = await response.json();

    if (!response.ok) {
      showError(uploadError, data.error || "Upload failed.");
      return;
    }

    documentName.textContent = data.filename;
    documentReadyLabel.textContent = "Ready";
    documentStatus.classList.remove("hidden");
  } catch (err) {
    showError(uploadError, "Could not reach the server.");
  } finally {
    uploadLoading.classList.add("hidden");
  }
});

askForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideError(askError);

  const question = questionInput.value.trim();
  if (!question) {
    showError(askError, "Question cannot be empty.");
    return;
  }

  askLoading.classList.remove("hidden");
  answerSection.classList.add("hidden");
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();

    if (!response.ok) {
      showError(askError, data.error || "Something went wrong.");
      return;
    }

    answerText.textContent = data.answer;
    sourcesList.innerHTML = "";
    data.sources.forEach((source) => {
      const li = document.createElement("li");
      li.textContent = `Page ${source.page}, Chunk ${source.chunk_number}`;
      sourcesList.appendChild(li);
    });
    answerSection.classList.remove("hidden");
  } catch (err) {
    showError(askError, "Could not reach the server.");
  } finally {
    askLoading.classList.add("hidden");
  }
});
