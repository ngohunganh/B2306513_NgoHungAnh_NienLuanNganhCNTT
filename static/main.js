const form = document.getElementById("summary-form");
const titleInput = document.getElementById("title-input");
const textInput = document.getElementById("text-input");
const methodSelect = document.getElementById("method-select");
const numSentencesInput = document.getElementById("num-sentences");
const submitBtn = document.getElementById("submit-btn");

const resultBox = document.getElementById("result-box");
const statsBadge = document.getElementById("stats-badge");
const explainSection = document.getElementById("explain-section");
const sentencesList = document.getElementById("sentences-list");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submitBtn.disabled = true;
  submitBtn.textContent = "Đang xử lý...";
  resultBox.textContent = "Đang phân tích và trích xuất câu trọng tâm...";
  statsBadge.classList.add("hidden");
  explainSection.classList.add("hidden");

  try {
    const response = await fetch("/api/tom-tat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: titleInput.value,
        text: textInput.value,
        method: methodSelect.value,
        num_sentences: Number(numSentencesInput.value) || 2,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      resultBox.textContent = data.error || "Đã xảy ra lỗi.";
      return;
    }

    resultBox.textContent = data.summary;

    const reduction = data.words_before
      ? Math.round((1 - data.words_after / data.words_before) * 100)
      : 0;
    statsBadge.textContent = `${data.words_before} → ${data.words_after} từ (giảm ${reduction}%)`;
    statsBadge.classList.remove("hidden");

    renderSentenceBreakdown(data.sentences || [], data.selected_indices || [], data.scores || []);
  } catch (err) {
    resultBox.textContent = "Không thể kết nối tới máy chủ.";
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Tóm tắt";
  }
});

function renderSentenceBreakdown(sentences, selectedIndices, scores) {
  if (!sentences.length) return;
  const selectedSet = new Set(selectedIndices);
  sentencesList.innerHTML = "";

  sentences.forEach((sentence, idx) => {
    const item = document.createElement("div");
    item.className = "sentence-item" + (selectedSet.has(idx) ? " selected" : "");

    const textSpan = document.createElement("span");
    textSpan.textContent = `[Câu ${idx + 1}] ${sentence}`;

    const scoreSpan = document.createElement("span");
    scoreSpan.className = "score-tag";
    const scoreVal = typeof scores[idx] === "number" ? scores[idx].toFixed(4) : "0.0000";
    scoreSpan.textContent = selectedSet.has(idx) ? `Chọn · ${scoreVal}` : scoreVal;

    item.appendChild(textSpan);
    item.appendChild(scoreSpan);
    sentencesList.appendChild(item);
  });

  explainSection.classList.remove("hidden");
}