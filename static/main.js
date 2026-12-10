const form = document.getElementById("summary-form");
const textInput = document.getElementById("text-input");
const numSentencesInput = document.getElementById("num-sentences");
const resultBox = document.getElementById("result-box");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  resultBox.textContent = "Đang xử lý...";

  try {
    const response = await fetch("/api/tom-tat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: textInput.value,
        num_sentences: Number(numSentencesInput.value) || 2,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      resultBox.textContent = data.error || "Đã xảy ra lỗi.";
      return;
    }

    resultBox.textContent = data.summary;
  } catch (err) {
    resultBox.textContent = "Không thể kết nối tới máy chủ.";
  }
});
