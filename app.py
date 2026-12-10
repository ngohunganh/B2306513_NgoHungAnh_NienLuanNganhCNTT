from flask import Flask, request, jsonify
from flask_cors import CORS
from summarizer import summarize

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/tom-tat", methods=["POST"])
def tom_tat():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    num_sentences = int(data.get("num_sentences", 2))

    if not text:
        return jsonify({"error": "Vui lòng nhập văn bản cần tóm tắt."}), 400

    try:
        summary = summarize(text, num_sentences=num_sentences)
    except Exception as exc:
        return jsonify({"error": f"Lỗi xử lý: {exc}"}), 500

    return jsonify({"summary": summary, "num_sentences": num_sentences})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
