from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from rag_utils import build_vector_store, answer_question
vector_store = None


load_dotenv()

app = Flask(__name__)
vector_store = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/load_video", methods=["POST"])
def load_video():
    global vector_store
    url = request.json.get("url")

    try:
        vector_store = build_vector_store(url)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})





@app.route("/ask", methods=["POST"])
def ask():
    question = request.json.get("question")

    if vector_store is None:
        return jsonify({"answer": "Please load a video first."})

    answer = answer_question(vector_store, question)

    return jsonify({
        "answer": answer
    })


if __name__ == "__main__":
    app.run(debug=True)
