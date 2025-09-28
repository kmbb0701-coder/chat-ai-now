from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
import torch
import os

app = Flask(__name__, static_folder="static")
CORS(app)

# Gunakan model Flan-T5 (instruksi)
MODEL_NAME = os.environ.get("MODEL_NAME", "google/flan-t5-small")

print("Loading model:", MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

if torch.cuda.is_available():
    model.to("cuda")

device = 0 if torch.cuda.is_available() else -1
# pakai pipeline text2text-generation
text_gen = pipeline("text2text-generation", model=model, tokenizer=tokenizer, device=device)

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/ask', methods=['POST'])
def ask():
    data = request.json or {}
    question = data.get('question', '').strip()
    if not question:
        return jsonify({'error': 'No question provided.'}), 400

    try:
        outputs = text_gen(question, max_length=200, num_return_sequences=1)
        answer = outputs[0].get('generated_text', '')
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    return jsonify({'answer': answer})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
