from flask import Flask, render_template, request
import os
import fitz
import re

# RAG Imports
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np

app = Flask(__name__)

# -----------------------------------
# Upload Folder
# -----------------------------------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -----------------------------------
# Load RAG Components
# -----------------------------------
model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)

index = faiss.read_index(
    'medical_index.faiss'
)

with open(
    'medical_chunks.pkl',
    'rb'
) as f:

    chunks = pickle.load(f)

# -----------------------------------
# RAG Retrieval Function
# -----------------------------------
def retrieve_answer(question):

    query_embedding = model.encode(
        [question]
    )

    distances, indices = index.search(
        np.array(query_embedding),
        k=1
    )

    answer = chunks[
        indices[0][0]
    ]

    return answer

# -----------------------------------
# Medical Analysis Function
# -----------------------------------
def analyze_report(text):

    result = []

    glucose = re.search(
        r"Glucose:\s*(\d+)",
        text
    )

    if glucose:

        value = int(
            glucose.group(1)
        )

        if value > 99:
            result.append(
                f"Glucose ({value}) → High 🔴"
            )
        else:
            result.append(
                f"Glucose ({value}) → Normal 🟢"
            )

    hdl = re.search(
        r"HDL Cholesterol:\s*(\d+)",
        text
    )

    if hdl:

        value = int(
            hdl.group(1)
        )

        if value < 40:
            result.append(
                f"HDL ({value}) → Low 🔴"
            )
        else:
            result.append(
                f"HDL ({value}) → Normal 🟢"
            )

    ldl = re.search(
        r"LDL Cholesterol:\s*(\d+)",
        text
    )

    if ldl:

        value = int(
            ldl.group(1)
        )

        if value > 100:
            result.append(
                f"LDL ({value}) → High 🔴"
            )
        else:
            result.append(
                f"LDL ({value}) → Normal 🟢"
            )

    hemo = re.search(
        r"Hemoglobin:\s*(\d+\.?\d*)",
        text
    )

    if hemo:

        value = float(
            hemo.group(1)
        )

        if value >= 12:
            result.append(
                f"Hemoglobin ({value}) → Normal 🟢"
            )
        else:
            result.append(
                f"Hemoglobin ({value}) → Low 🔴"
            )

    return result

# -----------------------------------
# Patient Summary Function
# -----------------------------------
def generate_summary(text):

    summary = []

    glucose = re.search(
        r"Glucose:\s*(\d+)",
        text
    )

    if glucose:

        value = int(
            glucose.group(1)
        )

        if value > 99:
            summary.append(
                "• Your blood sugar level is higher than the normal range."
            )

    hdl = re.search(
        r"HDL Cholesterol:\s*(\d+)",
        text
    )

    if hdl:

        value = int(
            hdl.group(1)
        )

        if value < 40:
            summary.append(
                "• Your HDL (good cholesterol) is lower than recommended."
            )

    ldl = re.search(
        r"LDL Cholesterol:\s*(\d+)",
        text
    )

    if ldl:

        value = int(
            ldl.group(1)
        )

        if value > 100:
            summary.append(
                "• Your LDL (bad cholesterol) is higher than the healthy range."
            )

    hemo = re.search(
        r"Hemoglobin:\s*(\d+\.?\d*)",
        text
    )

    if hemo:

        value = float(
            hemo.group(1)
        )

        if value >= 12:
            summary.append(
                "• Your hemoglobin level is within the normal range."
            )

    summary.append(
        "• Consider consulting a healthcare professional for proper evaluation."
    )

    return summary

# -----------------------------------
# Home Page
# -----------------------------------
@app.route('/')
def home():
    return render_template(
        'home.html'
    )

# -----------------------------------
# Upload Page
# -----------------------------------
@app.route('/upload')
def upload_page():
    return render_template(
        'upload.html'
    )

# -----------------------------------
# Upload PDF
# -----------------------------------
@app.route('/upload', methods=['POST'])
def upload_file():

    file = request.files['report']

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    doc = fitz.open(filepath)

    text = ""

    for page in doc:
        text += page.get_text()

    analysis = analyze_report(text)

    summary = generate_summary(text)

    analysis_html = "<br>".join(
        analysis
    )

    summary_html = "<br>".join(
        summary
    )

    return f"""
    <h1>PDF Uploaded Successfully</h1>

    <h2>Extracted Text</h2>

    <pre>{text}</pre>

    <hr>

    <h2>Medical Report Analysis</h2>

    {analysis_html}

    <hr>

    <h2>Patient-Friendly Summary</h2>

    {summary_html}

    <br><br>

    <a href='/'>
    Go Home
    </a>
    """

# -----------------------------------
# Result Page
# -----------------------------------
@app.route('/result')
def result():
    return render_template(
        'result.html'
    )

# -----------------------------------
# RAG Chatbot
# -----------------------------------
@app.route('/chatbot', methods=['GET', 'POST'])
def chatbot():

    answer = ""

    if request.method == 'POST':

        question = request.form[
            'question'
        ]

        answer = retrieve_answer(
            question
        )

    return render_template(
        'chatbot.html',
        answer=answer
    )

# -----------------------------------
# Run App
# -----------------------------------
if __name__ == '__main__':
    app.run(
        debug=True
    )
    