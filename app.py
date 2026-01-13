from flask import Flask, request, render_template, redirect, url_for
import os
from werkzeug.utils import secure_filename
import PyPDF2

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter


# ------------------ APP SETUP ------------------

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ------------------ NLP SETUP ------------------

text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=2000,
    chunk_overlap=200
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ------------------ HELPERS ------------------

def extract_text_from_pdf(pdf_path):
    reader = PyPDF2.PdfReader(open(pdf_path, "rb"))
    return "".join(page.extract_text() or "" for page in reader.pages)

def perform_qa(query):
    db = FAISS.load_local(
        "vector_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(query)

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
You are an AI career assistant.

Use the context below to answer the user's question accurately.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)
    return response.content

# ------------------ PROMPT ------------------

resume_prompt = PromptTemplate(
    input_variables=["resume"],
    template="""
You are an AI-powered Career Guidance Engine.

Analyze the resume and generate:
1. Career summary
2. Key skills
3. Experience insights
4. Education highlights
5. Career improvement suggestions

Resume Content:
{resume}
"""
)

# ------------------ ROUTES ------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_file():
    file = request.files.get("file")
    if not file:
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    resume_text = extract_text_from_pdf(path)

    chunks = text_splitter.split_text(resume_text)
    FAISS.from_texts(chunks, embeddings).save_local("vector_index")

    resume_analysis = llm.invoke(
        resume_prompt.format(resume=resume_text)
    ).content

    return render_template("results.html", resume_analysis=resume_analysis)

@app.route("/ask", methods=["GET", "POST"])
def ask_query():
    if request.method == "POST":
        query = request.form["query"]
        answer = perform_qa(query)
        return render_template(
            "qa_results.html",
            query=query,
            result=answer
        )

    return render_template("ask.html")


# ------------------ MAIN ------------------

if __name__ == "__main__":
    app.run(debug=True)
