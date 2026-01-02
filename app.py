from flask import Flask, render_template, request
from dotenv import load_dotenv
import os
import uuid
import pandas as pd
import chromadb

from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# -----------------------------
# Load env
# -----------------------------
load_dotenv()

app = Flask(__name__)

# -----------------------------
# Groq LLM
# -----------------------------
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0.7,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# -----------------------------
# ChromaDB
# -----------------------------
client = chromadb.PersistentClient(path="vectorstore")
collection = client.get_or_create_collection(name="portfolio")

# Load CSV data into Chroma
if collection.count() == 0:
    df = pd.read_csv("dummy.csv")
    for _, row in df.iterrows():
        if pd.notna(row["TechStacks"]):
            collection.add(
                documents=[row["TechStacks"]],
                metadatas=[{"links": row["Links"]}],
                ids=[str(uuid.uuid4())]
            )

# -----------------------------
# Prompts
# -----------------------------
prompt_extract = PromptTemplate.from_template(
    """
    ### SCRAPED TEXT FROM WEBSITE:
    {page_data}

    ### INSTRUCTION:
    Extract job info as JSON with keys:
    "role", "experience", "skills", "description".
    Return ONLY valid JSON.
    """
)

prompt_email = PromptTemplate.from_template(
    """
    ### JOB DESCRIPTION:
    {job_description}

    ### INSTRUCTION:
    You are Mohan, BDE at AtliQ.
    Write a professional cold email explaining how AtliQ can
    fulfill the client’s needs.
    Include most relevant portfolio links from: {link_list}
    Return only the email, no preamble.
    """
)

# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    email = None
    job_data = None
    error = None

    if request.method == "POST":
        try:
            job_url = request.form["job_url"]

            # 1️⃣ Scrape job page
            loader = WebBaseLoader(job_url)
            page_data = loader.load().pop().page_content

            # truncate to avoid Groq 413
            MAX_CHARS = 10000
            page_data = page_data[:MAX_CHARS]

            # 2️⃣ Extract job info
            extract_chain = prompt_extract | llm
            extract_result = extract_chain.invoke({"page_data": page_data})

            parser = JsonOutputParser()
            parsed_result = parser.parse(extract_result.content)

            # normalize to dict
            if isinstance(parsed_result, list) and len(parsed_result) > 0:
                job_data = parsed_result[0]
            elif isinstance(parsed_result, dict):
                job_data = parsed_result
            else:
                job_data = {}

            # 3️⃣ Query ChromaDB for portfolio links
            links = []
            skills = job_data.get("skills")
            if collection.count() > 0 and skills:
                if isinstance(skills, list):
                    skills = " ".join(skills)
                result = collection.query(query_texts=[skills], n_results=2)
                for meta in result["metadatas"]:
                    if meta and "links" in meta:
                        links.append(meta["links"])

            # 4️⃣ Generate cold email
            email_chain = prompt_email | llm
            email = email_chain.invoke({
                "job_description": str(job_data),
                "link_list": links
            }).content

        except Exception as e:
            error = str(e)
            print("Error:", e)

    return render_template("index.html", email=email, job=job_data, error=error)


if __name__ == "__main__":
    app.run(debug=True)
