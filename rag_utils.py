import re
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    CouldNotRetrieveTranscript
)
from xml.etree.ElementTree import ParseError

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_groq import ChatGroq
import subprocess
import json
import tempfile
import os

def get_transcript_with_ytdlp(video_url):
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "%(id)s.%(ext)s")

        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-auto-sub",
            "--sub-lang", "en,hi",
            "--sub-format", "vtt",
            "-o", output_path,
            video_url
        ]

        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=25
        )

        vtt_files = sorted(
            [f for f in os.listdir(tmpdir) if f.endswith(".vtt")],
            key=lambda x: ("en" not in x, "hi" not in x)
        )

        if not vtt_files:
            raise ValueError("No captions found for this video.")

        vtt_path = os.path.join(tmpdir, vtt_files[0])
        with open(vtt_path, "r", encoding="utf-8") as f:
            return f.read()



def clean_vtt(vtt_text):
    lines = vtt_text.splitlines()
    text = []
    for line in lines:
        if "-->" in line:
            continue
        if re.match(r"^\d+$", line):
            continue
        text.append(line)
    return " ".join(text)

def extract_video_id(url):
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    return match.group(1) if match else None

def build_vector_store(video_url):
    vtt_text = get_transcript_with_ytdlp(video_url)
    transcript_text = clean_vtt(vtt_text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    documents = splitter.split_text(transcript_text)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(documents, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return {
        "index": index,
        "documents": documents,
        "model": model
    }
def answer_question(vector_store, question):
    if vector_store is None:
        return "Please load a video first."

    model = vector_store["model"]
    index = vector_store["index"]
    documents = vector_store["documents"]

    query_embedding = model.encode([question]).astype("float32")
    distances, indices = index.search(query_embedding, k=4)

    context = "\n\n".join(documents[i] for i in indices[0])

    prompt = f"""
You are a helpful assistant.
Answer ONLY from the provided context.
If the answer is not present, say you don't know.

Context:
{context}

Question:
{question}
"""

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.2
    )

    return llm.invoke(prompt).content

