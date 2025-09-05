import os
import re
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
from PyPDF2 import PdfReader
from io import BytesIO

# Load environment variables
load_dotenv()

# --- 1. 📦 Load LLM ---
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=os.environ.get("GOOGLE_API_KEY"))

# --- 2. 🧠 Job State Class ---
class JobState(TypedDict):
    """Represents the state of the job search process."""
    resume: str
    job_query: str
    jobs: list[tuple[str, str, str]]

# --- 3. 📄 Read Resume File (adapted for Streamlit) ---
def read_resume(uploaded_file) -> str:
    """Reads text content from a PDF file uploaded via Streamlit."""
    reader = PdfReader(BytesIO(uploaded_file.getvalue()))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

# --- 4. 🧠 Generate Google Query using LLM ---
def generate_query_node(state: JobState) -> JobState:
    """
    Generates a Google job search query based on the resume content.
    This node is the entry point for the LLM logic in the graph.
    """
    prompt = f"""
    You are an AI assistant helping someone search for jobs. Based on the following resume content, generate a concise Google Boolean job search query string.

    🎯 Goal: The query should help the user find relevant jobs (e.g., internships or entry-level positions) in AI, ML, Generative AI, or Healthcare in Lahore, Pakistan.

    📄 Resume:
    {state['resume']}

    🧠 Format example: ("AI Engineer" OR "Machine Learning Engineer") AND (Healthcare OR Chatbot) AND (Python OR YOLO) AND (Lahore OR Pakistan)

    Only return the query string. No explanation.
    """
    response = llm.invoke(prompt)
    state["job_query"] = response.content.strip().replace("\n", " ")
    return state

# --- 5. 🌐 Search Jobs using Serper API + Google ---
def search_jobs_node(state: JobState) -> JobState:
    """
    Searches for jobs using the generated query via the Serper API.
    """
    headers = {
        "X-API-KEY": os.environ.get("SERPER_API_KEY"),
        "Content-Type": "application/json"
    }
    data = {
        "q": f"{state['job_query']} site:linkedin.com OR site:rozee.pk OR site:mustakbil.com OR site:jobz.pk OR site:indeed.com"
    }
    
    try:
        response = requests.post("https://google.serper.dev/search", headers=headers, json=data)
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        results = response.json().get("organic", [])
        state["jobs"] = [(r["title"], r["link"], r["snippet"]) for r in results[:10]]
    except requests.exceptions.RequestException as e:
        st.error(f"Job search API failed: {e}")
        state["jobs"] = []
    
    return state

# --- 6. ✅ Define LangGraph ---
builder = StateGraph(JobState)
builder.add_node("generate_query", generate_query_node)
builder.add_node("search_jobs", search_jobs_node)
builder.set_entry_point("generate_query")
builder.add_edge("generate_query", "search_jobs")
builder.add_edge("search_jobs", END)
graph = builder.compile()

# --- 7. 🚀 Streamlit App ---
st.set_page_config(page_title="Resume Job Finder", layout="centered")

st.title("Resume-Powered Job Finder")
st.markdown("Upload your resume, and this app will find relevant jobs for you using an AI-powered search.")
st.markdown("---")

uploaded_file = st.file_uploader("📂 Upload your resume (PDF only)", type="pdf")

if uploaded_file:
    st.success("Resume uploaded successfully!")
    
    if st.button("🚀 Find Jobs"):
        if not os.environ.get("GOOGLE_API_KEY") or not os.environ.get("SERPER_API_KEY"):
            st.error("Missing API keys. Please set GOOGLE_API_KEY and SERPER_API_KEY in your `.env` file.")
        else:
            with st.spinner("🧠 Generating search query and finding jobs..."):
                try:
                    # Read the resume content
                    resume_text = read_resume(uploaded_file)
                    
                    # Initialize the graph state and invoke
                    initial_state = JobState(resume=resume_text, job_query="", jobs=[])
                    final_state = graph.invoke(initial_state)

                    # Display the generated query
                    st.subheader("🔍 Generated Search Query")
                    st.info(final_state["job_query"])

                    # Display the job results
                    st.markdown("---")
                    st.subheader("✅ Top Matching Jobs")
                    
                    if not final_state["jobs"]:
                        st.warning("No jobs found for this query. Try a different resume or broaden your search.")
                    else:
                        for i, (title, link, snippet) in enumerate(final_state["jobs"], 1):
                            st.markdown(f"**{i}. {title}**")
                            st.write(f"🔗 [Apply here]({link})")
                            st.write(f"📝 {snippet}")
                            st.markdown("---")
                            
                except Exception as e:
                    st.error(f"An error occurred: {e}")
