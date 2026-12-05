import os
import uuid
import streamlit as st

from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="StudySpace AI",
    page_icon="📚",
    layout="wide"
)


# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #11111b;
    color: white;
}

h1, h2, h3 {
    color: #c4b5fd;
}

.stButton > button {
    background-color: #7c3aed;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #6d28d9;
    color: white;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #1e1b2e;
}

/* PDF TEXT AREA */

.stTextArea textarea {
    background-color: #1e1b2e !important;
    color: #ffffff !important;
    border: 1px solid #7c3aed !important;
    border-radius: 10px !important;
    caret-color: white !important;
}

/* TEXT AREA LABEL */

.stTextArea label {
    color: #c4b5fd !important;
}

/* EXPANDER */

[data-testid="stExpander"] {
    border: 1px solid #39304f;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# SESSION STATE
# =====================================

defaults = {
    "messages": [],
    "pdf_text": "",
    "pdf_name": "",
    "pdf_chunks": [],
    "vector_store": None,
    "pdf_collection_id": None,
    "saved_database_loaded": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================
# API KEY
# =====================================

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error("Google API key not found. Check your Streamlit Secrets.")
    st.stop()


# =====================================
# GEMINI MODELS
# =====================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.3,
    timeout=60,
    max_retries=0
)

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)


# =====================================
# VOICE TRANSCRIPTION
# =====================================

def transcribe_audio(audio_file):

    client = genai.Client(api_key=api_key)

    audio_part = types.Part.from_bytes(
        data=audio_file.getvalue(),
        mime_type=audio_file.type or "audio/wav"
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            (
                "Transcribe the spoken words in this audio. "
                "Return only the transcription. "
                "Do not answer the question or add an explanation."
            ),
            audio_part
        ]
    )

    transcript = (response.text or "").strip()

    if not transcript:
        raise ValueError(
            "No speech detected. Please try again."
        )

    return transcript


# =====================================
# LOAD PREVIOUSLY SAVED CHROMADB
# =====================================

try:
    saved_vector_store = Chroma(
        collection_name="studyspace_pdf",
        embedding_function=embeddings_model,
        persist_directory="./chroma_db"
    )

    stored_data = saved_vector_store.get()

    if len(stored_data["ids"]) > 0:
        st.session_state.vector_store = saved_vector_store
        st.session_state.pdf_collection_id = "studyspace_pdf"
        st.session_state.saved_database_loaded = True

except Exception:
    st.session_state.saved_database_loaded = False


# =====================================
# PDF TEXT EXTRACTION
# =====================================

def extract_pdf_text(uploaded_file):

    reader = PdfReader(uploaded_file)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            pages.append(f"Page {page_number}\n{text}")

    return "\n\n".join(pages)


# =====================================
# TEXT CHUNKING
# =====================================

def split_text_into_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    return splitter.split_text(text)


# =====================================
# CHROMADB VECTOR DATABASE
# =====================================

def create_vector_database(chunks):

    collection_name = "studyspace_pdf"
    persist_directory = "./chroma_db"

    # Replace the previous PDF collection instead of mixing documents.

    try:
        old_vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings_model,
            persist_directory=persist_directory
        )

        old_vector_store.delete_collection()

    except Exception:
        pass

    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings_model,
        collection_name=collection_name,
        persist_directory=persist_directory
    )

    stored_data = vector_store.get()
    stored_count = len(stored_data["ids"])

    st.write("### ChromaDB Verification")
    st.write("Collection name:", collection_name)
    st.write("Chunks stored:", stored_count)

    if stored_count == len(chunks):
        st.success("Embeddings successfully stored in ChromaDB!")
    else:
        st.warning(
            "Stored chunk count does not match the number of chunks."
        )

    return vector_store, collection_name


# =====================================
# RAG QUESTION ANSWERING
# =====================================

def ask_pdf_question(question, vector_store):

    relevant_docs = vector_store.similarity_search(
        question,
        k=4
    )

    context = "\n\n".join(
        doc.page_content for doc in relevant_docs
    )

    prompt = f"""
    You are StudySpace AI, a helpful study assistant.

    Answer the student's question using the PDF context.

    Instructions:
    1. Use the provided PDF context.
    2. Explain in simple English.
    3. If the answer is not available in the PDF, say so.
    4. Do not invent information.

    PDF CONTEXT:
    {context}

    STUDENT QUESTION:
    {question}

    ANSWER:
    """

    response = llm.invoke(prompt)

    return response.content


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("📚 StudySpace AI")

st.sidebar.markdown("---")

feature = st.sidebar.radio(
    "Choose a feature",
    [
        "🏠 Home",
        "💬 AI Chat",
        "📝 Quiz Generator",
        "📖 Notes Summarizer",
        "📄 PDF Study Assistant"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption("Your personal AI study companion")


# =====================================
# HOME PAGE
# =====================================

if feature == "🏠 Home":

    st.title("📚 Welcome to StudySpace AI")

    st.subheader("Your Personal AI Study Companion")

    st.write(
        "StudySpace AI helps students understand topics, "
        "create quizzes, summarize notes and study PDF documents."
    )

    st.markdown("### Features")

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "💬 AI Chat\n\nAsk questions and learn concepts."
        )

        st.info(
            "📝 Quiz Generator\n\nGenerate quizzes from topics."
        )

    with col2:

        st.info(
            "📖 Notes Summarizer\n\nConvert long notes into summaries."
        )

        st.info(
            "📄 PDF Study Assistant\n\nAsk questions about uploaded PDFs."
        )


# =====================================
# AI CHAT
# =====================================

elif feature == "💬 AI Chat":

    st.title("💬 AI Study Chat")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Typed question
    user_question = st.chat_input(
        "Ask your study question..."
    )

    # Voice question
    st.markdown("### 🎙️ Ask using your voice")

    audio_question = st.audio_input(
        "Record your question",
        sample_rate=16000,
        key="chat_voice_input"
    )

    question_to_ask = user_question

    if audio_question is not None:
        st.audio(audio_question, format="audio/wav")

        if st.button("Transcribe and ask",
                     key="transcribe_voice_question"):

            try:
                with st.spinner("Converting your speech to text..."):
                    question_to_ask = transcribe_audio(audio_question)

                st.success("Speech converted to text!")
                st.write("**You said:**", question_to_ask)

            except Exception as e:
                st.error(f"Voice transcription failed: {e}")

                question_to_ask = None

    # Process question
    if question_to_ask and question_to_ask.strip():

        st.session_state.messages.append({
            "role": "user",
            "content": question_to_ask
        })

        with st.chat_message("user"):
            st.markdown(question_to_ask)

        # Build conversation history
        chat_history = [
            SystemMessage(content="""
            You are StudySpace AI, a helpful college study assistant.

            Instructions:
            1. Remember the previous conversation.
            2. Understand follow-up questions using chat history.
            3. If the user says "give it in points",
               convert the previous answer into bullet points.
            4. If the user says "make it short",
               shorten the previous answer.
            5. If the user says "explain simply",
               use easy language.
            6. If the user says "give an example",
               provide an example of the previous topic.
            7. Do not ask which topic when the context is clear.
            8. Use headings, numbered lists and bullet points
               wherever appropriate.
            """)

        ]

        for message in st.session_state.messages:
            if message["role"] == "user":
                chat_history.append(
                    HumanMessage(content=message["content"])
                )
            else:
                chat_history.append(
                    AIMessage(content=message["content"])
                )

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                try:
                    response = llm.invoke(chat_history)
                    answer = response.content

                    if isinstance(answer, list):
                        answer = "\n".join(
                            item["text"]
                            for item in answer
                            if isinstance(item, dict)
                            and item.get("type") == "text"
                        )

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Something went wrong: {e}")


# =====================================
# QUIZ GENERATOR
# =====================================

elif feature == "📝 Quiz Generator":

    st.title("📝 Quiz Generator")

    topic = st.text_input(
        "Enter your study topic"
    )

    number = st.selectbox(
        "Number of questions",
        [5, 10, 15]
    )

    if st.button("Generate Quiz"):

        if topic.strip():

            prompt = f"""
            Create {number} multiple-choice questions about {topic}.

            Give four options for each question.
            Provide the correct answer and a short explanation.
            """

            with st.spinner("Generating quiz..."):

                try:

                    response = llm.invoke(prompt)

                    st.markdown(response.content)

                except Exception as e:

                    st.error(f"Error: {e}")

        else:

            st.warning("Please enter a topic.")


# =====================================
# NOTES SUMMARIZER
# =====================================

elif feature == "📖 Notes Summarizer":

    st.title("📖 Notes Summarizer")

    notes = st.text_area(
        "Paste your study notes here",
        height=250
    )

    if st.button("Summarize Notes"):

        if notes.strip():

            prompt = f"""
            Summarize these study notes in simple English.

            Include:
            1. Important points
            2. Key definitions
            3. Short explanations

            NOTES:
            {notes}
            """

            with st.spinner("Summarizing..."):

                try:

                    response = llm.invoke(prompt)

                    st.markdown(response.content)

                except Exception as e:

                    st.error(f"Error: {e}")

        else:

            st.warning("Please enter your notes.")


# =====================================
# PDF STUDY ASSISTANT
# =====================================


# =====================================
# PDF STUDY ASSISTANT
# =====================================

elif feature == "📄 PDF Study Assistant":

    st.title("📄 PDF Study Assistant")

    st.write(
        "Upload your PDF, generate embeddings, "
        "store information and ask questions."
    )

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file:

        st.success(f"Uploaded: {uploaded_file.name}")

        try:
            pdf_page_count = len(PdfReader(uploaded_file).pages)
        except Exception as e:
            st.error(f"Unable to read PDF: {e}")
            pdf_page_count = 0

        if st.button("📖 Extract PDF Text"):

            try:
                with st.spinner("Extracting PDF text..."):

                    pdf_text = extract_pdf_text(uploaded_file)

                    if not pdf_text.strip():

                        st.warning(
                            "No readable text found in this PDF."
                        )

                    else:

                        st.session_state.pdf_text = pdf_text
                        st.session_state.pdf_name = uploaded_file.name

                        # Remove the previous PDF collection
                        # for the new document.

                        try:
                            old_vector_store = Chroma(
                                collection_name="studyspace_pdf",
                                embedding_function=embeddings_model,
                                persist_directory="./chroma_db"
                            )

                            old_vector_store.delete_collection()

                        except Exception:
                            pass

                        st.session_state.vector_store = None
                        st.session_state.pdf_chunks = []
                        st.session_state.pdf_collection_id = None
                        st.session_state.saved_database_loaded = False

                        st.success(
                            "PDF text extracted successfully!"
                        )

            except Exception as e:

                st.error(
                    f"PDF extraction failed: {e}"
                )

    # =================================
    # EXTRACTED PDF TEXT
    # =================================

    if st.session_state.pdf_text:

        st.markdown("---")

        st.subheader("📄 Extracted PDF Text")

        st.caption(
            f"Document: {st.session_state.pdf_name}"
        )

        with st.expander("View extracted text"):

            st.text_area(
                "PDF Content",
                st.session_state.pdf_text,
                height=250,
                key="extracted_pdf_content"
            )

        # =================================
        # TEXT CHUNKING
        # =================================

        chunks = split_text_into_chunks(
            st.session_state.pdf_text
        )

        st.session_state.pdf_chunks = chunks

        st.markdown("---")

        st.subheader("📊 PDF Processing Details")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Total Chunks",
                len(st.session_state.pdf_chunks)
            )

        with col2:
            if uploaded_file:
                st.metric(
                    "PDF Pages",
                    pdf_page_count
                )

        st.markdown("---")

        st.subheader("🧩 Text Chunking")

        st.write("Total chunks:", len(chunks))

        for index, chunk in enumerate(chunks):

            with st.expander(f"Chunk {index + 1}"):

                st.write(chunk)

        # =================================
        # EMBEDDINGS AND CHROMADB
        # =================================

        st.markdown("---")

        st.subheader("🧠 PDF Knowledge Base")

        if st.button(
            "Generate Embeddings & Store in ChromaDB"
        ):

            if not chunks:

                st.warning("No chunks available.")

            else:

                try:

                    with st.spinner(
                        "Generating embeddings and storing data..."
                    ):

                        vector_store, collection_id = (
                            create_vector_database(chunks)
                        )

                        st.session_state.vector_store = vector_store

                        st.session_state.pdf_collection_id = (
                            collection_id
                        )

                    st.success(
                        "Embeddings generated and stored successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"ChromaDB error: {e}"
                    )

    # =================================
    # ASK QUESTIONS ABOUT PDF
    # =================================

    st.markdown("---")

    st.subheader("💬 Ask Questions About Your PDF")

    if st.session_state.vector_store is not None:

        if not st.session_state.pdf_text:

            st.success(
                "Your previously saved PDF database is loaded. "
                "You can ask questions."
            )

        question = st.text_input(
            "Enter your question",
            key="pdf_question"
        )

        if st.button("Ask StudySpace AI"):

            if question.strip():

                with st.spinner(
                    "Searching PDF and generating answer..."
                ):

                    try:

                        answer = ask_pdf_question(
                            question,
                            st.session_state.vector_store
                        )

                        st.markdown("### 🤖 AI Answer")

                        st.write(answer)

                    except Exception as e:

                        st.error(
                            f"Question answering error: {e}"
                        )

            else:

                st.warning("Please enter a question.")

    else:

        st.info(
            "Upload a PDF, extract its text, and generate embeddings "
            "before asking questions."
        )
