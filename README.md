# StudySpace AI

🚀 **Live Demo:** [Open StudySpace AI](https://study-spaceai-gqgndlzqdttwwucqygxnj4.streamlit.app/)

An AI-powered college study assistant built using Python, Streamlit, Gemini API, LangChain, and ChromaDB.
# 📚 StudySpace AI – Personal AI Study Assistant

StudySpace AI is an AI-powered study assistant designed to help students learn more effectively using Generative AI, Large Language Models and Retrieval-Augmented Generation (RAG).

## 🚀 Features

- 💬 **AI Chat:** Ask questions and receive AI-generated explanations.
- 🧠 **Conversation Memory:** Understands follow-up questions using chat history.
- 📝 **Quiz Generator:** Generate multiple-choice questions on any topic.
- 📖 **Notes Summarizer:** Convert lengthy study notes into concise summaries.
- 📄 **PDF Study Assistant:** Upload PDFs and ask questions about their content.
- 🔍 **RAG:** Retrieve relevant information from uploaded PDF documents.
- 🗄️ **ChromaDB:** Store and retrieve document embeddings.
- 🎙️ **Voice Input:** Ask questions using voice recordings.

## 🛠️ Technologies Used

- Python
- Streamlit
- Google Gemini API
- LangChain
- ChromaDB
- Google Generative AI Embeddings
- PyPDF

## ⚙️ Run Locally

1. Clone the repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Create a `.env` file and add:

   `GOOGLE_API_KEY=your_api_key_here`

4. Run the application:

   `python -m streamlit run app.py`

## 🔐 Environment Variables

The application requires a Google Gemini API key. Never upload your `.env` file or API key to GitHub.

## 👩‍💻 Developer

Created as a BCA project to explore Generative AI, RAG and AI-powered application development.
