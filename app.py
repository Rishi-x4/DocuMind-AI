
import os
import streamlit as st
from dotenv import load_dotenv

from document_processor import (
    extract_text_from_file,
    split_text_into_chunks
)

from rag_engine import (
    DocumentSearch,
    generate_answer
)


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "theme_choice": "System Default",
    "search_engine": None,
    "chat_history": [],
    "documents_processed": False,
    "question_input": "",
    "processed_files": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.selectbox(
        "Appearance",
        ["System Default", "Light", "Dark"],
        key="theme_choice"
    )

    st.divider()

    st.subheader("📂 Your Documents")

    uploaded_files = st.file_uploader(
        "Upload Your Documents",
        type=["pdf", "docx", "txt", "csv", "pptx"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, CSV and PPTX"
    )

    process_button = st.button(
        "📄 Process Documents",
        use_container_width=True
    )

    clear_chat = st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    )


# ==========================================
# THEME COLORS
# ==========================================

theme = st.session_state.theme_choice

if theme == "Light":

    bg = "#F4F8FC"
    surface = "#FFFFFF"
    text = "#172B40"
    muted = "#53677D"
    accent = "#397DBB"
    border = "#C7D9EA"
    notice_bg = "#E5F1FC"
    notice_border = "#397DBB"

elif theme == "Dark":

    bg = "#080B12"
    surface = "#111B2A"
    text = "#F2F6FC"
    muted = "#B5C5D8"
    accent = "#75AADB"
    border = "#31577D"
    notice_bg = "#162438"
    notice_border = "#75AADB"

else:

    bg = "var(--background-color)"
    surface = "var(--secondary-background-color)"
    text = "var(--text-color)"
    muted = "var(--text-color)"
    accent = "#397DBB"
    border = "var(--border-color)"
    notice_bg = "var(--secondary-background-color)"
    notice_border = "#397DBB"


# ==========================================
# CUSTOM CSS
# ==========================================

if theme != "System Default":

    st.markdown(
        f"""
        <style>

        html {{
            color-scheme: {"light" if theme == "Light" else "dark"};
        }}

        .stApp {{
            background-color: {bg} !important;
            color: {text} !important;
        }}

        [data-testid="stSidebar"] {{
            background-color: {surface} !important;
        }}

        [data-testid="stHeader"] {{
            background-color: {bg} !important;
        }}

        /* Headings */

        .stApp h1,
        .stApp h2,
        .stApp h3 {{
            color: {accent} !important;
        }}

        /* General text */

        .stApp p,
        .stApp label,
        .stApp li {{
            color: {text};
        }}

        /* Captions */

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: {muted} !important;
        }}

        /* Selectbox */

        [data-baseweb="select"] > div {{
            background-color: {surface} !important;
            color: {text} !important;
            border-color: {border} !important;
        }}

        /* Buttons */

        .stApp .stButton > button {{
            background-color: {accent} !important;
            color: #FFFFFF !important;
            border: 2px solid {accent} !important;
            border-radius: 9px !important;
            font-weight: 700 !important;
            min-height: 44px;
        }}

        .stApp .stButton > button * {{
            color: #FFFFFF !important;
        }}

        .stApp .stButton > button:hover {{
            background-color: #245F96 !important;
            border-color: #245F96 !important;
        }}

        /* File uploader */

        [data-testid="stFileUploader"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 12px !important;
            padding: 12px !important;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            background-color: {surface} !important;
            border: 1px dashed {border} !important;
            border-radius: 10px !important;
        }}

        [data-testid="stFileUploaderDropzone"] * {{
            color: {text} !important;
        }}

        [data-testid="stFileUploaderDropzone"] button {{
            background-color: {accent} !important;
            color: #FFFFFF !important;
            border: 1px solid {accent} !important;
        }}

        [data-testid="stFileUploaderDropzone"] button * {{
            color: #FFFFFF !important;
        }}

        /* Text inputs */

        .stTextInput input {{
            background-color: {surface} !important;
            color: {text} !important;
            -webkit-text-fill-color: {text} !important;
            border: 1px solid {border} !important;
        }}

        .stTextInput input::placeholder {{
            color: {muted} !important;
            -webkit-text-fill-color: {muted} !important;
            opacity: 1 !important;
        }}

        /* Form */

        [data-testid="stForm"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 12px !important;
            padding: 14px !important;
        }}

        /* Chat messages */

        [data-testid="stChatMessage"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 12px !important;
        }}

        /* Expanders */

        [data-testid="stExpander"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 10px !important;
        }}

        /* Dividers */

        .stApp hr {{
            border-color: {border} !important;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# CLEAR CHAT
# ==========================================

if clear_chat:

    st.session_state.chat_history = []
    st.session_state.question_input = ""

    st.rerun()


# ==========================================
# API KEY CHECK
# ==========================================

if not API_KEY:

    st.error(
        "Google API key not found. "
        "Please check your .env file."
    )

    st.stop()


# ==========================================
# HEADER
# ==========================================

st.title("📚 DocuMind AI")

st.markdown("### Your Intelligent Document Assistant")

st.write(
    "Upload your documents, ask questions, "
    "and get intelligent answers powered by Google Gemini."
)

st.caption(
    "Supported formats: PDF | DOCX | TXT | CSV | PPTX"
)

st.divider()


# ==========================================
# PROCESS DOCUMENTS
# ==========================================

if process_button:

    if not uploaded_files:

        st.warning("Please upload at least one document.")

    else:

        # Remove the previous index before processing.
        st.session_state.search_engine = None
        st.session_state.documents_processed = False
        st.session_state.processed_files = []
        st.session_state.chat_history = []

        try:

            all_chunks = []
            successful_files = []

            with st.spinner("Processing your documents..."):

                for uploaded_file in uploaded_files:

                    try:

                        text_content = extract_text_from_file(
                            uploaded_file
                        )

                        chunks = split_text_into_chunks(
                            text_content
                        )

                        if not chunks:
                            raise ValueError(
                                "No usable text chunks were created."
                            )

                        for chunk in chunks:

                            all_chunks.append(
                                f"Document: {uploaded_file.name}\n{chunk}"
                            )

                        successful_files.append(
                            uploaded_file.name
                        )

                    except Exception as file_error:

                        st.warning(
                            f"Could not process "
                            f"{uploaded_file.name}: {file_error}"
                        )

                if not all_chunks:

                    raise ValueError(
                        "No readable content was found "
                        "in the uploaded documents."
                    )

                search_engine = DocumentSearch()

                search_engine.build_index(all_chunks)

                st.session_state.search_engine = search_engine
                st.session_state.documents_processed = True
                st.session_state.processed_files = successful_files

            st.success(
                f"Successfully processed "
                f"{len(successful_files)} document(s)!"
            )

            with st.expander("📂 Processed Documents"):

                for file_name in successful_files:
                    st.write(f"✅ {file_name}")

        except Exception as error:

            st.session_state.search_engine = None
            st.session_state.documents_processed = False

            st.error(
                f"Document processing failed: {error}"
            )


# ==========================================
# CHAT SECTION
# ==========================================

st.subheader("💬 Chat with Your Documents")

if not st.session_state.documents_processed:

    st.markdown(
        f"""
        <div style="
            background-color: {notice_bg};
            color: {text};
            border: 1px solid {notice_border};
            border-left: 5px solid {notice_border};
            border-radius: 12px;
            padding: 20px;
            font-size: 17px;
            font-weight: 500;
            line-height: 1.6;
            width: 100%;
            box-sizing: border-box;
        ">
            📄 Upload your documents from the sidebar
            and click <b>Process Documents</b> to begin.
        </div>
        """,
        unsafe_allow_html=True
    )

else:

    st.success("Your documents are ready! Ask anything.")

    st.caption(
        "Currently loaded: "
        + ", ".join(st.session_state.processed_files)
    )

    # Display chat history

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Question input

    with st.form("document_chat_form", clear_on_submit=True):

        question = st.text_input(
            "Your question",
            placeholder="Ask a question about your documents...",
            label_visibility="collapsed",
            key="question_input"
        )

        send_button = st.form_submit_button(
            "➤ Send",
            use_container_width=True
        )

    # Process question

    if send_button:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching documents and generating your answer..."
                ):

                    try:

                        results = st.session_state.search_engine.search(
                            question,
                            top_k=4
                        )

                        answer = generate_answer(
                            API_KEY,
                            question,
                            results
                        )

                        if not answer:

                            answer = (
                                "I couldn't generate an answer. "
                                "Please try again."
                            )

                        st.markdown(answer)

                        st.markdown("#### 📖 Retrieved Sources")

                        for i, result in enumerate(results, start=1):

                            with st.expander(f"Source {i}"):

                                st.write(result["text"])

                                st.caption(
                                    f"Relevance score: "
                                    f"{result['score']:.3f}"
                                )

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as error:

                        st.error(
                            f"Something went wrong: {error}"
                        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "DocuMind AI | Intelligent Multi-Format Document Assistant"
)
