import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import json

from src.document_adder import DocumentAdder
from src.preprocessing import transform_record

from src.engine import MATCH_HYBRID, MATCH_SEMANTIC, SearchEngine
from src.search import MATCH_ANY
from src.autocomplete import Autocomplete

from frontend.autocomplete_input import autocomplete_search_input
from frontend.document_store import DocumentStore
from frontend.results import render_results
from frontend.styles import apply_styles
from frontend.layout import (
    render_header,
    render_sidebar,
    render_section_heading,
    render_empty_state,
)


# --------------------------------------------------
# PAGE CONFIGURATION & THEME
# --------------------------------------------------

st.set_page_config(
    page_title="LCQA Islamic Search Engine",
    page_icon="\U0001F4D6",
    layout="wide"
)

from pathlib import Path
if not Path("indexes/index_info.json").exists():
    with st.spinner("Downloading dataset and pre-built search index (~20 seconds)..."):
        import gzip, shutil, tarfile, urllib.request

        doc_path = Path("data/processed/documents.jsonl")
        if not doc_path.exists() or doc_path.stat().st_size < 10_000_000:
            doc_path.parent.mkdir(parents=True, exist_ok=True)
            gz_path = Path("data/processed/documents.jsonl.gz")
            urllib.request.urlretrieve(
                "https://huggingface.co/datasets/zainabkamal/lcqa-documents/resolve/main/documents.jsonl.gz",
                gz_path,
            )
            with gzip.open(gz_path, "rb") as f_in, open(doc_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            gz_path.unlink(missing_ok=True)

        tar_path = Path("indexes.tar.gz")
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/zainabkamal/lcqa-documents/resolve/main/indexes.tar.gz",
            tar_path,
        )
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(".")
        tar_path.unlink(missing_ok=True)

st.markdown(
    """<style>
    [data-testid="stTextInput"] input {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: #ffffff !important;
    }
    </style>""",
    unsafe_allow_html=True,
)

apply_styles()

st.markdown(
    """
    <style>
    div[data-testid="stTextArea"] textarea {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        caret-color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """<style>
    div[data-testid="stForm"] div[data-testid="stTextInput"] input,
    div[data-testid="stTextInput"] input[type="text"],
    div[data-baseweb="input"] input {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: #ffffff !important;
    }
    div[data-baseweb="input"] input::placeholder {
        color: #cbd5e1 !important;
        -webkit-text-fill-color: #cbd5e1 !important;
        opacity: 1 !important;
    }
    </style>""",
    unsafe_allow_html=True,
)

render_header()


# --------------------------------------------------
# LOAD BACKEND COMPONENTS
# --------------------------------------------------

@st.cache_resource
def load_search_engine():
    engine = SearchEngine()

    # Warm up the lexical index for faster first searches.
    engine.search("allah", MATCH_ANY, top_k=1)

    # Warm up semantic search when a semantic index is available.
    if engine.semantic_available:
        engine.search("allah", MATCH_SEMANTIC, top_k=1)

    return engine


@st.cache_resource
def load_document_store():
    return DocumentStore("data/processed/documents.jsonl")


@st.cache_resource
def load_autocomplete(_engine):
    return Autocomplete(
        _engine.lexicon,
        _engine.searcher
    )


# --------------------------------------------------
# INITIALIZE COMPONENTS
# --------------------------------------------------

try:
    engine = load_search_engine()
    document_store = load_document_store()
    autocomplete = load_autocomplete(engine)

except FileNotFoundError as error:
    st.error(f"Required project files were not found: {error}")
    st.info("Make sure the dataset and generated indexes are available.")
    st.stop()

except Exception as error:
    st.error(f"Could not initialize the search engine: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR SEARCH SETTINGS
# --------------------------------------------------

mode, top_k = render_sidebar(engine.info)

if mode in (MATCH_SEMANTIC, MATCH_HYBRID) and not engine.semantic_available:
    st.warning(
        "Semantic search is unavailable. "
        "Please build the index using Python 3.13 with Gensim installed."
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "lcqa_search_output" not in st.session_state:
    st.session_state["lcqa_search_output"] = None

if "lcqa_query" not in st.session_state:
    st.session_state["lcqa_query"] = ""

if "lcqa_last_submit_seq" not in st.session_state:
    st.session_state["lcqa_last_submit_seq"] = 0

if "lcqa_pending_search" not in st.session_state:
    st.session_state["lcqa_pending_search"] = False


# --------------------------------------------------
# SEARCH INPUT AND LIVE AUTOCOMPLETE
# --------------------------------------------------

_prev_state = st.session_state.get("lcqa_query_component", {}).get("input_state", {})
_pending_query = _prev_state.get("query", st.session_state["lcqa_query"]) if isinstance(_prev_state, dict) else st.session_state["lcqa_query"]
_suggestions = autocomplete.suggest_last_word(_pending_query) if _pending_query.strip() else []

current_query, submit_seq = autocomplete_search_input(
    "Enter your question or keywords",
    suggestions=_suggestions,
    placeholder="Example: zakat on gold, fasting while travelling, inheritance shares...",
    default=st.session_state["lcqa_query"],
    cache_version=getattr(autocomplete, "term_count", 0),
    key="lcqa_query_component",
)

_last_seq = st.session_state.get("lcqa_last_submit_seq", 0)
enter_submitted = submit_seq > _last_seq
st.session_state["lcqa_last_submit_seq"] = submit_seq

button_submitted = st.button(
    "Search",
    use_container_width=True,
    type="primary",
    key="lcqa_search_button",
)
submitted = enter_submitted or button_submitted

if submitted:
    st.session_state["lcqa_query"] = current_query
    if not current_query.strip():
        st.session_state["lcqa_search_output"] = None
        st.warning("Please enter a search query.")
    else:
        try:
            with st.spinner("Searching the Islamic knowledge database..."):
                output = engine.search(
                    query=current_query,
                    mode=mode,
                    top_k=top_k,
                )
            st.session_state["lcqa_search_output"] = output
        except Exception as error:
            st.session_state["lcqa_search_output"] = None
            st.error(f"An error occurred during search: {error}")


# --------------------------------------------------
# DISPLAY SAVED SEARCH RESULTS
# --------------------------------------------------

saved_output = st.session_state["lcqa_search_output"]

if saved_output is not None:

    col_spacer, col_clear = st.columns([6, 1])

    with col_clear:
        if st.button(
            "Clear results",
            key="lcqa_clear_results",
            use_container_width=True
        ):
            st.session_state["lcqa_search_output"] = None
            st.rerun()

    render_results(
        saved_output,
        document_store.get_documents
    )

else:
    render_empty_state()


# --------------------------------------------------
# ADD NEW DOCUMENTS
# --------------------------------------------------

st.divider()

render_section_heading(
    "Add a new document",
    "Grow the knowledge base with a question, its answer and "
    "the supporting context. New documents are indexed straight away."
)

document_adder = DocumentAdder(engine, document_store)

tab_json, tab_txt, tab_manual = st.tabs(
    ["Upload JSON", "Upload TXT", "Manual Entry"]
)


def add_and_report(document):

    try:
        result = document_adder.add_document(document)

        st.success(
            f"Document added successfully! "
            f"Document ID: {result['doc_id']} "
            f"(+{result['new_terms']} new terms, "
            f"{result['total_docs']:,} total indexed docs)"
        )

    except Exception as error:
        st.error(f"Could not add document: {error}")


# --------------------------------------------------
# JSON UPLOAD
# --------------------------------------------------

with tab_json:

    st.caption(
        "Upload one document as a .json or .jsonl file, "
        "in the format below or in the raw LCQA format."
    )

    with st.expander("View expected JSON schema"):
        st.code(
            '{\n'
            '  "title": "Nisab threshold for gold zakat",\n'
            '  "content": "The nisab for gold is 87.48 grams of pure gold.",\n'
            '  "context": "Classical Islamic jurisprudence measurement.",\n'
            '  "metadata": {"source": "manual_json"}\n'
            '}',
            language="json"
        )

    uploaded_json = st.file_uploader(
        "Choose a JSON or JSONL file",
        type=["json", "jsonl"],
        key="json_upload"
    )

    if st.button("Add JSON document"):

        if uploaded_json is None:
            st.warning("Please upload a JSON file.")

        else:
            try:
                raw_text = uploaded_json.getvalue().decode("utf-8")

                if uploaded_json.name.lower().endswith(".jsonl"):
                    records = [
                        json.loads(line)
                        for line in raw_text.splitlines()
                        if line.strip()
                    ]
                else:
                    records = json.loads(raw_text)

                if isinstance(records, dict):
                    records = [records]

                if not isinstance(records, list) or len(records) != 1:
                    raise ValueError(
                        "Please provide exactly one JSON document."
                    )

                record = records[0]

                if not isinstance(record, dict):
                    raise ValueError(
                        "The JSON document must be an object."
                    )

                # Standard project document format.
                if all(
                    key in record
                    for key in ["title", "content", "context"]
                ):
                    document = {
                        "title": record["title"],
                        "content": record["content"],
                        "context": record["context"],
                        "metadata": record.get("metadata", {})
                    }

                # Original LCQA dataset format.
                elif all(
                    key in record
                    for key in ["Question", "Answer", "document"]
                ):
                    document = transform_record(record, 1)

                    if document is None:
                        raise ValueError(
                            "The raw LCQA document contains empty "
                            "required fields."
                        )

                    document.pop("doc_id", None)

                else:
                    raise ValueError("Unrecognized JSON format.")

                add_and_report(document)

            except Exception as error:
                st.error(f"Invalid JSON: {error}")


# --------------------------------------------------
# TXT UPLOAD
# --------------------------------------------------

with tab_txt:

    st.caption(
        "Give the question and its supporting context, "
        "then upload a text file that holds the answer."
    )

    txt_title = st.text_input(
        "Document title",
        placeholder="e.g., Difference between Zakat and Sadaqah",
        key="txt_title"
    )

    txt_context = st.text_area(
        "Supporting context",
        placeholder="Enter the Hadith or scholarly reference context...",
        key="txt_context"
    )

    uploaded_txt = st.file_uploader(
        "Choose a TXT file containing the answer",
        type=["txt"],
        key="txt_upload"
    )

    if st.button("Add TXT document"):

        if (
            not txt_title.strip()
            or not txt_context.strip()
            or uploaded_txt is None
        ):
            st.warning(
                "Please provide a title, context, and TXT file."
            )

        else:
            try:
                answer = uploaded_txt.getvalue().decode("utf-8")

                document = {
                    "title": txt_title,
                    "content": answer,
                    "context": txt_context,
                    "metadata": {
                        "answer_length": len(answer.split()),
                        "context_length": len(txt_context.split())
                    }
                }

                add_and_report(document)

            except Exception as error:
                st.error(f"Could not read TXT file: {error}")


# --------------------------------------------------
# MANUAL ENTRY
# --------------------------------------------------

with tab_manual:

    with st.form("manual_document_form"):

        manual_title = st.text_input(
            "Question / Title",
            placeholder="e.g., What are the conditions for valid Tayammum?"
        )

        manual_content = st.text_area(
            "Answer / Content",
            placeholder="Write the scholarly answer..."
        )

        manual_context = st.text_area(
            "Supporting Context",
            placeholder="Provide supporting Hadith or Quranic reference..."
        )

        manual_submit = st.form_submit_button("Add document")

    if manual_submit:

        document = {
            "title": manual_title,
            "content": manual_content,
            "context": manual_context,
            "metadata": {
                "answer_length": len(manual_content.split()),
                "context_length": len(manual_context.split())
            }
        }

        add_and_report(document)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="lcqa-footer">'
    'LCQA-Islamic Search Engine &bull; DSA Project &bull; NUST SEECS'
    '</div>',
    unsafe_allow_html=True,
)






