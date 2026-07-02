import json
from pathlib import Path
import time

import inngest
import requests
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")

if "ingest_status" not in st.session_state:
    st.session_state.ingest_status = "idle"
if "ingest_file_key" not in st.session_state:
    st.session_state.ingest_file_key = None
if "ingested_file" not in st.session_state:
    st.session_state.ingested_file = None
if "ingested_chunks" not in st.session_state:
    st.session_state.ingested_chunks = None
if "ingest_event_id" not in st.session_state:
    st.session_state.ingest_event_id = None


@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_application", is_production=False)


def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path(os.getenv("UPLOAD_DIR", "uploads"))
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_path.write_bytes(file.getbuffer())
    return file_path


def send_rag_ingest_event(pdf_path: Path) -> str:
    client = get_inngest_client()
    ids = client.send_sync(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": pdf_path.name,
                "source_id": pdf_path.name,
            },
        )
    )
    if not ids:
        raise RuntimeError("Inngest did not return an event id — is the dev server running on port 8288?")
    return ids[0]


def send_rag_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    ids = client.send_sync(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={
                "question": question,
                "top_k": top_k,
            },
        )
    )
    if not ids:
        raise RuntimeError("Inngest did not return an event id — is the dev server running on port 8288?")
    return ids[0]


def _inngest_api_base() -> str:
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json().get("data", [])


def _parse_output(output) -> dict:
    if output is None:
        return {}
    if isinstance(output, str):
        if not output.strip():
            return {}
        try:
            parsed = json.loads(output)
            return parsed if isinstance(parsed, dict) else {"answer": output}
        except json.JSONDecodeError:
            return {"answer": output}
    if isinstance(output, dict):
        return output
    return {"answer": str(output)}


def _run_is_done(run: dict) -> bool:
    status = run.get("status")
    if status in ("Failed", "Cancelled"):
        raise RuntimeError(f"Function run {status}")
    if status not in ("Completed", "Succeeded", "Success", "Finished"):
        return False

    output = _parse_output(run.get("output"))
    return bool(output.get("answer") or output.get("ingested") is not None)


def wait_for_run_output(
    event_id: str,
    timeout_s: float = 600.0,
    poll_interval_s: float = 1.0,
    progress_callback=None,
) -> dict:
    start = time.time()
    last_status = None
    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = max(runs, key=lambda r: r.get("run_started_at") or "")
            status = run.get("status")
            last_status = status or last_status
            if progress_callback:
                progress_callback(status or "Waiting", int(time.time() - start))
            if _run_is_done(run):
                return _parse_output(run.get("output"))
        elif progress_callback:
            progress_callback("Waiting for run to start", int(time.time() - start))

        if time.time() - start > timeout_s:
            raise TimeoutError(
                f"Timed out after {int(timeout_s)}s (last status: {last_status}). "
                "Check the Inngest dev server — the run may still be processing."
            )
        time.sleep(poll_interval_s)


def start_ingestion(uploaded_file) -> None:
    file_key = f"{uploaded_file.name}:{uploaded_file.size}"
    try:
        path = save_uploaded_pdf(uploaded_file)
        event_id = send_rag_ingest_event(path)
    except Exception as e:
        st.session_state.ingest_status = "failed"
        st.session_state.ingest_event_id = None
        st.error(f"Failed to send ingest event: {e}")
        return

    st.session_state.ingest_status = "ingesting"
    st.session_state.ingested_file = uploaded_file.name
    st.session_state.ingested_chunks = None
    st.session_state.ingest_event_id = event_id
    st.session_state.ingest_file_key = file_key


def poll_ingestion() -> None:
    event_id = st.session_state.ingest_event_id
    if not event_id:
        return

    progress = st.empty()
    try:
        def on_progress(status: str, elapsed_s: int) -> None:
            progress.info(
                f"**Ingestion in progress** — `{st.session_state.ingested_file}`\n\n"
                f"Status: `{status}` · Elapsed: {elapsed_s}s · Event: `{event_id}`\n\n"
                "Chunking PDF → embedding with Ollama → storing in Qdrant. "
                "This can take several minutes for large files."
            )

        on_progress("Processing", 0)
        output = wait_for_run_output(event_id, progress_callback=on_progress)
        chunks = output.get("ingested", 0)

        st.session_state.ingest_status = "completed"
        st.session_state.ingested_chunks = chunks
        st.session_state.ingest_event_id = None
        progress.empty()
    except (TimeoutError, RuntimeError) as e:
        st.session_state.ingest_status = "failed"
        st.session_state.ingest_event_id = None
        st.session_state.ingest_file_key = None
        progress.empty()
        st.error(str(e))


def reset_ingest_state() -> None:
    st.session_state.ingest_status = "idle"
    st.session_state.ingest_file_key = None
    st.session_state.ingested_file = None
    st.session_state.ingested_chunks = None
    st.session_state.ingest_event_id = None


st.title("Upload a PDF to Ingest")

col_upload, col_reset = st.columns([3, 1])
with col_reset:
    if st.button("Reset", help="Clear ingest state and allow re-uploading the same file"):
        reset_ingest_state()
        st.rerun()

uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None:
    current_key = f"{uploaded.name}:{uploaded.size}"
    needs_new_ingest = (
        st.session_state.ingest_status != "ingesting"
        and current_key != st.session_state.ingest_file_key
    )
    if needs_new_ingest:
        start_ingestion(uploaded)

if st.session_state.ingest_status == "ingesting" and st.session_state.ingest_event_id:
    poll_ingestion()

if st.session_state.ingest_status == "ingesting":
    st.info(
        f"Ingestion running for **{st.session_state.ingested_file}**. "
        "You can still ask questions below — answers use whatever is already in Qdrant."
    )
elif st.session_state.ingest_status == "completed":
    st.success(
        f"**Ingestion completed** for `{st.session_state.ingested_file}` "
        f"({st.session_state.ingested_chunks} chunks stored)."
    )
elif st.session_state.ingest_status == "failed":
    st.warning("Ingestion failed. Click **Reset** and upload the PDF again to retry.")

st.divider()
st.title("Ask a question about your PDFs")

with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input(
        "How many chunks to retrieve",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
    )
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        try:
            with st.spinner("Generating answer (Ollama can take 1–3 minutes)..."):
                event_id = send_rag_query_event(question.strip(), int(top_k))
                output = wait_for_run_output(event_id)
                answer = output.get("answer", "")
                sources = output.get("sources", [])
        except TimeoutError as e:
            st.warning(str(e))
            answer = ""
            sources = []
        except RuntimeError as e:
            st.error(str(e))
            answer = ""
            sources = []
        except Exception as e:
            st.error(f"Failed to send query event: {e}")
            answer = ""
            sources = []

        st.subheader("Answer")
        st.write(answer or "(No answer)")
        if sources:
            st.caption("Source")
            st.write(sources[0])
