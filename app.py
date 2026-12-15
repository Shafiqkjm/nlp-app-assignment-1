"""Streamlit front end for NLP_Assignment1_PS1.ipynb.

The pipeline code is read from the notebook itself, so the app always runs the same
corpus, indexes, router, agent and verifier as the notebook. The heavy evaluation cells
(all 20 questions, stress tests, ablations) are skipped.

Run from this folder:
    streamlit run app.py
"""
import contextlib
import io
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "NLP_Assignment1_PS1.ipynb"

# Code cells that only evaluate or print checks; the app does not need them.
SKIP = ("results_A = [", "MUST = {", "for ref in sorted({r for refs", "def page_refs(")
STOP_AT = "results_C = [agent("          # first cell after the pipeline is defined


def pipeline_cells():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    for c in cells:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if src.lstrip().startswith(STOP_AT):
            break
        if src.lstrip().startswith("QS = list("):
            yield "QS = list(benchmark_df.itertuples())"      # needed by the router check; skip the baseline runs
            continue
        if any(src.lstrip().startswith(s) for s in SKIP):
            continue
        yield "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))


@st.cache_resource(show_spinner="Loading corpus, indexes and models (first start takes a few minutes)...")
def load_pipeline():
    os.chdir(HERE)                                    # so the notebook finds docs/ and writes to outputs/
    ns = {"__name__": "__notebook__"}
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        for src in pipeline_cells():
            ns["display"] = lambda *a, **k: None      # notebook tables are not needed here
            exec(compile(src, str(NOTEBOOK), "exec"), ns)
    return ns, log.getvalue()


st.set_page_config(page_title="Agentic QA - BITS policies", layout="wide")
st.title("Evidence-grounded agentic QA on BITS Pilani policies")

if not NOTEBOOK.exists():
    st.error(f"Put app.py in the same folder as {NOTEBOOK.name}.")
    st.stop()

NS, LOG = load_pipeline()
QS = NS["QS"]

with st.sidebar:
    st.subheader("System")
    st.write(f"**Generator:** {NS['llm'].name}")
    st.write(f"**Encoder:** {NS['embedder'].name}")
    st.write(f"**Verifier:** {NS['verifier'].name}")
    st.write(f"**Device:** {NS['DEVICE']}  |  **TAU:** {NS['TAU']:.3f}")
    st.subheader("Agent settings (ablations)")
    use_planner = st.checkbox("Planner / router", True)
    use_verifier = st.checkbox("Claim verifier", True)
    use_sparse = st.checkbox("BM25 (off = dense only)", True)
    sanitise = st.checkbox("Injection filter", True)
    with st.expander("Load log"):
        st.code(LOG[-6000:] or "(no output)")

tab_ask, tab_corpus, tab_bench = st.tabs(["Ask", "Corpus and search", "Benchmark"])

# ------------------------------------------------------------------ Ask
with tab_ask:
    labels = ["(type your own question)"] + [f"{r.question_id} [{r.question_type}] {r.question}" for r in QS]
    pick = st.selectbox("Benchmark question", labels)
    default = "" if pick == labels[0] else QS[labels.index(pick) - 1].question
    qid = "" if pick == labels[0] else QS[labels.index(pick) - 1].question_id
    question = st.text_area("Question", value=default, height=80)
    systems = st.multiselect("Systems", ["A: Direct LLM", "B: RAG", "C: Agentic verified"], default=["C: Agentic verified"])
    go = st.button("Answer", type="primary", disabled=not question.strip())

    if go:
        runs = {}
        with st.spinner("Running..."):
            with contextlib.redirect_stdout(io.StringIO()):
                if "A: Direct LLM" in systems:
                    runs["A: Direct LLM"] = NS["direct_llm"](question, qid)
                if "B: RAG" in systems:
                    runs["B: RAG"] = NS["rag"](question, qid)
                if "C: Agentic verified" in systems:
                    runs["C: Agentic verified"] = NS["agent"](question, qid, use_planner=use_planner, use_verifier=use_verifier,
                                                              use_sparse=use_sparse, sanitise=sanitise)
        st.session_state["runs"] = runs
        st.session_state["gold"] = QS[labels.index(pick) - 1] if qid else None

    runs = st.session_state.get("runs", {})
    gold = st.session_state.get("gold")
    if gold is not None and runs:
        with st.expander(f"Gold reference for {gold.question_id}", expanded=False):
            st.write(f"**Type:** {gold.question_type}  |  **Expected:** {gold.answerability}  |  **Refs:** {gold.gold_refs}")
            st.write(gold.gold_answer)

    for name, res in runs.items():
        st.markdown(f"### {name}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Behaviour", res["behaviour"])
        c2.metric("Confidence", f"{res['confidence']:.2f}")
        c3.metric("Tool calls", res["tool_calls"])
        c4.metric("Latency (s)", f"{res['latency_s']:.1f}")
        st.info(res["answer"])
        st.caption(f"Cited: {', '.join(res['citations']) or 'none'}  |  all claims supported: {res['evidence_supported']}"
                   "  |  confidence = supported claims / all claims")
        if res["claims"]:
            st.markdown("**Claim verdicts**")
            st.dataframe(pd.DataFrame(res["claims"]), use_container_width=True, hide_index=True)
        if res["evidence"]:
            with st.expander(f"Evidence used ({len(res['evidence'])} chunks)"):
                for e in res["evidence"]:
                    st.markdown(f"**{e['chunk_id']}**: {e['document_title']} ({e['version']}), page {e['page_number']}, "
                                f"section *{e.get('section', '')}*, score {e.get('score')}")
                    st.write(e["text"])
        tr = res.get("trace")
        if tr:
            with st.expander("Agent trace", expanded=True):
                st.write(f"**Query class:** {tr['query_class']}  |  **cycles:** {tr['cycles']}/{NS['MAX_CYCLES']}"
                         f"  |  **stop reason:** {tr['stop_reason']}")
                st.write("**Plan:**", tr["plan"])
                if tr["tool_log"]:
                    st.dataframe(pd.DataFrame(tr["tool_log"]), use_container_width=True, hide_index=True)
                for s in tr["sub_answers"]:
                    st.write("**Hop 1 answer:**", s)
                if tr["injections_removed"]:
                    st.warning(f"Injection filter removed: {tr['injections_removed']}")
                for c in tr["corrections"]:
                    st.write(f"**Attempt {c['attempt']}:** {c['answer']}")
                    st.caption(" | ".join(f"{v['verdict']}: {v['claim'][:80]}" for v in c["verdicts"]))
        if res.get("prompt"):
            with st.expander("Context supplied to the model"):
                st.code(res["prompt"])

# ------------------------------------------------------------------ Corpus
with tab_corpus:
    st.dataframe(NS["metadata_df"][["doc_id", "title", "version", "category", "status", "file"]], use_container_width=True, hide_index=True)
    chunks = NS["chunks_df"]
    st.caption(f"{chunks.doc_id.nunique()} documents, {len(chunks)} chunks")
    q = st.text_input("Search the index", "appeal against a disciplinary decision")
    tool = st.radio("Tool", ["dense_search", "bm25_search", "table_lookup"], horizontal=True)
    if q.strip():
        hits = NS["table_lookup"](q) if tool == "table_lookup" else getattr(NS["INDEX"], tool)(q, 5)
        for h in hits:
            st.markdown(f"**{h['chunk_id']}**: {h.get('document_title', '')}, page {h.get('page_number')}, score {h.get('score')}")
            st.write(h["text"][:900])
        if not hits:
            st.write("No match.")

# ------------------------------------------------------------------ Benchmark
with tab_bench:
    bench = NS["benchmark_df"].copy()
    bench["router_class"] = [NS["classify"](q) for q in bench.question]
    st.dataframe(bench[["question_id", "question_type", "router_class", "question", "answerability", "gold_refs"]],
                 use_container_width=True, hide_index=True)
    out = HERE / "outputs" / "comparison.csv"
    if out.exists():
        st.markdown("**Last notebook comparison (outputs/comparison.csv)**")
        st.dataframe(pd.read_csv(out), use_container_width=True, hide_index=True)
