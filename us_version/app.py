"""Local web UI:  python app.py   (opens http://localhost:8501, nothing leaves your machine)"""
import html

import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():  # plain `python app.py` or the editor's Run button
    import sys
    from streamlit.web import cli
    # localhost: without it Streamlit serves the page to every device on the same network
    sys.argv = ["streamlit", "run", __file__, "--server.address=localhost", "--browser.gatherUsageStats=false"]
    sys.exit(cli.main())

import config as C

st.set_page_config(page_title="Legal Research RAG", layout="wide")


@st.cache_resource(show_spinner="Loading the index and models. This takes about 20 seconds the first time ...")
def engine():
    from rag import LegalRAG  # imported here: at the top of the file it leaves the page blank for ~15 s
    return LegalRAG()


def hl(text, passages):
    t = html.escape(text)
    for p in passages:
        t = t.replace(html.escape(p), f"<mark>{html.escape(p)}</mark>")
    return t


st.title("Legal Research Assistant")
st.caption("Hybrid search over US Supreme Court and federal appellate opinions, plus your own documents. "
           "Returns only passages a cross-encoder judges relevant above the threshold.")
rag = engine()  # here, not in the sidebar: the loading message shows where the search box will appear

with st.sidebar:
    threshold = st.slider("Relevance threshold", 0.50, 0.95, C.THRESHOLD, 0.01,
                          help="Cross-encoder probability that a passage answers the question.")
    k = st.slider("Max passages", 3, 10, C.TOP_K)
    show_near = st.checkbox("Show below-threshold candidates", value=True)
    st.markdown(f"**Index:** {len(rag.cases):,} decisions · {len(rag.chunks):,} passages")

q = st.text_input("Ask a question about a case or legal issue",
                  placeholder="e.g. What standard of review applies to a trial court's decision to exclude expert testimony?")
if q:
    with st.spinner("Searching ..."):
        out = rag.search(q, top_k=k, threshold=threshold)
    res = out["results"]
    if out["focus_cases"]:
        st.info("Focused on: " + "; ".join(out["focus_cases"]))
    st.subheader(f"{len(res)} passage(s) at relevance ≥ {threshold:.2f}")

    d = out["digest"]
    if res:
        with st.container(border=True):
            st.markdown("#### Key details")
            for case, h in d["holdings"]:
                st.markdown(f"- **Holding** ({case}): {h}")
            if d["statutes"]:
                st.markdown("- **Provisions:** " + "; ".join(d["statutes"]))
            if d["authorities"]:
                st.markdown("- **Authorities cited:** " + "; ".join(d["authorities"][:6]))
            st.markdown("- **Cases:** " + "; ".join(d["cases"]))

    for n, r in enumerate(res, 1):
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{n}. {r['case_name']}**, {r['citation']} · {r['court']} · {r['date'][:4]}  \n"
                        f"_{r['voice']}{' - ' + r['author'] if r['author'] else ''}_ · cited by {r['cited_by']:,}")
            c2.metric("Relevance", f"{r['score']:.2f}")
            for kind, sents in r["key_sentences"].items():
                st.markdown(f"**{kind}:** {sents[0]}")
            st.markdown(f"<div style='font-size:0.92em;line-height:1.5'>{hl(r['text'], r['key_passages'])}</div>",
                        unsafe_allow_html=True)
            tags = r["statutes"] + r["citations"][:4]
            if tags:
                st.caption(" · ".join(tags))

    if not res:
        st.warning("No passage met the threshold. Rephrase, name the case, or lower the threshold.")
    if show_near and out["near_misses"]:
        with st.expander("Below-threshold candidates"):
            for r in out["near_misses"]:
                st.markdown(f"- `{r['score']:.2f}` **{r['case_name']}** ({r['voice']}): {r['text'][:300]} ...")
