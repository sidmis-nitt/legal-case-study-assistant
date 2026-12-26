"""Local web UI:  python app.py   (opens http://localhost:8501)

Search runs on this computer. With "Write answers with Claude" on, the case facts, questions and the passages
found in "Study a case" (also passages from your own documents) are sent to Anthropic, through the Claude API or
the local Claude Code login. The toggle starts off: Claude is used only after you switch it on.
"""
import html

import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():  # plain `python app.py` or the editor's Run button
    import sys
    from streamlit.web import cli
    # localhost: without it Streamlit serves the page to every device on the same network
    sys.argv = ["streamlit", "run", __file__, "--server.address=localhost", "--browser.gatherUsageStats=false"]
    sys.exit(cli.main())

import config as C
import llm
from study import ANALYSE, CaseStudy

st.set_page_config(page_title="Indian Penal Code research", layout="wide")


@st.cache_resource(show_spinner="Loading the index and models. This takes about 20 seconds the first time ...")
def engine():
    from rag import LegalRAG  # imported here: at the top of the file it leaves the page blank for ~15 s
    return LegalRAG()


def hl(text, passages):
    t = html.escape(text)
    for p in passages:
        t = t.replace(html.escape(p), f"<mark>{html.escape(p)}</mark>")
    return t


def card(label, r):
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{label} {r['source']}**" + (f"  \n_{r['note']}_" if r["note"] else ""))
        c2.metric("Relevance", f"{r['score']:.2f}")
        for kind, sents in r["key_sentences"].items():
            st.markdown(f"**{kind}:** {sents[0]}")
        st.markdown(f"<div style='font-size:0.92em;line-height:1.5'>{hl(r['text'], r['key_passages'])}</div>",
                    unsafe_allow_html=True)
        tags = r["sections"] + r["citations"][:4]
        if tags:
            st.caption(" · ".join(tags))


st.title("Indian Penal Code research assistant")
st.caption("Ask in plain English. Answers are passages from the Indian Penal Code, 1860 and Supreme Court of India "
           "criminal judgments, found on this computer. This is legal information, not legal advice: for your own "
           "situation, speak to a lawyer. The IPC was replaced by the Bharatiya Nyaya Sanhita for offences committed "
           "on or after 1 July 2024.")
rag = engine()  # here, not in the sidebar: the loading message shows where the search box will appear

with st.sidebar:
    client = llm.get_client()  # not cached: picks up a login made while the app runs, and tests can patch it
    use_claude = st.toggle("Write answers with Claude", value=False, disabled=client is None,
                           help="Used in Study a case only.")
    if client is None:
        st.caption(llm.SETUP_HELP)
    else:
        st.caption(f"Claude answers through: {llm.backend_name(client)}")
    if use_claude:
        st.info("Claude is on: the case facts, your questions and the passages found, including passages "
                "from your own documents, are sent to Anthropic, "
                "whichever way Claude is reached (API key or Claude Code login). The search itself stays on this "
                "computer.")
    st.markdown("**Quick search**")
    threshold = st.slider("Relevance threshold", 0.50, 0.95, C.THRESHOLD, 0.01,
                          help="How sure the scoring model must be that a passage answers the question.")
    k = st.slider("Max passages", 3, 10, C.TOP_K)
    kinds = [m["kind"] for m in rag.cases.values()]
    mine = kinds.count("user")
    st.markdown(f"**Index:** {kinds.count('statute'):,} IPC sections · {kinds.count('judgment'):,} judgments · "
                + (f"{mine:,} of your documents · " if mine else "") + f"{len(rag.chunks):,} passages")
client = client if use_claude else None
study_tab, quick_tab = st.tabs(["Study a case", "Quick search"])


def show_passages(case, turn):
    if turn["queries"]:
        st.caption("Searched for: " + "; ".join(turn["queries"]))
    if not turn["passages"]:
        st.caption("No passages found.")
        return
    with st.expander("Passages " + ", ".join(f"P{n}" for n in sorted(turn["passages"]))):
        for n in turn["passages"]:
            p = case.passages[n - 1]
            card(f"P{n}" + (" (below threshold)" if p["below_threshold"] else "") + ".", p)


def show_question(turn):
    with st.chat_message("user"):
        st.markdown("Analyse this case" if turn["question"] == ANALYSE else turn["question"])


with study_tab:
    case = st.session_state.get("case")
    if case is None:
        st.caption("Describe a case you are working on, then ask questions about it. Each question searches the "
                   "Code and the judgments here. With Claude on, Claude writes an answer that cites the passages "
                   "found as [P1], [P2], ...")
        facts = st.text_area("Facts of the case", height=200, placeholder=(
            "e.g. During a quarrel over land, A hit B on the head with an iron rod. B died in hospital two days "
            "later. A says B attacked him first with a knife."))
        if st.button("Analyse this case", type="primary"):
            if facts.strip():
                st.session_state.case = CaseStudy(facts.strip())
                st.session_state.pending = ANALYSE
                st.rerun()
            st.warning("Type the facts of the case first.")
    else:
        head, chat = st.container(), st.container()  # filled below; head last so the notes include this turn
        asked = st.chat_input("Ask about this case")  # always drawn, also on the run that starts the analysis
        question = (st.session_state.pop("pending", None) or asked or "").strip()  # prepare() rejects blank
        with chat:
            for turn in case.turns:
                show_question(turn)
                with st.chat_message("assistant"):
                    if turn["answer"]:
                        st.markdown(turn["answer"])
                    if turn["citation_check"]:
                        st.warning(turn["citation_check"])
                    if turn["note"]:
                        st.warning(turn["note"])
                    if not turn["answer"] and not turn["note"]:
                        st.caption("Stopped before an answer was written.")
                    show_passages(case, turn)
            if question:
                show_question({"question": question})
                with st.chat_message("assistant"):
                    with st.spinner("Searching ..."):
                        turn = case.prepare(rag, question, client)
                    if client is not None:
                        try:
                            st.write_stream(case.answer(turn, client))
                        except llm.ClaudeError:
                            pass  # answer() put the message in turn["note"], shown next
                    if turn["citation_check"]:
                        st.warning(turn["citation_check"])
                    if turn["note"]:
                        st.warning(turn["note"])
                    show_passages(case, turn)
        with head:
            st.markdown("**Facts of the case**")
            st.text(case.facts)
            c1, c2 = st.columns(2)
            c1.button("Start a new case", on_click=st.session_state.pop, args=("case",))
            c2.download_button("Download study notes", case.to_markdown(), file_name="case_study_notes.md",
                               mime="text/markdown")

with quick_tab:
    q = st.text_input("Your question", placeholder="e.g. Someone stole my phone. What can they be punished with?")
    if q:
        with st.spinner("Searching ..."):
            out = rag.search(q, top_k=k, threshold=threshold)
        res = out["results"]
        if out["focus"]:
            st.info("Named in the question: " + "; ".join(out["focus"]))
        if out["added_terms"]:
            st.caption("Also searched for the legal terms: " + "; ".join(out["added_terms"]))
        st.subheader(f"{len(res)} passage(s) at relevance ≥ {threshold:.2f}")

        d = out["digest"]
        if res:
            with st.container(border=True):
                st.markdown("#### Key details")
                for label, src, s in d["points"]:  # not `case`: the study tab uses that name
                    st.markdown(f"- **{label}** ({src}): {s}")
                if d["sections"]:
                    st.markdown("- **Sections:** " + "; ".join(d["sections"]))
                if d["authorities"]:
                    st.markdown("- **Cases cited:** " + "; ".join(d["authorities"][:6]))
                st.markdown("- **Sources:** " + "; ".join(d["sources"]))

        for n, r in enumerate(res, 1):
            card(f"{n}.", r)

        if out["closest"]:
            st.subheader("Closest available passages")
            st.warning(f"These scored below the {threshold:.2f} threshold, so they may only partly answer the "
                       "question. Read them as pointers to the right section or case.")
            for n, r in enumerate(out["closest"], len(res) + 1):
                card(f"{n}.", r)
        if not res and not out["closest"]:
            st.warning("Nothing in the Indian Penal Code or the judgments here matches this question. Try describing "
                       "what happened in a few plain words, or name the offence or section.")
