# Legal Case Study Assistant (prototype)

**An assistant that helps lawyers and law students link the facts of a criminal case to the Indian Penal
Code and to Supreme Court judgments, with every point traced back to the text it came from.**

> Prototype. It works end to end, and it will keep improving: see [Roadmap](#roadmap).
> It gives legal information for study, not legal advice.

## What's new in v2

v2 is about trust: your documents stay private, are never passed off as law, and Claude's citations are checked.

- **Your documents stay on your computer.** They get their own index, `index_user/`, which git ignores.
  `python build_index.py --user` updates it without the 15-minute full rebuild. The tracked `index/` holds only
  the IPC and the judgments.
- **Your documents are never shown or sent as law.** Everywhere they appear (search results, Key details,
  study notes and what Claude receives) they are labelled "Your document (not legal authority)". No holding,
  section or cited case is pulled out of them, and their text is fenced off so it cannot pose as instructions.
- **Citation check.** Every `[P#]` in Claude's answer is checked against the passages Claude was actually
  given. A citation to anything else, or an answer that cites nothing, gets a warning on screen and in your
  study notes. See [Citation check](#citation-check).
- **Claude starts off.** Nothing about your case leaves your computer until you switch on "Write answers with
  Claude".
- **Localhost only.** However you start the app (`python app.py` or `streamlit run app.py`, from any folder),
  other devices on your network cannot open it.
- **Honest numbers.** The results table now matches `calibration.log` exactly, with a new column showing how
  many returned passages come from the expected document. `calibrate.py` never reads your documents.
- **Clear errors.** A damaged index of your documents shows a message telling you to rebuild it, instead of
  a blank page.
- **Tests.** `python evals/run_evals.py` runs 19 checks (correctness, edge cases, end to end), most of them
  driving the real app, with no real Claude calls. See [Tests](#tests).

### Upgrading from v1

In v1, a full `python build_index.py` copied your own documents into `index/`, the folder git tracks. If you
ran it with files in `data/user_docs/`:

1. Check: `git status index` lists changed files if your `index/` differs from the published one.
2. Restore the published index: `git checkout -- index`
3. Index your documents again, in their own folder: `python build_index.py --user`

If you committed `index/` while it held your documents, they are in your git history. Do not push that
history; remove them from it first (for example with `git filter-repo`).

## The problem: building a case is still manual linking work

When a lawyer takes up a criminal matter, much of the early work is connecting things by observation and
reading:

- Which **offences** do these facts point to? Which sections of the Code apply?
- What are the **ingredients** of each offence, and which facts meet each one or fall short?
- Which **exceptions or defences** could apply: private defence, grave and sudden provocation, sudden fight?
- Which **judgments** have dealt with facts like these, and what did they hold?
- Which **facts or evidence are still missing** that would change the answer?

The answers sit across hundreds of sections and thousands of pages of judgments. Making those links by hand
is slow, depends on memory, and makes it easy to miss a section, an exception or a precedent.

## What this tool does

It works as an assistant for that linking step. You describe the case in plain English, and it:

1. **Finds the law that matters.** It searches all 575 sections of the IPC and 383 Supreme Court criminal
   judgments on your own computer.
2. **Links facts to law.** With Claude switched on, it writes a structured analysis covering the offences to
   consider, the ingredients of each offence and how your facts meet or miss them, possible defences and
   exceptions, relevant judgments, and what to find out next.
3. **Shows its sources.** Every point cites a numbered passage (`[P3]`), and the passages are listed under
   each answer, so you can check each link yourself in seconds. If an answer cites a passage Claude was never
   given, or cites none at all, a warning appears under it (see [Citation check](#citation-check)).
4. **Lets you keep digging.** You can ask follow-up questions ("Can the accused claim private defence?",
   "What if the victim had no weapon?"). It remembers the case and the conversation.
5. **Keeps your notes.** One click downloads the facts, every question and answer, and the passages as a
   Markdown file.

The lawyer stays in charge. The tool does the searching and the first draft of the linking, and you verify
it against the cited text.

```mermaid
flowchart LR
    A[Facts of the case] --> B[Claude plans 1-4 searches]
    B --> C[Local search: IPC sections + Supreme Court judgments]
    C --> D[Numbered passages P1, P2, ...]
    D --> E[Claude links facts to sections, ingredients, defences, precedents]
    E --> F[Answer citing P1, P2 ... + the passages to verify]
    F --> G[Follow-up questions / download study notes]
```

### Example

Facts you might type:

> On 12 March 2023, during a quarrel over a land boundary, Ramesh picked up an iron rod and struck his
> neighbour Suresh on the head. Suresh died in hospital two days later. Ramesh says Suresh attacked him first
> with a stick.

Clicking **Analyse this case** searches for things like culpable homicide, the sudden-fight exception and
the right of private defence. It then shows an analysis that walks through murder and culpable homicide
(Sections 299-304), the ingredients of each, the private-defence sections, the judgments found, and the facts
still needed: who struck first, how many blows, and any injuries on Ramesh. Every point cites the passage it
rests on.

## Two ways to use it

The web app (`app.py`) has two tabs:

- **Study a case**: the assistant described above.
- **Quick search**: ask about an offence, a section or a case, and get the most relevant passages with their
  key details (punishment and definition for a section; holding, issue, test and outcome for a judgment). It
  needs no Claude at all.

There is also a command-line search: `search.py "What is the punishment for murder?"`.

## Quick start

Tested on Windows 11 with Python 3.13. Other platforms have not been tested.

```bat
git clone https://github.com/sidmis-nitt/legal-case-study-assistant.git
cd legal-case-study-assistant
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

The app opens at http://localhost:8501. It listens on this computer only (localhost), so other devices on
your network cannot open it. `python app.py` sets this itself, and `.streamlit/config.toml` sets it for
`streamlit run app.py` from any folder (Streamlit reads the `.streamlit/config.toml` next to `app.py`).
Usage statistics are not sent to Streamlit.

The search index is included in the repository, so there is nothing
to build. On the first run, two models download from Hugging Face; after that, search works offline.
Starting takes about 10 to 30 seconds, and each search takes 1 to 2 seconds on a 4-core laptop CPU.

Without Claude, Study a case still shows the passages found for each question, but writes no analysis.

## Turning Claude on

The analysis and follow-up answers come from Claude. There are two ways to connect it. The sidebar shows
which one is answering ("Claude API" or "your Claude Code login").

**Option 1: the Claude API.** Run `ant auth login` in a terminal (the Anthropic CLI), or set the
`ANTHROPIC_API_KEY` environment variable, then restart the app. It uses Claude Opus 5.5
(`claude-opus-5-5`), set in `config.py`. API usage is billed by Anthropic: see
[Anthropic's pricing](https://www.anthropic.com/pricing). Each question makes two calls, one to plan the
searches and one to answer.

**Option 2: your Claude Code login.** If Claude Code is installed and logged in on your machine (run
`claude`, then `/login`), the app can use it instead of an API key.
- Answers count against your Claude Code plan's usage limits.
- It uses Claude Code's default model.
- If an API key is also set up, the API wins.
- The app runs Claude Code from the temp folder with no tools and without your settings or CLAUDE.md files.
- Use this for yourself on your own machine. Don't share an app that runs on your login with other people.
- To point at another copy of Claude Code, set `CLAUDE_CLI` to its path. An empty `CLAUDE_CLI` turns this
  option off.

**Privacy: what leaves your computer.** The search always runs locally. When the sidebar toggle **Write
answers with Claude** is on, the case facts, your questions and the passages found (including passages
from your own documents) are sent to Anthropic. That is true whichever option is used. The toggle starts
**off**, even when Claude is set up: nothing is sent until you switch it on. For confidential client matters,
leave it off, or check that your use is allowed.

Claude can still be wrong. Read the cited passages before relying on any answer.

### Citation check

After each answer, the app checks the passage numbers it cites (`[P3]`, `[P3, P5]`, `[P3-P5]`) against the
passages Claude was actually given: this question's passages, plus those of earlier questions Claude
answered. If something is off, a warning appears under the answer, also when the conversation is shown again,
and in the downloaded study notes:

- "Cites P99, which was not among the passages Claude was given." (a number Claude never saw)
- "This answer cites no passages." (passages were found, but the answer cites none of them)

The check only catches citations to passages that were not supplied. It does not check that a cited passage
actually supports the sentence citing it: read the passage for that.

Passages are sent to Claude as clearly marked material to analyse, labelled with their type (IPC section,
Supreme Court judgment, or your own document), and Claude is told that only IPC sections and Supreme Court
judgments are legal authority.

## How the search decides what to show

1. It finds 60 candidate passages by meaning (embeddings, `BAAI/bge-small-en-v1.5`) and 60 by keywords
   (BM25), and keeps the best 30. It adds the 10 closest IPC sections and any section or case the question
   names ("Section 304B", "u/s 302", "In Arnesh Kumar, ...").
2. A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads the question with each candidate and gives
   it a relevance score from 0 to 1.
3. It shows passages scoring 0.80 or more: at most 6, and at most 3 from one document unless the question
   names it. Named documents come first, then up to 2 sections of the Code, then the rest.
4. If fewer than 5 passages reach 0.80, it also shows the closest passages scoring at least 0.05, labelled as
   below the threshold. Off-topic questions never scored above 0.001, so they get nothing.

Everyday words are translated into the Code's terms before searching ("stole" -> theft,
"self-defence" -> right of private defence), and the page shows which terms were added (`PLAIN_TERMS` in
`rag.py`).

In Study a case, passages are numbered P1, P2, ... once per case, so a passage found again keeps its number.
Up to 12 are kept per question.

## Measured search quality

`calibrate.py` asks 42 questions whose correct document is known (26 about a section, 16 about a landmark
judgment) and 5 off-topic questions. The full output is in `calibration.log`.

| Threshold | Expected document in the results (`hit@6`) | Returned passages from the expected document (`from-gold`) | Passages returned, average (`avg_n`) | Questions with nothing returned (`empty`) | Passages returned per off-topic question, average (`neg_fp`) |
|-----------|----------------|-----|-----|---|------|
| 0.50      | 88% (37 of 42) | 26% | 5.8 | 0 | 0.00 |
| 0.80      | 88% (37 of 42) | 30% | 5.5 | 0 | 0.00 |
| 0.95      | 83% (35 of 42) | 28% | 5.1 | 1 | 0.00 |

The log prints percentages; the counts in brackets are those percentages of the 42 questions. At 0.80 (the
default), the expected section came back for 25 of 26 section questions, and the exact landmark judgment for
12 of 16.

**What "from the expected document" means.** Of the passages a question gets back, it is the share that come
from the one document the test expects. At 0.80 only 30% do; the other 70% come from other sections and
judgments. Some of those are relevant too (another judgment on the same point, the punishment section next to
a definition), so this is a lower bound on precision, but nobody has checked them by hand, and some are not
relevant. The threshold does little to filter them: the reranker gives passages from other documents a median
score of 0.859, above the 0.80 threshold (passages from the expected document: median 0.946). That is why
raising the threshold from 0.50 to 0.95 only cuts the average from 5.8 to 5.1 passages. Treat the passages as
candidates to read, not as a list of what applies.

A separate check used 20 questions in everyday words, such as "My neighbour hit me with a stick, what offence
is it?". It found an expected section or case for 18 of them, and 6 off-topic questions returned nothing.
That run was not saved (no question list or log was kept), so these numbers cannot be re-checked.

The quality of Claude's written analyses has not yet been measured with practising lawyers. That is on the
roadmap.

## Limits of this prototype

- **IPC only.** The IPC was replaced by the Bharatiya Nyaya Sanhita (BNS) for offences committed on or after
  1 July 2024. BNS sections are not included yet; Claude is told to flag such dates.
- **The IPC text is not the official text.** It is merged from two public copies. 106 sections show only
  their main sentence, and later amendments can be missing: for example, the seventh clause of Section 100,
  added in 2013. Check indiacode.nic.in before relying on a section.
- **Not every landmark case is here.** 383 judgments were selected from a public dataset. *Bachan Singh*
  (1980), *Tukaram*, *Sushil Kumar Sharma*, *Kans Raj*, *Anda* and *Rajwant Singh* were not in it. Very long
  judgments (for example *Navtej Johar*) were left out to keep the index small.
- **Judgment details are extracted automatically.** The "outcome recorded" label comes from the dataset and
  has not been verified. The text came from PDFs, so stray page numbers appear in places.
- **English only.** A question in Hindi returns nothing.
- **Weaker without Claude.** With Claude off, the first analysis searches only the first 60 words of the
  facts, and follow-up questions are searched as typed, without the facts.
- **Nothing is saved when you close the page.** Download the study notes to keep them.

## Roadmap

This is an early prototype. Planned next steps:

- Bharatiya Nyaya Sanhita sections next to the IPC, with a section-to-section mapping.
- Upload case papers (FIR, charge sheet, statements) instead of typing the facts.
- Save and reopen cases. Add a checklist view linking each ingredient to the facts that prove it.
- Better results without Claude, by using the case facts in every search.
- More law: High Court judgments, procedure (CrPC/BNSS) and evidence (Evidence Act/BSA).
- Hindi and other Indian languages.
- Measuring answer quality with practising lawyers and law students.

Feedback from lawyers and law students is very welcome. Please open an issue.

## Add your own documents

Put PDF, TXT or MD files in `data\user_docs\` and run:

```bat
.venv\Scripts\python build_index.py --user
```

This builds a separate index of your documents in `index_user\` (well under a minute for a few files) and leaves the main
index (`index\`, the IPC and the judgments) alone. Restart the app to search them. The sidebar shows how many
of your documents are indexed. A plain `build_index.py` rebuilds both indexes (about 15 minutes). A scanned PDF
with no text layer is skipped. If `data\user_docs\` has no readable documents, `index_user\` is removed.

Your documents never go into `index\`, which is tracked by git. `data\user_docs\` and `index_user\` are
git-ignored, so your documents and their text stay on your machine (unless Claude is on: then passages from
them that a question finds are sent to Anthropic like any other passage).

Passages from your documents are labelled `Your document (not legal authority) · your_file.pdf` in the app
and in the study notes, and Claude is told to treat them as evidence or your own material, never as law.

## Tests

```bat
.venv\Scripts\python test_legal_parse.py    :: parsing and selection rules
.venv\Scripts\python test_llm.py            :: Claude calls, against a local fake server and a fake Claude Code
.venv\Scripts\python test_study.py          :: the case-study session
.venv\Scripts\python evals\run_evals.py     :: the whole app, driven headlessly (no real Claude calls)
.venv\Scripts\python calibrate.py           :: the search-quality test above
```

Set `EVAL_LIVE=1` before `evals\run_evals.py` to add one real Claude Code call.

## Rebuild the data from scratch

The repository includes the IPC data and the built index. To rebuild them:

```bat
.venv\Scripts\python fetch_data.py          :: IPC text + judgments (581 MB download, about 3 minutes)
.venv\Scripts\python build_index.py         :: about 15 minutes
```

To include more judgments: `fetch_data.py --words 2500000` (the total size of the judgments), then build the
index again.

`us_version\` holds an earlier version of the search for US case law. Its data is not included; run
`us_version\fetch_data.py` and `us_version\build_index.py` to build it.

## Project layout

| File | What it does |
|---|---|
| `app.py` | The web app: the Study a case and Quick search tabs |
| `study.py` | A case session: searches, passage numbering, conversation, study notes |
| `llm.py` | Claude calls, through the Claude API or the Claude Code CLI |
| `rag.py` | The search engine: hybrid recall, reranking, selection, key details |
| `legal_parse.py` | Finds sections, citations, holdings and punishments in text |
| `search.py` | Command-line search |
| `fetch_data.py`, `build_index.py` | Download the data and build the indexes (`--user`: only your documents) |
| `config.py` | Models, thresholds and Claude settings |
| `.streamlit/config.toml` | Keeps the app on localhost and turns off Streamlit's usage statistics |
| `index/`, `index_user/` | The search index of the IPC and judgments (tracked), and of your documents (git-ignored) |

## Data sources and licenses

The **code** is under the MIT License (see `LICENSE`). The **data** keeps its own terms:

- IPC text: [civictech-India/Indian-Law-Penal-Code-Json](https://github.com/civictech-India/Indian-Law-Penal-Code-Json)
  and [Rish871/ipc_sections_db](https://huggingface.co/datasets/Rish871/ipc_sections_db).
- Supreme Court judgments: [sinhal/Indian_Supreme_Court_Judgments](https://huggingface.co/datasets/sinhal/Indian_Supreme_Court_Judgments),
  tagged `openrail` on Hugging Face. Its card says the judgments come from the Supreme Court of India's
  website. This repository includes a 383-judgment subset of it, in `data/raw/judgments.jsonl` and `index/`.

## Disclaimer

This tool gives legal information to help you study a case. It is not legal advice and does not replace a
lawyer's judgment. Search results and Claude's answers can be incomplete or wrong. Always check the cited
passages and the official text of the law.
