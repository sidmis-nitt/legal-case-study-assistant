# Legal Case Study Assistant (prototype)

**An assistant that helps lawyers and law students link the facts of a criminal case to the Indian Penal
Code and to Supreme Court judgments, with every point traced back to the text it came from.**

> Prototype. It works end to end, and it will keep improving: see [Roadmap](#roadmap).
> It gives legal information for study, not legal advice.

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
   each answer, so you can check each link yourself in seconds.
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

The app opens at http://localhost:8501. The search index is included in the repository, so there is nothing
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
answers with Claude** is on, the case facts, your questions and the passages found are sent to Anthropic.
That is true whichever option is used. The toggle starts **on** whenever Claude is set up. For confidential
client matters, switch it off, or check that your use is allowed.

Claude can still be wrong. Read the cited passages before relying on any answer.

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

| Threshold | Expected document in the results | Passages returned (average) | Off-topic passages returned |
|-----------|----------------------------------|-----------------------------|-----------------------------|
| 0.50      | 37 of 42                         | 5.7                         | 0                           |
| 0.80      | 37 of 42                         | 5.5                         | 0                           |
| 0.95      | 36 of 42                         | 5.2                         | 0                           |

At 0.80, the expected section came back for 25 of 26 section questions, and the exact landmark judgment for
12 of 16.

A separate check used 20 questions in everyday words, such as "My neighbour hit me with a stick, what offence
is it?". It found an expected section or case for 18 of them, and 6 off-topic questions returned nothing.

The quality of Claude's written analyses has not yet been measured with practising lawyers. That is on the
roadmap.

## Limits of this prototype

- **IPC only.** The IPC was replaced by the Bharatiya Nyaya Sanhita (BNS) for offences committed on or after
  1 July 2024. BNS sections are not included yet; Claude is told to flag such dates.
- **The IPC text is not the official text.** It is merged from two public copies. 105 sections show only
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
- Claude off by default for confidential matters.
- More law: High Court judgments, procedure (CrPC/BNSS) and evidence (Evidence Act/BSA).
- Hindi and other Indian languages.
- Measuring answer quality with practising lawyers and law students.

Feedback from lawyers and law students is very welcome. Please open an issue.

## Add your own documents

Put PDF, TXT or MD files in `data\user_docs\` and run `.venv\Scripts\python build_index.py`. This rebuilds the
whole index, which takes about 15 minutes. A scanned PDF with no text layer is skipped. This folder is
git-ignored, so your documents stay on your machine.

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
| `fetch_data.py`, `build_index.py` | Download the data and build the index |
| `config.py` | Models, thresholds and Claude settings |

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
