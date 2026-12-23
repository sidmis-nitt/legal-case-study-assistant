# Legal research RAG (runs locally)

Ask a legal question and get the most relevant passages from 715 heavily cited US decisions:
452 from the US Supreme Court and 263 from 13 federal appeals courts, dated 1816 to 2019.

Every passage shows its case, citation, court and year, whether it comes from the majority, a
concurrence or a dissent, and the key details found in it: holding, issue, legal test, outcome,
statutes and cited cases.

Everything runs on this machine. Once the two models are downloaded, it works without an
internet connection.

## Use it

    cd d:\interface\legal_rag
    .venv\Scripts\python search.py "What standard of review applies to excluding expert testimony?"
    .venv\Scripts\python search.py                    # keeps asking for questions
    .venv\Scripts\python app.py                     # web page at http://localhost:8501

Starting takes about 20 seconds. Each search then takes 2 to 5 seconds on a 4-core laptop CPU.
Naming a case in the question ("In Harlow v. Fitzgerald, ...") focuses the search on that case.

## How it decides what to show

1. It finds 60 candidate passages by meaning (embeddings) and 60 by keywords (BM25), and merges them.
2. A second model (a cross-encoder) reads the question together with each of the best 30
   candidates and gives each a relevance score from 0 to 1.
3. It shows only passages that score 0.80 or more: at most 6, and at most 3 from one case
   unless the question names that case.

The 0.80 threshold sits on that second score, not on embedding similarity. In the test below,
passages from the correct case had a median embedding similarity of only 0.74, and just 9% of
them reached 0.80.

## Measured results

`calibrate.py` asks 24 questions with a known correct case and 4 off-topic questions.
The full output is in `calibration.log`.

| Threshold | Correct case in the results | Passages returned (average) | Off-topic passages returned |
|-----------|-----------------------------|-----------------------------|-----------------------------|
| 0.50      | 23 of 24                    | 5.0                         | 0                           |
| 0.80      | 23 of 24                    | 4.4                         | 0                           |
| 0.95      | 23 of 24                    | 3.7                         | 0                           |

At 0.80 no real question came back empty. To get closer to 6 passages every time, lower the
threshold: `--threshold 0.5` on the command line, or the slider in the web page.

## Add your own documents

Put PDF, TXT or MD files in `data\user_docs\` and run `.venv\Scripts\python build_index.py`.
This rebuilds the whole index, which took 74 minutes on this laptop. Loading PDFs has not been
tested yet.

## Rebuild from nothing

    python -m venv .venv
    .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python fetch_data.py          # downloads the cases (49 MB)
    .venv\Scripts\python build_index.py         # about 75 minutes
    .venv\Scripts\python test_legal_parse.py    # self-check of the parsing rules
    .venv\Scripts\python calibrate.py           # the threshold test above

## Limits

- US federal case law only, and not every famous case. *Miranda v. Arizona*, *Terry v. Ohio*,
  *Daubert* and *Strickland v. Washington* are missing, because the public data source
  (harvard-lil/cold-cases on Hugging Face) only lets you search part of its collection.
- The source text was scanned from print, so some passages contain scanning errors
  ("diseretion" for "discretion").
- The key details are found by pattern matching. They point to sentences worth reading; they are
  not legal analysis, and they can miss a holding that is phrased unusually.
- It retrieves passages. It does not write an answer.
