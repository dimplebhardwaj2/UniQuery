# UniQuery

Ask questions about university admissions PDFs and see the pages retrieved for each answer. UniQuery runs locally with Streamlit and Ollama.

## Try it

Upload the [sample admissions guide](evaluation/sample-admissions.pdf), or select multiple text-based PDFs in the uploader.

| Ask | What to look for |
| --- | --- |
| When is the last day to submit my application? | **30 April 2027.** Open **Retrieved sources** to find the guide's filename and PDF page 1. |
| Does the university provide guaranteed campus housing? | The guide leaves this unanswered. The expected reply is “I couldn't find this information in the uploaded documents.” |

The sample guide describes a fictional university.

## How it works

1. **Read and split.** pypdf extracts text by page and splits it into overlapping chunks. Each chunk keeps its filename and page number.
2. **Index and retrieve.** Ollama embeds the chunks, and Chroma stores them in memory. LangChain searches with several rewrites of the question. If that search fails with an Ollama error, UniQuery retries with the original question.
3. **Answer.** The chat model receives the retrieved excerpts and the question. UniQuery displays the retrieved pages so you can check what the model saw.

Chat history stays visible during the session. Each question is processed independently. Changing PDFs rebuilds the index and clears the chat. Scan-only PDFs require OCR.

## Evaluation

The [20-question test set](evaluation/questions.json) has 16 answerable questions and four questions the guide leaves unanswered. Each prompt sees the same retrieved excerpts. The script checks for expected supporting passages and answer phrases, and saves the full responses for manual review.

| Local model | Expected evidence found | Answer phrase hits, original → updated | Exact fallback, updated |
| --- | ---: | ---: | ---: |
| [Qwen2.5 0.5B](evaluation/results-qwen-0.5b.csv) | 16/16 | 13/16 → 13/16 | 1/4 |
| [SmolLM2 135M](evaluation/results-lightweight.csv) | 16/16 | 9/16 → 5/16 | 0/4 |

Manual review gave Qwen **14/16 correct answers with either prompt**. For example, it correctly answered `2` to the question about academic references, while the phrase check expected `two academic references`. Retrieval found the evidence on this two-page guide, but the model still confused IELTS with TOEFL. Declining unsupported questions remains the main gap. Both runs used `all-minilm` embeddings.

## Run locally

Install Python 3.11 and start Ollama for Windows. From the repository folder, run these PowerShell commands to use the same lightweight model pair as the Qwen evaluation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

ollama pull qwen2.5:0.5b
ollama pull all-minilm
$env:UNIQUERY_CHAT_MODEL = 'qwen2.5:0.5b'
$env:UNIQUERY_EMBEDDING_MODEL = 'all-minilm'

.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL shown by Streamlit and upload a PDF. You can also place a file named `input.pdf` next to `app.py`. The app defaults to `qwen2.5:7b` and `bge-m3` when the model variables are unset.

To rerun the evaluation, use a second PowerShell window with the same two model variables set.

```powershell
.\.venv\Scripts\python.exe .\evaluate.py --output .\evaluation\results.csv
```

Use `--pdf` and `--questions` to evaluate another guide and question set.

## Credits

Based on [Abdulrahman Riyad's university admissions chatbot](https://github.com/abdulrahman-riyad/RAG-based_Chatbot_For_Uni_Addmission).
