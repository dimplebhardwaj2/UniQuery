# UniQuery

UniQuery builds on [Abdulrahman Riyad's university admissions chatbot](https://github.com/abdulrahman-riyad/RAG-based_Chatbot_For_Uni_Addmission).

UniQuery is a local chatbot for university admissions PDFs. It uses Streamlit, LangChain, Chroma, and two Ollama models. The bundled Harbor Vale University guide is fictional and intended for demos and evaluation.

## Run locally on Windows

From the folder containing `app.py`, use PowerShell. Python 3.11 is the intended setup.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull bge-m3
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Install Ollama for Windows and make sure it is running before pulling either model. If you are using the supplied sibling virtual environment, replace `.\.venv` with `..\venv` in the Python commands.

Upload `evaluation\sample-admissions.pdf` in the browser, or run `Copy-Item .\evaluation\sample-admissions.pdf .\input.pdf` to use the original local-file entry point. Uploads take precedence over `input.pdf`. Try **When is the last day to submit my application?** and **Does the university provide guaranteed campus housing?**

On a machine with limited free memory, the same app and evaluation can run with a smaller model pair. Set these variables in the PowerShell window you use to launch either command.

```powershell
ollama pull qwen2.5:0.5b
ollama pull all-minilm
$env:UNIQUERY_CHAT_MODEL = 'qwen2.5:0.5b'
$env:UNIQUERY_EMBEDDING_MODEL = 'all-minilm'
```

## How an answer is produced

1. **Extract and split.** pypdf extracts text by PDF page. The app keeps the filename and 1-based PDF page number, then splits page text into chunks of up to 1,200 characters with up to 300 characters of overlap.
2. **Index.** The embedding model (`bge-m3` by default) converts each chunk to an embedding, a list of numbers used to compare text by meaning. Chroma stores the embeddings and chunks in memory. Each session gets its own collection. Changing the selected documents clears the chat and builds a new index. Restarting the app requires indexing again.
3. **Retrieve.** The multi-query retriever asks the chat model (`qwen2.5:7b` by default) for five rewrites of the question, searches Chroma for each, and removes duplicate chunks. If Ollama reports an error during this search, the app retries using the original question directly.
4. **Answer.** The same language model reads the retrieved excerpts and answers the original question. With no chunks, the app returns a fixed fallback. When chunks are present but insufficient, the prompt asks the model to use the same fallback. The app shows which files and PDF pages were retrieved.

Chat messages stay visible during the current Streamlit session. Use **Clear Chat** to reset the conversation without reindexing. Questions are handled independently. Scan-only PDFs require OCR before upload. Page numbers refer to the file's page order. Retrieved sources show the pages supplied to the model. Review the excerpts before relying on an answer.

## Evaluate

Start Ollama with both models available, then run:

```powershell
.\.venv\Scripts\python.exe .\evaluate.py
Import-Csv .\evaluation\results.csv | Format-Table id,support_retrieved,original_phrase_check,updated_phrase_check
```

The 20 hand-written questions include 16 answerable cases, one of which needs both pages, and four questions the guide cannot answer. The script retrieves chunks once per question, then compares the original answer prompt with the updated answer prompt and fallback. Both use the same page-based index, retriever and model settings. The comparison measures the answer step using shared retrieval.

- **support_retrieved** checks whether every expected supporting passage appeared among the retrieved chunks with the expected filename and page. The column is blank for unanswerable questions.
- **original_phrase_check / updated_phrase_check** check for expected phrases in answerable cases, ignoring case and whitespace. The updated check uses the fixed fallback for unsupported cases. The original unsupported answers are left for manual review because the original prompt allows varied wording.
- **original_error / updated_error** record any Ollama answer error, such as a model repeating the same tokens until Ollama stops generation.
- **Manual review** means reading each answer against its reference and the retrieved text. Check that it conveys the right meaning, includes every required fact, and avoids adding unsupported claims. Phrase checks can miss correct paraphrases and accept incorrect answers that repeat the expected phrase.

Use `--output` to keep separate runs, and `--pdf` with `--questions` to evaluate another corpus. Match the expected filenames, pages and passages to the PDF. The bundled guide is short, so retrieval can return both pages easily. These checks are intended as a reproducible smoke evaluation.

### Measured runs

Each run used the same 20 questions and `all-minilm` embeddings on CPU. Both prompts shared the retrieved excerpts. The original default model pair needed more free memory than was available on this machine.

| Chat model and raw results | Support retrieved | Original phrase hits | Updated phrase hits | Updated exact fallback |
| --- | ---: | ---: | ---: | ---: |
| [Qwen2.5 0.5B](evaluation/results-qwen-0.5b.csv) | 16/16 | 13/16 | 13/16 | 1/4 |
| [SmolLM2 135M, Q4_K_M](evaluation/results-lightweight.csv) | 16/16 | 9/16 | 5/16 | 0/4 |

In the Qwen run, manual review found 14/16 correct answerable responses with each prompt. The updated answer `2` correctly answered how many references were needed, although the phrase check expected `two academic references`. The updated prompt declined the housing question. It still confused IELTS with TOEFL, interpreted the scholarship percentage as tuition, and used the admissions deadline as the visa deadline. The original prompt also gave unsupported answers on all four unanswerable questions.

SmolLM2 sometimes repeated the question and the updated prompt had fewer phrase hits. For Q06 the original answer included the expected phrase but gave an incorrect final answer. These examples show why the CSV includes the full answers for review alongside the simple checks. Retrieval reached both pages easily on this small guide.

To repeat either run, use `qwen2.5:0.5b` or `smollm2:135m-instruct-q4_K_M` for `UNIQUERY_CHAT_MODEL` and `all-minilm` for `UNIQUERY_EMBEDDING_MODEL`, then run the evaluation command above with a new output path.

## Interview demo

With the Qwen 0.5B setup, ask “When is the last day to submit my application?” and open the retrieved sources to find the sentence on PDF page 1. Then ask “Does the university provide guaranteed campus housing?” and compare the reply with the expected fallback. Explain that retrieval finds candidate evidence and generation writes the answer. The evaluation checks those steps separately because they can fail for different reasons.
