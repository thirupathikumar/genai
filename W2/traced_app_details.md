# LangChain + OpenAI with Automatic LangSmith Tracing

## Part 1: Summary of `traced_app.py`

`traced_app.py` is a self-contained Python application that demonstrates how to integrate **LangChain** (`ChatOpenAI`) with **OpenAI** and automatically trace every LLM execution in **LangSmith**—using only environment variables for tracing configuration.

### Key Highlights
* **Single-File Design:** All application logic, validation, and error handling live inside `W2/traced_app.py`.
* **Zero Manual Tracing Code:** No LangSmith SDK imports, decorators, or custom callbacks are used. Tracing is controlled exclusively through the `.env` file.
* **No Direct OpenAI SDK Usage:** Uses `ChatOpenAI` from `langchain_openai` rather than calling the OpenAI SDK directly.
* **Environment Validation & Security:** Loads credentials from the project root `.env` file using `python-dotenv`, verifies required variables (`OPENAI_API_KEY`, `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT`), and masks any sensitive keys inside error messages.
* **Model Configuration:** Uses OpenAI's `gpt-5.4-mini` model with `temperature=0.3`, `max_tokens=512`, `timeout=30`, and `max_retries=2`.
* **Three Independent Prompt Executions:** Sends three sequential prompts spanning different categories so each `llm.invoke()` call produces its own top-level traceable run in LangSmith:
  1. **General Knowledge:** *Explain how Python virtual environments work.*
  2. **Technical:** *Explain the difference between LangChain and LangGraph.*
  3. **Practical:** *Give five best practices for building production-ready AI agents.*
* **Error Handling:** Catches and reports missing `.env` files, missing/empty environment variables, `LANGSMITH_TRACING` misconfigurations, OpenAI API errors, and `LangChainException` errors without exposing API keys.

### Required `.env` Configuration (AWS US Region)
Place the `.env` file in the root `genai/` folder:

```env
OPENAI_API_KEY=your_openai_api_key
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=My_LangChain_Tracing_Project
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
```

### Folder Structure
```text
genai/
├── .env
├── W2/
│   └── traced_app.py
└── venv/
```

### Running the Application (Windows Command Prompt)
```cmd
cd D:\Thiruppathi\MP_TT\MM_AAIT\genai
python W2\traced_app.py
```

---

## Part 2: How LangChain Connects to LangSmith & Passes Trace Data

Even though `traced_app.py` never imports `langsmith`, LangChain connects to LangSmith automatically through its **built-in callback system** and the `langsmith` SDK installed as a transitive dependency of `langchain-core`.

Here is the exact sequence from `llm.invoke(prompt_text)` to a run appearing in your AWS US LangSmith dashboard:

### 1. Environment Variable Detection
When `load_dotenv()` loads your `.env` file into `os.environ`, LangChain's runtime inspects those variables automatically whenever a Runnable (like `ChatOpenAI`) is invoked:
* **`LANGSMITH_TRACING=true`** — tells LangChain to attach its internal `LangChainTracer` callback automatically.
* **`LANGSMITH_API_KEY`** — provides the credential sent in the HTTP `x-api-key` request header.
* **`LANGSMITH_ENDPOINT`** — tells the SDK where to send requests (defaults to `https://api.smith.langchain.com` for GCP US, or `https://aws.api.smith.langchain.com` for your AWS US account).
* **`LANGSMITH_PROJECT`** — tells LangSmith which project (`My_LangChain_Tracing_Project`) should receive the runs.

### 2. Capturing Events via Callbacks
Every LangChain component (`ChatOpenAI`, prompts, chains, tools) emits lifecycle events internally—not from OpenAI, but from LangChain's own callback system. When `llm.invoke(prompt_text)` runs, the tracer captures:
* **Run Start:** Creates a run record with a unique `id`, `trace_id`, `dotted_order` (for ordering/nesting child runs), start timestamp, model metadata, and the serialized input prompt.
* **Run End (or Error):** Records the output message, end timestamp (used to calculate latency), token usage metadata, and any exception details.

### 3. Background Batching & Multipart HTTP Upload
To avoid slowing down your Python script, LangChain runs the tracing callback on a **background thread** by default (you can force synchronous sending by setting `LANGCHAIN_CALLBACKS_BACKGROUND=false`). The LangSmith SDK then:
1. Buffers the start and end events into a batch queue.
2. Compresses and serializes the run metadata, inputs, outputs, and events as separate parts.
3. Sends an HTTPS `POST` request to `<LANGSMITH_ENDPOINT>/runs/multipart` with your API key in the `x-api-key` header.

For your `traced_app.py` script, that URL is `https://aws.api.smith.langchain.com/runs/multipart`—which is why your earlier run showed `POST https://api.smith.langchain.com/runs/multipart` returning `403 Forbidden` before you added `LANGSMITH_ENDPOINT`.

### 4. Storage & Rendering in LangSmith
Once the AWS US LangSmith API validates your `x-api-key` header and ingests the multipart payload, it stores the run under `My_LangChain_Tracing_Project` and reconstructs any parent/child hierarchy using `trace_id`, `parent_run_id`, and `dotted_order`. Because your script calls `llm.invoke()` three times at the top level with no outer chain, LangSmith displays three separate `ChatOpenAI` root runs.

### 5. Where to Inspect Trace Details in LangSmith
Open [https://aws.smith.langchain.com/](https://aws.smith.langchain.com/), navigate to **`My_LangChain_Tracing_Project`**, and click any `ChatOpenAI` run:

| Detail | Location in LangSmith UI |
| :--- | :--- |
| **Exact prompt sent** | **Run** tab → **Input** pane |
| **Exact response received** | **Run** tab → **Output** pane |
| **Execution latency** | Top header/metadata strip & **Latency** column |
| **Input / Output token counts** | Hover over the **Tokens** badge in the top header or check the **Metadata** tab |
| **Total token count** | Headline number in the **Tokens** badge & **Total Tokens** column |