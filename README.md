# Langchain-101

My hands-on notes and code from learning to build AI agents with **LangChain**, **LangGraph**,
**LangSmith** and **Tavily**.

The first project is a small tool-calling agent: you ask it a question, it decides to call a
`search` tool, reads the result, and writes an answer. Every step is traced in LangSmith.

---

## What I'm learning

| | What it is | Where it shows up in this repo |
|---|---|---|
| **LangChain** | Framework for building LLM apps: chat models, tools, messages, agents | `create_agent`, `@tool`, `ChatGroq`, `HumanMessage` in `main.py` |
| **LangGraph** | Runs an agent as a graph of nodes that share state (the message list) | `create_agent` returns a compiled LangGraph graph with a `model` node and a `tools` node |
| **LangSmith** | Tracing and debugging for LLM apps: every model call, tool call, token count and timing | Turned on with `LANGSMITH_TRACING=true` in `.env`; see the trace below |
| **Tavily** | A search API built for LLM agents; returns clean results an LLM can read | Next step: replace the stub `search` tool with real Tavily web search |

---

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for you.

```bash
git clone https://github.com/ekansh-mishra-sde2/Langchain-101.git
cd Langchain-101
uv sync                  # creates .venv and installs pinned dependencies from uv.lock
cp .env.example .env     # then open .env and paste in your own keys
uv run main.py
```

Keys you need in `.env` (see [`.env.example`](.env.example) for where to get each one):

- `GROQ_API_KEY` (required): the LLM. Groq has a free tier.
- `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT` (optional): tracing.
- `TAVILY_API_KEY` (optional for now): real web search.

---

## The agent

[`main.py`](main.py) builds the agent in three parts:

```python
@tool
def search(query: str) -> str:
    """Tool that searches over internet"""
    return "Tokyo weather is sunny"          # stub for now: Tavily comes next

llm = ChatGroq(model="openai/gpt-oss-120b")  # the LLM, served by Groq

agent = create_agent(
    model=llm,
    tools=[search],
    system_prompt="Use the search tool at most once per question. ...",
    middleware=[ToolCallLimitMiddleware(tool_name="search", run_limit=2)],
)

agent.invoke({"messages": HumanMessage(content="What is the weather in Tokyo?")})
```

- `@tool` turns a normal Python function into a tool. Its name, arguments and docstring are sent
  to the LLM so it knows the tool exists and when to use it.
- `create_agent` wires the model and tools into a LangGraph graph.
- `system_prompt` and `ToolCallLimitMiddleware` keep the agent from calling the tool over and over
  (see [Why it searches only once](#why-it-searches-only-once)).

---

## How a query flows through the agent

### The graph

`create_agent` builds this loop. The agent keeps going between the two nodes until the model
answers without asking for a tool.

```mermaid
flowchart LR
    S([START]) --> M[model node<br/>ChatGroq]
    M -->|AIMessage has tool_calls| T[tools node<br/>runs search]
    T -->|ToolMessage with the result| M
    M -->|no tool_calls| E([END])
```

### One real run, step by step

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant A as Agent (LangGraph)
    participant M as Model (ChatGroq gpt-oss-120b)
    participant T as Tool (search)

    U->>A: HumanMessage "What is the weather in Tokyo?"
    A->>M: system prompt + question + search tool schema
    M-->>A: AIMessage with tool_calls search(query="Tokyo weather")
    Note over A: The reply asks for a tool, so go to the tools node
    A->>T: search("Tokyo weather")
    T-->>A: ToolMessage "Tokyo weather is sunny"
    Note over A: Append the result to the message list (the context grows)
    A->>M: system prompt + question + tool call + tool result
    M-->>A: AIMessage "Tokyo weather is sunny."
    Note over A: No tool_calls this time, so the loop ends
    A-->>U: Final answer
```

| Step | Node | What happened | Message added to state | Tokens in / out | Time |
|---|---|---|---|---|---|
| 1 | | `agent.invoke(...)` starts the run | `HumanMessage`: "What is the weather in Tokyo?" | | |
| 2 | `model` | The LLM reads the system prompt, the question and the `search` tool's schema, and decides it needs the tool. It doesn't answer yet; it returns a **tool call** | `AIMessage` with `tool_calls=[search(query="Tokyo weather")]`, `finish_reason: tool_calls` | 175 / 89 | 0.49s |
| 3 | `tools` | LangGraph runs the Python function `search("Tokyo weather")` | `ToolMessage`: "Tokyo weather is sunny", linked to the request by `tool_call_id` | | 0.00s |
| 4 | `model` | The LLM is called again with **the whole message list**, now including the tool result, and writes the answer | `AIMessage`: "Tokyo weather is sunny.", `finish_reason: stop` | 204 / 45 | 0.50s |
| 5 | | No `tool_calls` in the last message, so the graph ends | | | **1.01s total** |

### How the context gets built

- **The LLM has no memory between calls.** On step 4 it only knows about the search result
  because LangGraph sends it the full message list again: question, its own tool call, and the
  tool's answer.
- You can see the context grow in the token counts. Input tokens went from **175 to 204**. The
  extra 29 tokens are the tool call and the `ToolMessage` that were added in steps 2 and 3.
- `tool_call_id` (`fc_056d042f-...`) pairs each `ToolMessage` with the tool call that asked for it,
  so the model knows which result answers which request.
- The model decides whether to call a tool, not your code. Your code only runs the tool when the
  model asks. The model's own reasoning on step 2 was:
  > We need to use the search tool at most once. ... So we must search for current weather in Tokyo.

  On step 4 it was:
  > The search result says: "Tokyo weather is sunny". So answer that.
- The tool took **0.00s** because it's a stub that returns a fixed string. It doesn't touch the
  internet yet. A real web search takes hundreds of milliseconds.

---

## The trace in LangSmith

The same run in LangSmith. The tree on the left is the graph: `model` → `tools` → `search` →
`model`. The right panel is the second model call, showing the full context it received (system
prompt, user question, the AI's tool call, the `search` result) and the final output.

![LangSmith trace of one agent run](docs/images/langsmith-trace.webp)

---

## Final response

The answer the agent returned:

> **Tokyo weather is sunny.**

`agent.invoke` returns the whole message list, not only the answer. To print just the answer:

```python
print(result["messages"][-1].content)
```

<details>
<summary>Full raw output of <code>print(result)</code></summary>

```python
{'messages': [HumanMessage(content='What is the weather in Tokyo?', additional_kwargs={}, response_metadata={}, id='lc_26e97e89-fe22-47b4-856a-558ecf211cb6'), AIMessage(content='', additional_kwargs={'reasoning_content': 'The user asks: "What is the weather in Tokyo?" We need to use the search tool at most once. We need to answer using only what the search returns; do not add details it did not give. So we must search for current weather in Tokyo. Use search query: "Tokyo weather".', 'tool_calls': [{'id': 'fc_056d042f-2103-4282-9eac-5d7c6342c7af', 'function': {'arguments': '{"query":"Tokyo weather"}', 'name': 'search'}, 'type': 'function'}]}, response_metadata={'token_usage': {'completion_tokens': 89, 'prompt_tokens': 175, 'total_tokens': 264, 'completion_time': 0.184211451, 'completion_tokens_details': {'reasoning_tokens': 62}, 'prompt_time': 0.006630681, 'prompt_tokens_details': None, 'queue_time': 0.156322827, 'total_time': 0.190842132}, 'model_name': 'openai/gpt-oss-120b', 'system_fingerprint': 'fp_c15aa9c1b7', 'service_tier': 'on_demand', 'finish_reason': 'tool_calls', 'logprobs': None, 'model_provider': 'groq'}, id='lc_run--01a2644c-b079-759e-8409-101acc94d5af-0', tool_calls=[{'name': 'search', 'args': {'query': 'Tokyo weather'}, 'id': 'fc_056d042f-2103-4282-9eac-5d7c6342c7af', 'type': 'tool_call'}], invalid_tool_calls=[], usage_metadata={'input_tokens': 175, 'output_tokens': 89, 'total_tokens': 264, 'output_token_details': {'reasoning': 62}}), ToolMessage(content='Tokyo weather is sunny', name='search', id='lc_f742981a-aa1b-41f2-8db9-bf8a84675b4c', tool_call_id='fc_056d042f-2103-4282-9eac-5d7c6342c7af'), AIMessage(content='Tokyo weather is sunny.', additional_kwargs={'reasoning_content': 'We need to answer using only what the search returns, no extra details. The search result says: "Tokyo weather is sunny". So answer that.'}, response_metadata={'token_usage': {'completion_tokens': 45, 'prompt_tokens': 204, 'total_tokens': 249, 'completion_time': 0.093732498, 'completion_tokens_details': {'reasoning_tokens': 31}, 'prompt_time': 0.008039164, 'prompt_tokens_details': None, 'queue_time': 0.28549309, 'total_time': 0.101771662}, 'model_name': 'openai/gpt-oss-120b', 'system_fingerprint': 'fp_96d96a151c', 'service_tier': 'on_demand', 'finish_reason': 'stop', 'logprobs': None, 'model_provider': 'groq'}, id='lc_run--01a2644c-b265-7631-ae06-f302ab1e3800-0', tool_calls=[], invalid_tool_calls=[], usage_metadata={'input_tokens': 204, 'output_tokens': 45, 'total_tokens': 249, 'output_token_details': {'reasoning': 31}})]}
```

</details>

---

## Why it searches only once

The first version of this agent called `search` **14 times** for one question. The stub always
returns the same short sentence, so the model kept rewording its query hoping for more detail
(temperature, humidity...). When it finally gave up, it made up details the tool never gave it.

Two fixes, one soft and one hard:

1. **`system_prompt`**: tells the model to search at most once and answer only from what the
   search returns. This alone brought it down to one call, and stopped it inventing details.
2. **`ToolCallLimitMiddleware(tool_name="search", run_limit=2)`**: a hard cap enforced in code.
   If the model ignores the prompt, a third call is blocked and the model gets
   *"Tool call limit exceeded. Do not call 'search' again."* and has to answer with what it has.

Lesson: prompts guide the model, code enforces the rule. Use both.

---

## Roadmap

- [x] Tool-calling agent with `create_agent`
- [x] Groq as the LLM provider (free tier)
- [x] Tracing every run in LangSmith
- [x] Limiting tool calls with a system prompt and middleware
- [ ] Replace the stub with real web search via Tavily (`langchain-tavily` is already installed)
- [ ] Build a custom LangGraph graph by hand instead of `create_agent`

---

## Project structure

```
.
├── main.py                       # the agent
├── .env.example                  # template for your API keys (copy to .env)
├── pyproject.toml                # dependencies
├── uv.lock                       # exact pinned versions (commit this)
├── .python-version               # Python 3.12
├── docs/images/langsmith-trace.webp
└── src/langchain_course/         # package skeleton from `uv init`
```

---

## Credits

Started from [emarco177/langchain-course](https://github.com/emarco177/langchain-course), the
companion repo for Eden Marco's LangChain course on Udemy.
