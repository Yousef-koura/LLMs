# 🦜 LangChain Quick Reference

> Personal reference for LangChain + Groq projects. Copy-paste ready snippets.

---

## Setup

```bash
pip install groq langchain langchain-groq python-dotenv
```

`.env` file:
```
GROQ_API_KEY=your_key_here
LANGCHAIN_API_KEY=your_key_here   # only needed for LangSmith
```

---

## 01 — Groq Without LangChain (Raw SDK)

Direct Groq API call — no framework, full control.

```python
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

completion = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": "Your question here"}
    ],
    temperature=1,
)

print(completion.choices[0].message.content)
```

> **Roles:**
> - `system` → persona / constraints for the model
> - `user`   → the human's input / question
> - `ai`     → the model's generated response

---

## 02 — Groq With LangChain

Wraps Groq inside LangChain's unified interface.

```python
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv(override=True)

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

response = model.invoke("What is RAG?")
print(response.content)
```

---

## 03 — Messages & Output Parsing

### Typed Messages

```python
from langchain_core.messages import HumanMessage, SystemMessage

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Your question here")
]

response = model.invoke(messages)
print(response.content)
```

### StrOutputParser — extract plain text

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
text = parser.invoke(response)   # returns str instead of AIMessage object
print(text)
print(type(text))                # <class 'str'>
```

> **Runnable interface:**
> | Method    | What it does |
> |-----------|--------------|
> | `invoke`  | Single input → single output |
> | `stream`  | Returns output token by token as it generates |
> | `batch`   | List of inputs → list of outputs (parallel) |

---

## 04 — Prompt Templates

Reusable prompts with variables — swap values at runtime.

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)

prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(
        "You are a helpful {role}."
    ),
    HumanMessagePromptTemplate.from_template(
        "Answer this question about {topic}: {question}"
    )
])

# Fill variables → returns a ready-to-invoke message list
filled = prompt.invoke({
    "role": "data scientist",
    "topic": "machine learning",
    "question": "What is overfitting?"
})

response = model.invoke(filled)
print(response.content)
```

---

## 05 — Chains  (`|` operator)

Chain components together: `prompt | model | parser`

### Sequential Chain (A → B)

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

chain = prompt | model | parser

response = chain.invoke({
    "role": "data scientist",
    "topic": "machine learning",
    "question": "What is overfitting?"
})
print(response)
```

### Multi-Step Chain (pass output of chain_1 into chain_2)

```python
# Chain 1 — answer the question
chain_1 = prompt_1 | model_1 | parser

response_1 = chain_1.invoke({"team_nationality": "Egyptian", "continental": "African"})

# Chain 2 — translate chain_1 output
prompt_2 = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(
        "You are a translator. Translate text into {language}."
    ),
    HumanMessagePromptTemplate.from_template(
        "Translate this:\n\n{chain_1_output}"
    )
])

chain_2 = prompt_2 | model_2 | parser

final = chain_2.invoke({
    "language": "Arabic",
    "chain_1_output": response_1
})
print(final)
```

### Language Router Chain

Detect language first, then route to the right chain.

```python
lang_chain  = lang_template  | lang_model  | parser   # returns "en" or "ar"
en_chain    = en_template    | en_model    | parser
ar_chain    = ar_template    | ar_model    | parser

question = "Your question here"
lang = lang_chain.invoke(question)

if lang == "ar":
    print(ar_chain.invoke(question))
elif lang == "en":
    print(en_chain.invoke(question))
```

---

## 06 — LangSmith (Tracing & Monitoring)

Logs every chain run — see inputs, outputs, latency, and errors in the LangSmith dashboard.

```python
import os
from dotenv import load_dotenv

load_dotenv(override=True)

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"]    = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_PROJECT"]    = "MyProject"   # project name in dashboard

# Now run any chain — it's automatically traced
chain = prompt | model | parser
response = chain.invoke({...})
```

> No code changes needed after setup — all chains in the session are traced automatically.

---

## 07 — Coercion Functions

Wrap a regular Python function so it becomes part of a chain.

```python
# Plain Python functions
def get_nationality(country: str) -> str:
    mapping = {"Egypt": "Egyptian", "Italy": "Italian"}
    return mapping.get(country, "Unknown")

def get_cup(country: str) -> str:
    mapping = {"Egypt": "African", "Italy": "Euro"}
    return mapping.get(country, "Unknown")

# Use a dict with lambdas to coerce functions into chain input
chain = (
    {
        "team_nationality": lambda x: get_nationality(x),
        "continental":      lambda x: get_cup(x)
    }
    | prompt | model | parser
)

response = chain.invoke("Egypt")
print(response)
```

> The dict `{key: lambda}` maps a single input to multiple named variables expected by the prompt template.

---

## 08 — RunnableParallel (Parallel Chains)

Run two independent chains simultaneously, then merge their outputs.

```python
from langchain_core.runnables import RunnableParallel

chain_a = prompt_a | model_a | parser   # runs in parallel
chain_b = prompt_b | model_b | parser   # runs in parallel

# Merge step — receives {"output_a": ..., "output_b": ...}
eval_chain = (
    RunnableParallel(output_a=chain_a, output_b=chain_b)
    | eval_prompt
    | eval_model
    | parser
)

result = eval_chain.invoke({"country": "Egypt"})
print(result)
```

> Use when two tasks don't depend on each other — runs faster than sequential.

---

## 09 — RunnablePassthrough (Keep Intermediate Outputs)

Runs parallel chains and keeps all intermediate outputs accessible in the final step.

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

eval_chain = (
    RunnableParallel(output_a=chain_a, output_b=chain_b)
    | RunnablePassthrough.assign(
        evaluation=eval_prompt | eval_model | parser   # adds "evaluation" key
    )
    | (lambda inputs: (
        f"Output A:\n{inputs['output_a']}\n\n"
        f"Output B:\n{inputs['output_b']}\n\n"
        f"Evaluation:\n{inputs['evaluation']}"
    ))
)

result = eval_chain.invoke({"country": "Egypt"})
print(result)
```

> `RunnablePassthrough.assign(key=chain)` adds a new key to the existing dict without dropping the others — so you can access all previous outputs at the end.

---

## Groq Model Options

| Model string | Notes |
|---|---|
| `llama-3.3-70b-versatile` | General purpose, fast |
| `meta-llama/llama-4-scout-17b-16e-instruct` | Lightweight Meta model |
| `qwen/qwen3-32b` | Qwen 32B |
| `openai/gpt-oss-120b` | Large, via Groq routing |

---

## Full Pipeline Template

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (ChatPromptTemplate,
    SystemMessagePromptTemplate, HumanMessagePromptTemplate)
from langchain_core.output_parsers import StrOutputParser

load_dotenv(override=True)

# 1. Model
model = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

# 2. Prompt
prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("You are a {role}."),
    HumanMessagePromptTemplate.from_template("{question}")
])

# 3. Parser
parser = StrOutputParser()

# 4. Chain
chain = prompt | model | parser

# 5. Run
response = chain.invoke({"role": "helpful assistant", "question": "What is LangChain?"})
print(response)
```