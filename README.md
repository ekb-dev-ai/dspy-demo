# DSPy demo

Small standalone scripts exploring [DSPy](https://github.com/stanfordnlp/dspy): signatures, RAG with ChromaDB, optimizers, multi-step flows, and tool-calling / ReAct-style agents.

## 🎥 Demo Video

[![Watch the video](https://img.youtube.com/vi/IkhR4PSskjU/maxresdefault.jpg)](https://www.youtube.com/watch?v=IkhR4PSskjU)

## Setup

Requires Python 3.10–3.14 and [Poetry](https://python-poetry.org/).

```bash
poetry install
```

## Scripts

| File | Topic |
|------|--------|
| `deepdive_dspy.py` | Basics / signatures |
| `deepdive_rag_dspy.py` | RAG & retrieval |
| `deepdive_optimizer_dspy.py` | DSPy optimizers |
| `deepdive_multistep_dspy.py` | Multi-step pipelines |
| `deepdive_tool_call_dspy.py` | Tools / ReAct-style usage |

Run any script with:

```bash
poetry run python deepdive_dspy.py
```

Some flows need API keys or local models configured in code or environment—check the top of each script.
