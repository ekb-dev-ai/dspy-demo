# Define tools as plain Python functions
import dspy

from deepdive_rag_dspy import retrieve
import dspy
import json
from typing import Optional

# Configure the language model
lm = dspy.LM(
    model="ollama/gemma3:27b",
    api_base="http://localhost:11434",
    api_key="ollama",
    max_tokens=2000,
)

dspy.configure(lm=lm)

print("DSPy configured. LM ready.")

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    try:
        # Restrict to safe operations
        allowed = set('0123456789+-*/()., ')
        if all(c in allowed for c in expression):
            result = eval(expression)
            return str(result)
        return "Error: unsafe expression"
    except Exception as e:
        return f"Error: {str(e)}"


def python_docs_search(query: str) -> str:
    """Search our Python knowledge base."""
    results = retrieve(query, n_results=2)
    if results:
        return " | ".join(results)
    return "No relevant documentation found."


def check_code_syntax(code: str) -> str:
    """Check if Python code has syntax errors."""
    import ast
    try:
        ast.parse(code)
        return "Syntax OK"
    except SyntaxError as e:
        return f"Syntax error at line {e.lineno}: {e.msg}"


# Define the agent signature
class PythonHelperSignature(dspy.Signature):
    """Help answer Python programming questions.
    Use tools when you need to calculate, look up documentation,
    or verify code syntax."""
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(
        desc="complete, accurate answer to the question"
    )
    tools_used: list[str] = dspy.OutputField(
        desc="list of tools that were called to answer this question"
    )


# Create the ReAct agent with tools
python_helper = dspy.ReAct(
    PythonHelperSignature,
    tools=[calculator, python_docs_search, check_code_syntax],
    max_iters=5
)

agent_questions = [
    "What is 2 to the power of 16?",
    "How do Python generators save memory compared to lists?",
    "Does this code have a syntax error: def foo(x print(x)",
    "If I have a list of 1000 integers and I use a generator expression vs list comprehension, roughly how much less memory does the generator use?",
]

print("=== ReAct Agent ===")
for question in agent_questions:
    print(f"\nQuestion: {question}")
    result = python_helper(question=question)
    print(f"Answer: {result.answer}")
    print(f"Tools used: {result.tools_used}")