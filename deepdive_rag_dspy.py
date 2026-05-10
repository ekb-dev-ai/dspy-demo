import chromadb
import dspy
from chromadb.utils import embedding_functions

# Configure the language model
lm = dspy.LM(
    model="ollama/gemma3:27b",
    api_base="http://localhost:11434",
    api_key="ollama",
    max_tokens=2000,
)

dspy.configure(lm=lm)

print("DSPy configured. LM ready.")

# Simple local document store
chroma_client = chromadb.Client()
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

docs_collection = chroma_client.create_collection(
    name="docs",
    embedding_function=embedding_fn
)

# Sample documents — a small knowledge base about Python
documents = [
    "Python's GIL (Global Interpreter Lock) prevents multiple threads from executing Python bytecodes simultaneously. This means that even on multi-core hardware, pure Python threads cannot achieve true parallelism for CPU-bound tasks.",
    "Python list comprehensions provide a concise way to create lists. The syntax is [expression for item in iterable if condition]. They are generally faster than equivalent for loops because the loop overhead is implemented in C.",
    "Python generators are functions that use the yield keyword instead of return. They produce values lazily, meaning each value is computed only when requested. This makes them memory-efficient for large sequences.",
    "Python decorators are functions that wrap other functions, modifying their behavior without changing their source code. They use the @syntax as syntactic sugar for function composition.",
    "Python's asyncio module enables asynchronous programming using coroutines. The async/await syntax allows writing non-blocking code that can handle many concurrent operations without threads.",
    "Python dictionaries are implemented as hash tables, giving O(1) average-case lookup, insertion, and deletion. Since Python 3.7, dictionaries maintain insertion order.",
    "Python's dataclasses module, introduced in Python 3.7, automatically generates __init__, __repr__, and __eq__ methods based on class variable annotations. They reduce boilerplate for classes primarily used to store data.",
]

docs_collection.add(
    documents=documents,
    ids=[f"doc_{i}" for i in range(len(documents))]
)

print(f"Added {len(documents)} documents to collection")


def retrieve(query: str, n_results: int = 3) -> list[str]:
    """Retrieve relevant documents for a query."""
    results = docs_collection.query(
        query_texts=[query],
        n_results=n_results
    )
    return results["documents"][0] if results["documents"] else []


class GenerateAnswer(dspy.Signature):
    """Answer a question using the provided context.
    If the answer is not in the context, say so explicitly."""

    context: list[str] = dspy.InputField(
        desc="retrieved documents that may contain the answer"
    )
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(
        desc="detailed answer based on context"
    )
    confidence: str = dspy.OutputField(
        desc="high, medium, or low — based on how well context supports the answer"
    )
    sources_used: bool = dspy.OutputField(
        desc="true if the answer came from context, false if context was insufficient"
    )


class RAGProgram(dspy.Module):
    def __init__(self):
        self.generate = dspy.ChainOfThought(GenerateAnswer)

    def forward(self, question: str):
        context = retrieve(question)
        result = self.generate(
            context=context,
            question=question
        )
        return dspy.Prediction(
            answer=result.answer,
            confidence=result.confidence,
            sources_used=result.sources_used,
            context=context
        )

rag = RAGProgram()

questions = [
    "Why can't Python threads achieve true parallelism on multi-core CPUs?",
    "What makes list comprehensions faster than for loops?",
    "How do generators save memory?",
    "What is the capital of France?",  # not in our docs
    "When was Python created?",        # not in our docs
]

print("=== RAG Results ===")
for question in questions:
    print(f"\nQuestion: {question}")
    result = rag(question=question)
    print(f"Answer: {result.answer}")
    print(f"Confidence: {result.confidence}")
    print(f"Used context: {result.sources_used}")