# TRADITIONAL: Multiple API calls with manual context threading
import dspy
from openai import OpenAI


# Configure the language model
lm = dspy.LM(
    model="ollama/gemma3:27b",
    api_base="http://localhost:11434",
    api_key="ollama",
    max_tokens=2000,
)

dspy.configure(lm=lm)

print("DSPy configured. LM ready.")

def traditional_code_review(code: str) -> dict:
    client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",  # required but ignored by Ollama
    )


    # Step 1: Identify issues
    issues_prompt = f"""Analyze this Python code and list all bugs,
    code smells, and potential issues. Be specific.

    Code:
    {code}

    List each issue on a new line starting with a dash."""

    issues_response = client.chat.completions.create(
        model="gemma3:27b",
        messages=[{"role": "user", "content": issues_prompt}]
    )
    issues = issues_response.choices[0].message.content

    # Step 2: Assess severity — manually pass issues from step 1
    severity_prompt = f"""Given these code issues:
    {issues}

    Rate the overall severity as: critical, major, minor, or clean.
    Respond with just the severity level."""

    severity_response = client.chat.completions.create(
        model="gemma3:27b",
        messages=[{"role": "user", "content": severity_prompt}]
    )
    severity = severity_response.choices[0].message.content.strip()

    # Step 3: Generate fix — manually pass both previous outputs
    fix_prompt = f"""Given this code:
    {code}

    With these issues:
    {issues}

    Severity: {severity}

    Write the corrected version of the code only, no explanation."""

    fix_response = client.chat.completions.create(
        model="gemma3:27b",
        messages=[{"role": "user", "content": fix_prompt}]
    )

    return {
        "issues": issues,
        "severity": severity,
        "fixed_code": fix_response.choices[0].message.content
    }


# DSPY: Clean pipeline with automatic context threading

class IdentifyIssues(dspy.Signature):
    """Identify bugs, code smells, and potential issues in Python code."""
    code: str = dspy.InputField()
    issues: list[str] = dspy.OutputField(
        desc="list of specific issues found in the code"
    )
    has_issues: bool = dspy.OutputField(
        desc="true if any issues were found"
    )

class AssessSeverity(dspy.Signature):
    """Assess the overall severity of code issues."""
    code: str = dspy.InputField()
    issues: list[str] = dspy.InputField()
    severity: str = dspy.OutputField(
        desc="critical, major, minor, or clean"
    )
    severity_reasoning: str = dspy.OutputField(
        desc="one sentence explaining the severity rating"
    )

class GenerateFix(dspy.Signature):
    """Generate a corrected version of the code that addresses all identified issues."""
    original_code: str = dspy.InputField()
    issues: list[str] = dspy.InputField()
    severity: str = dspy.InputField()
    fixed_code: str = dspy.OutputField(
        desc="complete corrected Python code"
    )
    changes_made: list[str] = dspy.OutputField(
        desc="list of specific changes made to fix the issues"
    )

class SuggestImprovements(dspy.Signature):
    """Suggest performance and readability improvements beyond bug fixes."""
    code: str = dspy.InputField()
    fixed_code: str = dspy.InputField()
    improvements: list[str] = dspy.OutputField(
        desc="list of optional improvements for better code quality"
    )


class CodeReviewPipeline(dspy.Module):
    def __init__(self):
        self.identify = dspy.ChainOfThought(IdentifyIssues)
        self.assess = dspy.Predict(AssessSeverity)
        self.fix = dspy.ChainOfThought(GenerateFix)
        self.improve = dspy.Predict(SuggestImprovements)

    def forward(self, code: str):
        # Step 1: Find issues
        issues_result = self.identify(code=code)

        # Early exit if no issues found
        if not issues_result.has_issues:
            return dspy.Prediction(
                issues=[],
                severity="clean",
                severity_reasoning="No issues found",
                fixed_code=code,
                changes_made=[],
                improvements=[]
            )

        # Step 2: Assess severity
        severity_result = self.assess(
            code=code,
            issues=issues_result.issues
        )

        # Step 3: Generate fix
        fix_result = self.fix(
            original_code=code,
            issues=issues_result.issues,
            severity=severity_result.severity
        )

        # Step 4: Suggest improvements on the fixed code
        improvements_result = self.improve(
            code=code,
            fixed_code=fix_result.fixed_code
        )

        return dspy.Prediction(
            issues=issues_result.issues,
            severity=severity_result.severity,
            severity_reasoning=severity_result.severity_reasoning,
            fixed_code=fix_result.fixed_code,
            changes_made=fix_result.changes_made,
            improvements=improvements_result.improvements
        )


reviewer = CodeReviewPipeline()

buggy_code = """
def get_user_data(user_id):
    import sqlite3
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    query = "SELECT * FROM users WHERE id = " + user_id
    cursor.execute(query)
    data = cursor.fetchall()
    return data

def process_items(items):
    result = []
    for i in range(len(items)):
        if items[i] != None:
            result.append(items[i] * 2)
    return result

def calculate_average(numbers):
    total = 0
    for n in numbers:
        total = total + n
    return total / len(numbers)
"""

print("=== DSPY Code Review Pipeline ===")
result = reviewer(code=buggy_code)
print(f"\nIssues found ({len(result.issues)}):")
for issue in result.issues:
    print(f"  - {issue}")
print(f"\nSeverity: {result.severity}")
print(f"Reasoning: {result.severity_reasoning}")
print(f"\nChanges made:")
for change in result.changes_made:
    print(f"  - {change}")
print(f"\nFixed code:\n{result.fixed_code}")
print(f"\nSuggested improvements:")
for improvement in result.improvements:
    print(f"  - {improvement}")

print("=== Traditional Code Review Pipeline ===")
result = traditional_code_review(code=buggy_code)

print(f"\nIssues found ({len(result.get('issues', None))}):")
print(f"\nIssues :\n{result.get('issues', None)}")
print(f"\nSeverity: {result.get('severity', None)}")
print(f"\nFixed code:\n{result.get('fixed_code', None)}")