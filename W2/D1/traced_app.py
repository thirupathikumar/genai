"""
traced_app.py

Demonstrates LangChain + ChatOpenAI integration with automatic LangSmith
tracing configured exclusively via environment variables in a .env file.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from langchain_core.exceptions import LangChainException
from langchain_openai import ChatOpenAI


# Environment variables required in .env for OpenAI and LangSmith tracing
REQUIRED_ENV_VARS: List[str] = [
    "OPENAI_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_PROJECT",
]

# Prompts spanning three categories; each call creates a separate LangSmith run
PROMPTS: List[Dict[str, str]] = [
    {
        "category": "General Knowledge",
        "prompt": "Explain how Python virtual environments work.",
    },
    {
        "category": "Technical",
        "prompt": "Explain the difference between LangChain and LangGraph.",
    },
    {
        "category": "Practical",
        "prompt": "Give five best practices for building production-ready AI agents.",
    },
]


def load_and_validate_env() -> str:
    """
    Load variables from the project's .env file and verify all required keys
    are present without exposing secret values.

    Returns:
        The configured LANGSMITH_PROJECT name.

    Raises:
        FileNotFoundError: If the .env file does not exist.
        EnvironmentError: If any required environment variable is missing/empty
            or if LANGSMITH_TRACING is not enabled.
    """
    script_dir = Path(__file__).resolve().parent
    env_path = script_dir / ".env"
    if not env_path.is_file():
        env_path = script_dir.parent / ".env"

    if not env_path.is_file():
        raise FileNotFoundError(
            f"Missing .env file at expected path: {env_path}"
        )

    # Load .env into os.environ (override=False preserves shell overrides if any)
    load_dotenv(dotenv_path=env_path)

    missing_vars = [
        var for var in REQUIRED_ENV_VARS if not os.environ.get(var, "").strip()
    ]
    if missing_vars:
        raise EnvironmentError(
            "Missing or empty required environment variables in .env: "
            + ", ".join(missing_vars)
        )

    tracing_flag = os.environ["LANGSMITH_TRACING"].strip().lower()
    if tracing_flag not in {"true", "1"}:
        raise EnvironmentError(
            "LANGSMITH_TRACING must be set to 'true' in .env to enable automatic tracing."
        )

    return os.environ["LANGSMITH_PROJECT"].strip()


def initialize_llm() -> ChatOpenAI:
    """
    Initialize the LangChain ChatOpenAI model using OPENAI_API_KEY from os.environ.
    """
    return ChatOpenAI(
        model="gpt-5.4-mini",
        temperature=0.3,
        max_tokens=512,
        timeout=30,
        max_retries=2,
    )


def format_safe_error(exc: Exception) -> str:
    """
    Return a safe error message that masks any accidental API key leakage.
    """
    message = str(exc)
    for secret_var in ("OPENAI_API_KEY", "LANGSMITH_API_KEY"):
        secret_value = os.environ.get(secret_var, "")
        if secret_value and secret_value in message:
            message = message.replace(secret_value, "[REDACTED]")
    return message


def is_openai_api_error(exc: Exception) -> bool:
    """
    Detect OpenAI SDK errors raised internally by langchain_openai without
    importing the OpenAI SDK directly.
    """
    return exc.__class__.__module__.startswith("openai")


def main() -> None:
    """Load configuration, initialize ChatOpenAI, and execute prompts sequentially."""
    try:
        project_name = load_and_validate_env()
    except (FileNotFoundError, EnvironmentError) as config_err:
        print(f"[Configuration Error] {config_err}", file=sys.stderr)
        sys.exit(1)

    print("=" * 70)
    print("LangChain + OpenAI Application (Automatic LangSmith Tracing)")
    print(f"Target LangSmith Project: {project_name}")
    print("=" * 70)

    try:
        llm = initialize_llm()
    except Exception as init_err:
        print(
            f"[Initialization Error] Failed to initialize ChatOpenAI: "
            f"{format_safe_error(init_err)}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Execute each prompt sequentially; each invoke() call generates an
    # independent, automatically traced run in LangSmith.
    for index, item in enumerate(PROMPTS, start=1):
        category = item["category"]
        prompt_text = item["prompt"]

        print(f"\n{'-' * 70}")
        print(f"EXECUTION {index} OF {len(PROMPTS)} | Category: {category}")
        print(f"{'-' * 70}")
        print(f"Prompt:\n{prompt_text}\n")

        try:
            response = llm.invoke(prompt_text)
            print(f"Response:\n{response.content}")
        except LangChainException as lc_err:
            print(
                f"[LangChain Error] Execution {index} failed: "
                f"{format_safe_error(lc_err)}",
                file=sys.stderr,
            )
        except Exception as exc:
            error_type = (
                f"OpenAI API Error ({exc.__class__.__name__})"
                if is_openai_api_error(exc)
                else f"Unexpected Error ({exc.__class__.__name__})"
            )
            print(
                f"[{error_type}] Execution {index} failed: "
                f"{format_safe_error(exc)}",
                file=sys.stderr,
            )

    print(f"\n{'=' * 70}")
    print(
        f"Completed {len(PROMPTS)} sequential LLM executions. "
        f"Inspect traces in LangSmith project '{project_name}'."
    )
    print("=" * 70)


if __name__ == "__main__":
    main()