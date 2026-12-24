import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def load_api_key() -> str:
    """Load and validate the OpenAI API key from the .env file."""
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key or not api_key.strip():
        raise EnvironmentError(
            "Missing OPENAI_API_KEY. Please set it in your .env file."
        )

    return api_key


def build_prompt() -> str:
    """Construct a strict prompt defining both content criteria and output format."""
    return (
        "Generate exactly 5 healthy, practical, easy-to-prepare breakfast ideas.\n\n"
        "Criteria for healthy:\n"
        "- Nutritionally balanced.\n"
        "- Includes both protein and fibre.\n"
        "- Prefers whole grains, vegetables, fruits, and healthy fats.\n"
        "- Limits added sugar.\n\n"
        "Strict output formatting rules:\n"
        "1. Generate exactly five ideas.\n"
        "2. Return a numbered list from 1 to 5.\n"
        "3. Keep each idea to a single line.\n"
        "4. Do not include any introductory text or conclusions.\n"
        "5. Do not generate any additional suggestions or notes."
    )


def main() -> None:
    try:
        # 1. Load and validate the API key without printing it
        load_api_key()

        # 2. Initialize ChatOpenAI from langchain_openai
        # ChatOpenAI automatically reads OPENAI_API_KEY from os.environ
        # temperature=0.7 introduces mild variability between runs
        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.7,
        )

        # 3. Prepare the prompt
        prompt = build_prompt()

        # 4. Send the prompt to the model using invoke()
        # This returns a LangChain AIMessage object, not a plain string
        response = llm.invoke(prompt)

        # 5. Inspect the complete AIMessage object once for learning
        print("--- Raw LangChain AIMessage Object ---")
        print(response)
        print()

        # 6. Extract only the text content for the final formatted output
        final_output = response.content

        print("--- Final Formatted Output (response.content) ---")
        print(final_output)

    except EnvironmentError as env_err:
        print(f"Configuration error: {env_err}", file=sys.stderr)
        sys.exit(1)
    except Exception as err:
        print(f"An error occurred while generating breakfast ideas: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()