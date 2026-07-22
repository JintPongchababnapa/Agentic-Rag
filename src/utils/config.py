"""Environment loading and a provider-agnostic LLM factory.

Reads configuration from `.env` (see `.env.example`) and builds an
`agents.Model` instance that the two agents run on. The default provider is
Azure OpenAI (`gpt-5-mini`, per the assignment), but swapping to plain OpenAI
or any OpenAI-compatible endpoint requires only editing `.env` -- no code
changes -- by setting `LLM_PROVIDER`.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

# Load variables from a `.env` file in the current working directory (or any
# parent directory) into the process environment. Safe to call multiple times.
load_dotenv()


class ConfigError(RuntimeError):
    """Raised when required LLM configuration is missing or incomplete.

    main.py catches this and prints a clear, actionable message instead of a
    raw traceback -- this is expected to happen until the Azure subscription
    key is available.
    """


def _require(var_name: str) -> str:
    value = os.getenv(var_name)
    if not value:
        raise ConfigError(
            f"Missing required environment variable '{var_name}'. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


def get_model():
    """Build and return the `agents.Model` the agents should run on.

    Raises ConfigError with a clear message if required configuration/secrets
    are missing (e.g. the Azure subscription key hasn't arrived yet).
    """
    from agents import OpenAIChatCompletionsModel

    provider = os.getenv("LLM_PROVIDER", "azure").strip().lower()

    if provider == "azure":
        from openai import AsyncAzureOpenAI

        endpoint = _require("AZURE_OPENAI_ENDPOINT")
        api_key = _require("AZURE_OPENAI_API_KEY")
        deployment = _require("AZURE_OPENAI_DEPLOYMENT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

        client = AsyncAzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            azure_deployment=deployment,
            api_version=api_version,
        )
        # For Azure chat-completions, `model` must be the deployment name.
        return OpenAIChatCompletionsModel(model=deployment, openai_client=client)

    elif provider in ("openai", "openai_compatible", "compatible"):
        from openai import AsyncOpenAI

        api_key = _require("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or None
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        return OpenAIChatCompletionsModel(model=model_name, openai_client=client)

    elif provider == "gemini":
        # Google Gemini via its OpenAI-compatible endpoint. Free-tier key from
        # https://aistudio.google.com/apikey
        from openai import AsyncOpenAI

        api_key = _require("GEMINI_API_KEY")
        base_url = os.getenv(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        return OpenAIChatCompletionsModel(model=model_name, openai_client=client)

    else:
        raise ConfigError(
            f"Unknown LLM_PROVIDER '{provider}'. Expected 'azure', 'openai', or 'gemini'."
        )


def describe_provider() -> str:
    """A short human-readable summary of the currently configured provider."""
    provider = os.getenv("LLM_PROVIDER", "azure").strip().lower()
    if provider == "azure":
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "<unset>")
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "<unset>")
        return f"Azure OpenAI (endpoint={endpoint}, deployment={deployment})"
    if provider == "gemini":
        return f"Google Gemini (model={os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')})"
    return f"OpenAI-compatible (model={os.getenv('OPENAI_MODEL', '<unset>')}, base_url={os.getenv('OPENAI_BASE_URL', 'default')})"
