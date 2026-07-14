"""
Central LLM factory.
Set LLM_PROVIDER in .env to one of: mistral | openai | openrouter
"""
from __future__ import annotations
import os


def get_llm(temperature: float = 0):
    provider = os.getenv("LLM_PROVIDER", "mistral").lower()

    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        api_key = os.getenv("MISTRAL_API_KEY", "")
        if not api_key or api_key == "your_mistral_api_key_here":
            raise ValueError("MISTRAL_API_KEY is not set in .env")
        model = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
        return ChatMistralAI(
            mistral_api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=2048,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key == "your_openai_api_key_here":
            raise ValueError("OPENAI_API_KEY is not set in .env")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(
            openai_api_key=api_key,
            model_name=model,
            temperature=temperature,
            max_tokens=2048,
        )

    else:  # openrouter
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in .env")
        model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        return ChatOpenAI(
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            model_name=model,
            temperature=temperature,
            max_tokens=2048,
        )
