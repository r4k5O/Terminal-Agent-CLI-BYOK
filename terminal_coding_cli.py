#!/usr/bin/env python3
# Terminal Coding CLI (BYOK)
#
# This script provides a simple command‑line interface that connects to a
# language model via a user‑supplied API key.  The intent is to give
# developers a lightweight way to experiment with AI coding assistance in the
# terminal while keeping control over their credentials.  Because no API
# keys are bundled with this tool, you must provide your own key at
# invocation time either through an argument or an environment variable.
#
# Key features:
#   * Provider agnostic: works with OpenAI models or any API compatible
#     with the OpenAI chat completion format (a "generic" provider).  For
#     generic providers you can specify a base URL, extra request
#     parameters, and additional HTTP headers.
#   * Interactive session: maintains conversation history across turns so
#     follow‑up questions take prior context into account.  You can exit
#     gracefully by typing "exit" or "quit".
#   * Secure by design: your API key is read from command line options or
#     environment variables and is never stored on disk.
#
# Usage example:
#   $ python3 terminal_coding_cli.py --api-key YOUR_OPENAI_KEY --model gpt-3.5-turbo
#   Terminal Coding CLI (BYOK). Type 'exit' or 'quit' to end.
#   You> Write a Python function to compute factorial of n
#   Assistant> Certainly! Here is a simple recursive implementation...
#   You> exit
#   Goodbye!

import argparse
import json
import os
import sys
import requests
from typing import Any, Dict, List, Optional


def call_openai_chat_completion(api_key: str, model: str, messages: List[Dict[str, str]], *, base_url: str = "https://api.openai.com/v1") -> str:
    """Send a chat completion request to the OpenAI API and return the assistant's reply.

    Args:
        api_key: The secret API key issued by OpenAI.
        model: The model identifier (e.g. "gpt-3.5-turbo", "gpt-4o").
        messages: A list of message dicts with "role" and "content" keys.
        base_url: Optional base URL if using a custom endpoint (defaults to OpenAI).

    Returns:
        The assistant's response as plain text.

    Raises:
        requests.HTTPError: Propagated if the HTTP request fails.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=60)
    # Raise for non‑successful status codes
    response.raise_for_status()
    data = response.json()
    # Extract the assistant reply from the first choice
    return data["choices"][0]["message"]["content"]


def call_generic_provider(
    api_key: str,
    base_url: str,
    messages: List[Dict[str, str]],
    model: str,
    *,
    extra_args: Optional[Dict[str, Any]] = None,
    extra_headers: Optional[Dict[str, str]] = None,
) -> str:
    """Send a chat completion request to a generic provider implementing the
    OpenAI specification.

    Many AI APIs follow the same request structure as OpenAI's chat
    completions endpoint.  This function allows you to call such APIs by
    specifying a custom base URL and optional additional parameters and
    headers.  The API key will be inserted in the Authorization header.

    Args:
        api_key: Secret key for authentication.
        base_url: Base URL of the API (e.g. "https://api.provider.com/v1").
        messages: Conversation history formatted as for OpenAI.
        model: Model identifier supported by the provider.
        extra_args: Additional JSON arguments to include in the request body.
        extra_headers: Additional HTTP headers to send with the request.

    Returns:
        The assistant's response as plain text, if available.  If the
        provider returns a non‑standard format, the raw JSON string will be
        returned instead.
    """
    if not base_url:
        raise ValueError("base_url must be specified for generic providers")
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if extra_args:
        payload.update(extra_args)
    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    # Try to handle OpenAI‑compatible structure
    if isinstance(data, dict) and data.get("choices"):
        return data["choices"][0]["message"]["content"]
    # Fallback: return serialized JSON for inspection
    return json.dumps(data, indent=2)


def main() -> None:
    """Entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Interactive terminal coding assistant.  Use this tool with your own\n"
            "API key (BYOK) to chat with language models.  Supports OpenAI\n"
            "models out of the box and generic providers compatible with the\n"
            "OpenAI chat completions API."
        )
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "generic"],
        default="openai",
        help=(
            "API provider to use.  'openai' will send requests to the OpenAI\n"
            "API; 'generic' allows you to specify a custom endpoint that\n"
            "implements the OpenAI chat completions interface."
        ),
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        help=(
            "API key for authentication.  If omitted, the script will look for\n"
            "the OPENAI_API_KEY or API_KEY environment variables."
        ),
    )
    parser.add_argument(
        "--model",
        default="gpt-3.5-turbo",
        help="Model identifier to use (e.g. gpt-3.5-turbo, gpt-4o, etc.)",
    )
    parser.add_argument(
        "--base-url",
        dest="base_url",
        help="Base URL for the API (required for generic providers; optional for OpenAI).",
    )
    parser.add_argument(
        "--extra-args",
        dest="extra_args",
        help="JSON string with extra parameters to include in the request (generic provider only).",
    )
    parser.add_argument(
        "--extra-headers",
        dest="extra_headers",
        help="JSON string with additional HTTP headers to send (generic provider only).",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        print(
            "Error: API key is required. Provide via --api-key or the OPENAI_API_KEY environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        extra_args = json.loads(args.extra_args) if args.extra_args else None
    except json.JSONDecodeError as exc:
        print(f"Error: Failed to parse --extra-args JSON: {exc}", file=sys.stderr)
        sys.exit(1)
    try:
        extra_headers = json.loads(args.extra_headers) if args.extra_headers else None
    except json.JSONDecodeError as exc:
        print(f"Error: Failed to parse --extra-headers JSON: {exc}", file=sys.stderr)
        sys.exit(1)

    messages: List[Dict[str, str]] = []
    print("Terminal Coding CLI (BYOK). Type 'exit' or 'quit' to end.")
    while True:
        try:
            user_input = input("You> ")
        except EOFError:
            break
        if user_input.strip().lower() in {"exit", "quit"}:
            break
        if not user_input.strip():
            continue
        # Append the user's message to the conversation
        messages.append({"role": "user", "content": user_input})
        try:
            if args.provider == "openai":
                base_url = args.base_url or "https://api.openai.com/v1"
                assistant_reply = call_openai_chat_completion(
                    api_key, args.model, messages, base_url=base_url
                )
            else:
                if not args.base_url:
                    print(
                        "Error: --base-url is required when using the 'generic' provider.",
                        file=sys.stderr,
                    )
                    # Remove the last user message to keep state consistent
                    messages.pop()
                    continue
                assistant_reply = call_generic_provider(
                    api_key,
                    args.base_url,
                    messages,
                    args.model,
                    extra_args=extra_args,
                    extra_headers=extra_headers,
                )
            # Append assistant reply
            messages.append({"role": "assistant", "content": assistant_reply})
            # Print the reply
            print(f"Assistant> {assistant_reply.strip()}")
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            # Roll back the last user message if an error occurred
            if messages and messages[-1]["role"] == "user":
                messages.pop()
    print("Goodbye!")


if __name__ == "__main__":
    main()
