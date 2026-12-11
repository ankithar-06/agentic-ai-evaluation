import os
import time
import requests
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

API_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Answer clearly, accurately, and concisely."
)

AGENT_PROFILES = {
    "Concise Agent": {
        "model_env": "OPENROUTER_MODEL_CONCISE",
        "temperature": 0.0,
        "system_prompt": (
            "You are a precise technical AI assistant. Answer in 1 to 2 clear, "
            "factually accurate sentences using core domain terminology without filler."
        ),
        "description": "Brief, high-precision responses optimized for low tokens and latency.",
    },
    "Detailed Agent": {
        "model_env": "OPENROUTER_MODEL_DETAILED",
        "temperature": 0.2,
        "system_prompt": (
            "You are an expert AI tutor. Provide a clear definition, explain how "
            "the concept works, and give one concise real-world example."
        ),
        "description": "Thorough educational explanations optimized for completeness.",
    },
    "Structured Analyst": {
        "model_env": "OPENROUTER_MODEL_ANALYST",
        "temperature": 0.1,
        "system_prompt": (
            "You are a technical analyst AI. Respond using exactly three concise "
            "bullet points: Definition, Key Mechanism, and Practical Application."
        ),
        "description": "Structured 3-point breakdown balancing accuracy and conciseness.",
    },
}


def _get_secret(key, default=None):
    """Read configuration from environment variables or Streamlit secrets."""
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def get_api_config(model_override=None, profile_name=None):
    """Resolve API key and model name without exposing secrets."""
    load_dotenv()
    api_key = _get_secret("OPENROUTER_API_KEY")
    default_model = _get_secret("OPENROUTER_MODEL", "openrouter/free")

    resolved_model = model_override
    if not resolved_model and profile_name in AGENT_PROFILES:
        env_name = AGENT_PROFILES[profile_name].get("model_env")
        if env_name:
            resolved_model = _get_secret(env_name)
    if not resolved_model:
        resolved_model = default_model

    return api_key, resolved_model


def _extract_cost(data, usage):
    """Extract numeric USD cost if explicitly returned by the API; else None."""
    for container in (usage, data):
        if isinstance(container, dict):
            for key in ("cost", "total_cost"):
                val = container.get(key)
                if isinstance(val, (int, float)):
                    return round(float(val), 8)
    return None


def run_agent(
    question,
    model=None,
    system_prompt=None,
    temperature=0.0,
    agent_name="Default Agent",
    max_retries=2,
    timeout=120,
    raise_on_error=True,
):
    """Send a question to OpenRouter and return the answer and performance metrics."""
    api_key, resolved_model = get_api_config(
        model_override=model,
        profile_name=agent_name,
    )

    if not api_key:
        err_msg = "OPENROUTER_API_KEY not found. Check your .env file or Streamlit secrets."
        if raise_on_error:
            raise ValueError(err_msg)
        return {
            "agent": agent_name,
            "model_requested": resolved_model,
            "model_used": resolved_model,
            "answer": "",
            "response_time_seconds": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": None,
            "status": "failed",
            "error": err_msg,
        }

    prompt_to_use = system_prompt or DEFAULT_SYSTEM_PROMPT
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": resolved_model,
        "messages": [
            {"role": "system", "content": prompt_to_use},
            {"role": "user", "content": question},
        ],
        "temperature": temperature,
    }

    last_error = None
    for attempt in range(max_retries + 1):
        start_time = time.perf_counter()
        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            elapsed_time = time.perf_counter() - start_time

            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError("OpenRouter returned empty choices list.")

                message = choices[0].get("message", {})
                answer = (message.get("content") or "").strip()
                usage = data.get("usage") or {}

                input_tokens = int(usage.get("prompt_tokens") or 0)
                output_tokens = int(usage.get("completion_tokens") or 0)
                total_tokens = int(
                    usage.get("total_tokens") or (input_tokens + output_tokens)
                )

                return {
                    "agent": agent_name,
                    "model_requested": resolved_model,
                    "model_used": data.get("model") or resolved_model,
                    "answer": answer,
                    "response_time_seconds": round(elapsed_time, 4),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "cost_usd": _extract_cost(data, usage),
                    "status": "success",
                    "error": "",
                }

            last_error = f"OpenRouter API error {response.status_code}: {response.text[:300]}"
            retryable = response.status_code in (429, 500, 502, 503, 504)
            if retryable and attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            break

        except (requests.RequestException, ValueError, RuntimeError) as exc:
            elapsed_time = time.perf_counter() - start_time
            last_error = str(exc)
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            break

    if raise_on_error:
        raise RuntimeError(last_error or "Unknown OpenRouter error.")

    return {
        "agent": agent_name,
        "model_requested": resolved_model,
        "model_used": resolved_model,
        "answer": "",
        "response_time_seconds": round(elapsed_time, 4),
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": None,
        "status": "failed",
        "error": last_error or "Unknown error",
    }


def run_profile_agent(profile_name, question, raise_on_error=False):
    """Run one of the configured multi-agent profiles from AGENT_PROFILES."""
    if profile_name not in AGENT_PROFILES:
        raise ValueError(f"Unknown agent profile: {profile_name}")

    profile = AGENT_PROFILES[profile_name]
    return run_agent(
        question=question,
        system_prompt=profile["system_prompt"],
        temperature=profile["temperature"],
        agent_name=profile_name,
        raise_on_error=raise_on_error,
    )


if __name__ == "__main__":
    result = run_agent("What is artificial intelligence?")

    print("\nAI Agent Answer:")
    print(result["answer"])

    print("\nPerformance Metrics:")
    print("Model Used:", result["model_used"])
    print("Response Time:", result["response_time_seconds"], "seconds")
    print("Input Tokens:", result["input_tokens"])
    print("Output Tokens:", result["output_tokens"])
    print("Total Tokens:", result["total_tokens"])
    print("Cost (USD):", result["cost_usd"] if result["cost_usd"] is not None else "Unavailable")
