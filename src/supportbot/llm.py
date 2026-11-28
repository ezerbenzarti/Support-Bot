"""Interchangeable answer generators.

- hf:         local Hugging Face model (default: Qwen2.5-1.5B-Instruct, runs on a 6 GB GPU)
- anthropic:  Claude through the Anthropic API (needs ANTHROPIC_API_KEY)
- ollama:     any model served by a local Ollama server
- extractive: no LLM; returns the best passage (fallback / CPU-only demo)
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import requests

from .config import load_config

IDK = "I'm not sure: the documentation I have doesn't cover this."

SYSTEM_PROMPT = f"""You are SupportBot, a technical support assistant for the Hugging Face Transformers library.
Answer the user's question using ONLY the numbered documentation passages you are given.
Rules:
- Cite the passages you use with their numbers in square brackets, for example [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "{IDK}" and nothing else.
- Write for a beginner: short steps, and include a short code example from the passages when it helps.
- Keep the answer under 150 words. Do not invent function names, arguments or URLs.

Example of the expected style:
Question: How do I install the library?
Answer: Install it with pip inside a virtual environment [1]:
```bash
pip install transformers
```
You can check the installation by running a small pipeline [2]."""


def build_user_message(question: str, passages: list[dict]) -> str:
    blocks = []
    for n, c in enumerate(passages, 1):
        head = f"{c['title']} > {c['section']}" if c["section"] else c["title"]
        blocks.append(f"[{n}] ({head})\n{c['text']}")
    # The reminder goes last: small models follow instructions near the end of the prompt best.
    return ("Documentation passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\n\n"
            "Answer using only the passages above and cite them like [1] after each fact. "
            f'If they do not answer the question, reply exactly: "{IDK}"')


def build_messages(question: str, passages: list[dict], history: list[dict]) -> list[dict]:
    """history: previous turns as {"role": "user"|"assistant", "content": str} (passages not repeated)."""
    return [*history[-4:], {"role": "user", "content": build_user_message(question, passages)}]


class Backend:
    name = "base"

    def generate(self, messages: list[dict]) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def stream(self, messages: list[dict]):
        """Yield the answer in pieces. Default: one piece (backends override for real streaming)."""
        yield self.generate(messages)


class HFBackend(Backend):
    def __init__(self, model_id: str, max_new_tokens: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = f"hf:{model_id}"
        self.max_new_tokens = max_new_tokens
        cuda = torch.cuda.is_available()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if cuda else torch.float32,
            device_map="cuda" if cuda else None,
        )
        self.model.eval()

    def _inputs(self, messages: list[dict]):
        chat = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
        return self.tok.apply_chat_template(chat, add_generation_prompt=True,
                                            return_tensors="pt", return_dict=True).to(self.model.device)

    def _gen_kwargs(self) -> dict:
        return {"max_new_tokens": self.max_new_tokens, "do_sample": False,
                "repetition_penalty": 1.05, "pad_token_id": self.tok.eos_token_id}

    def generate(self, messages: list[dict]) -> str:
        inputs = self._inputs(messages)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, **self._gen_kwargs())
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def stream(self, messages: list[dict]):
        """Token streaming: generation runs in a thread and text pieces are yielded as they come."""
        from threading import Thread

        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        inputs = self._inputs(messages)

        def run():
            with self.torch.no_grad():
                self.model.generate(**inputs, **self._gen_kwargs(), streamer=streamer)

        thread = Thread(target=run, daemon=True)
        thread.start()
        yield from streamer
        thread.join()


class AnthropicBackend(Backend):
    def __init__(self, model: str) -> None:
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY / `ant auth login` profile
        self.model = model
        self.name = f"anthropic:{model}"

    def generate(self, messages: list[dict]) -> str:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            messages=messages,
            betas=["server-side-fallback-2026-07-01"],
            # effort "low" suits short grounded answers; "default" fallbacks retry on a
            # policy decline with another model inside the same call.
            extra_body={"output_config": {"effort": "low"}, "fallbacks": "default"},
        )
        if response.stop_reason == "refusal":
            return IDK
        return "".join(b.text for b in response.content if b.type == "text").strip()


class OllamaBackend(Backend):
    def __init__(self, model: str, url: str) -> None:
        self.model, self.url = model, url.rstrip("/")
        self.name = f"ollama:{model}"

    def generate(self, messages: list[dict]) -> str:
        r = requests.post(f"{self.url}/api/chat", timeout=300, json={
            "model": self.model, "stream": False, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *messages]})
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class ExtractiveBackend(Backend):
    """No generation: quote the most relevant passage. Useful without a GPU or LLM."""
    name = "extractive"

    def generate(self, messages: list[dict]) -> str:
        user = messages[-1]["content"]
        m = re.search(r"\[1\] \((.*?)\)\n(.*?)(?=\n\n\[2\] \(|\n\nQuestion: )", user, re.S)
        if not m:
            return IDK
        return f"From the documentation ({m.group(1)}):\n\n{m.group(2).strip()} [1]"


def _ollama_up(url: str) -> bool:
    try:
        return requests.get(f"{url.rstrip('/')}/api/tags", timeout=0.5).ok
    except requests.RequestException:
        return False


@lru_cache(maxsize=4)
def get_backend(name: str | None = None) -> Backend:
    cfg = load_config()["llm"]
    name = name or os.environ.get("SUPPORTBOT_BACKEND") or cfg["backend"]
    if name == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            name = "anthropic"
        elif _ollama_up(cfg["ollama_url"]):
            name = "ollama"
        else:
            name = "hf"
    if name == "anthropic":
        return AnthropicBackend(cfg["anthropic_model"])
    if name == "ollama":
        return OllamaBackend(cfg["ollama_model"], cfg["ollama_url"])
    if name == "extractive":
        return ExtractiveBackend()
    return HFBackend(cfg["hf_model"], cfg["max_new_tokens"])
