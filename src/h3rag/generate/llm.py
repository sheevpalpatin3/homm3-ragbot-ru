"""One request to the model behind an optional disk cache: the same request is paid for once.

The model is a LangChain chat model, chosen in configs/models.yaml (`provider`):
any provider LangChain has a chat model for. The graphs (h3rag.generate.agent,
h3rag.generate.assistant) hold a conversation as LangChain messages and know no
provider; this module is the only place that does.

Evaluation sends the same prompts again and again (a run re-scored, a judge
interrupted halfway), and the model takes no temperature, so a repeated request
would also give a different text. With `cache_dir` the request itself (model,
effort, max_tokens, system, user text, attempt) is the key: a changed prompt is
a new call, an unchanged one is read back. The key holds no credentials. It is
built from one form of the conversation for every provider (`wire`: turns of
text, tool_use and tool_result blocks), and another provider than the default
adds its name to it.

The service sets what evaluation leaves to the provider's client
: `timeout` and `max_retries` of a call and `concurrency`, how
many calls may be out at once; a cached answer never waits for a slot.

`chat` is one turn of a conversation with tools (the agent). Its key
is the whole conversation with the tools, and its reply keeps the blocks as the
model gave them (thinking, text, tool_use): they go back to the model in the
next turn, so a conversation read back from the cache asks nothing.

Measured with the default provider only (Claude through langchain-anthropic):
every number of the evaluation is its. For that provider the request is sent
exactly as it was measured, block for block; another provider gets the same
conversation as plain LangChain messages.
"""
import hashlib
import importlib
import json
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
DEFAULT_PROVIDER = "anthropic"
# provider -> its LangChain chat model; a provider may also be given as "package.module.Class"
PROVIDERS = {"anthropic": "langchain_anthropic.ChatAnthropic", "openai": "langchain_openai.ChatOpenAI",
             "google": "langchain_google_genai.ChatGoogleGenerativeAI", "mistral": "langchain_mistralai.ChatMistralAI",
             "ollama": "langchain_ollama.ChatOllama"}
# the environment variables one of which holds a provider's key; a provider not listed needs none we know of
CREDENTIALS = {"anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"), "openai": ("OPENAI_API_KEY",),
               "google": ("GOOGLE_API_KEY",), "mistral": ("MISTRAL_API_KEY",)}
STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal", "tool_calls": "tool_use"}
NO_TOOL = {"type": "none"}  # tool_choice: answer in words


def has_credentials(provider=DEFAULT_PROVIDER):
    """Whether the environment holds a key of the provider (True for one whose key we do not know of)."""
    names = CREDENTIALS.get(provider)
    return True if names is None else any(os.environ.get(name) for name in names)


def _digest(request):
    return hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _tool_uses(message):
    return [{"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["args"]}
            for call in message.tool_calls]


def wire(messages):
    """A conversation as turns of blocks, [{"role", "content"}]: a HumanMessage is a user turn, an AIMessage an
    assistant turn with its blocks (its tool calls as tool_use blocks), and the ToolMessages that follow it one
    user turn of tool_result blocks. A dict is taken as it is. What the cache keys on."""
    out = []
    for message in messages:
        if isinstance(message, ToolMessage):
            block = {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}
            if out and out[-1].get("tool_results"):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block], "tool_results": True})
        elif isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str) and message.tool_calls:  # a provider that keeps the calls beside the text
                content = ([{"type": "text", "text": content}] if content else []) + _tool_uses(message)
            out.append({"role": "assistant", "content": content})
        elif isinstance(message, BaseMessage):
            out.append({"role": "user", "content": message.content})
        else:
            out.append(dict(message))
    return [{"role": turn["role"], "content": turn["content"]} for turn in out]


def _blocks(content):
    """A reply's content as blocks, without their empty fields."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return [{key: value for key, value in block.items() if value is not None} for block in content]


class LLM:
    def __init__(self, model, max_tokens, effort=None, cache_dir=None, client=None, timeout=None, max_retries=None,
                 concurrency=None, provider=None, options=None, chat_model=None):
        """provider: a key of PROVIDERS or "package.module.Class" (default: anthropic); options: more arguments
        of its chat model (configs/models.yaml `options`); chat_model: a LangChain chat model to use as it is;
        client: an Anthropic SDK client to send through (the tests' fake)."""
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.provider = provider or DEFAULT_PROVIDER
        self.options = dict(options or {})
        self._client = client
        self._chat = chat_model
        self.timeout, self.max_retries = timeout, max_retries
        self._slots = threading.BoundedSemaphore(concurrency) if concurrency else None

    @classmethod
    def from_config(cls, cfg, cache_dir=None, **options):
        """The model of a section of configs/models.yaml: {"model", "max_tokens", "effort", "provider", "options"}."""
        return cls(cfg["model"], cfg["max_tokens"], cfg.get("effort"), cache_dir, provider=cfg.get("provider"),
                   options=cfg.get("options"), **options)

    @property
    def native(self):
        """The default provider: its requests go out block for block as they were measured."""
        return self.provider == DEFAULT_PROVIDER

    @property
    def client(self):
        """The Anthropic SDK client the default provider's calls go out through: ANTHROPIC_API_KEY or
        ANTHROPIC_AUTH_TOKEN and ANTHROPIC_BASE_URL from the environment, the SDK's own timeout and retries
        unless given."""
        if self._client is None:
            import anthropic
            options = {name: value for name, value in (("timeout", self.timeout), ("max_retries", self.max_retries))
                       if value is not None}
            self._client = anthropic.Anthropic(**options)
        return self._client

    @property
    def chat_model(self):
        """The LangChain chat model of the provider.

        The default one, ChatAnthropic, would build an SDK client of its own, lazily, under the name `_client`;
        ours goes in its place: the SDK's reads ANTHROPIC_AUTH_TOKEN (a proxy's bearer token) and keeps its
        10 minute timeout, where ChatAnthropic's own knows the API key only and waits without a limit. Its
        effort goes as output_config, not reasoning_effort: that one may switch thinking on by itself. Another
        provider's model is built from the model name, max_tokens, timeout, max_retries and `options`.
        """
        if self._chat is None:
            path = PROVIDERS.get(self.provider, self.provider)
            module, _, name = path.rpartition(".")
            try:
                chat_class = getattr(importlib.import_module(module), name)
            except (ImportError, AttributeError, ValueError) as e:
                raise SystemExit(f"model provider {self.provider!r}: cannot import {path} ({e}); install its "
                                 f"LangChain package, e.g. uv add {module.replace('_', '-')}") from None
            if self.native:
                options = {"output_config": {"effort": self.effort}} if self.effort else {}
                chat = chat_class(model=self.model, max_tokens=self.max_tokens, **{**options, **self.options})
                chat.__dict__["_client"] = self.client
            else:
                limits = {name: value for name, value in (("timeout", self.timeout), ("max_retries", self.max_retries))
                          if value is not None}
                chat = chat_class(model=self.model, max_tokens=self.max_tokens, **{**limits, **self.options})
            self._chat = chat
        return self._chat

    def _request(self, **fields):
        request = {"model": self.model, "max_tokens": self.max_tokens, "effort": self.effort, **fields}
        return request if self.native else {**request, "provider": self.provider, "options": self.options}

    def key(self, system, user, attempt=0):
        return _digest(self._request(system=system, user=user, attempt=attempt))

    def chat_key(self, system, messages, tools, tool_choice=None, attempt=0):
        return _digest(self._request(system=system, messages=wire(messages), tools=tools, tool_choice=tool_choice,
                                     attempt=attempt))

    def complete(self, system, user, attempt=0):
        """{"text", "stop_reason", "model", "usage": {...}, "ms", "cached"}; attempt > 0 asks again past the cache."""
        return self._ask(self.key(system, user, attempt), system, [HumanMessage(user)])

    def chat(self, system, messages, tools, tool_choice=None, attempt=0):
        """One turn of a conversation with tools: complete's fields and "content", the reply's blocks as dicts.
        messages: LangChain messages; tools: [{"name", "description", "input_schema"}]; tool_choice NO_TOOL
        makes the model answer in words."""
        return self._ask(self.chat_key(system, messages, tools, tool_choice, attempt), system, messages, tools,
                         tool_choice, blocks=True)

    def reply_message(self, res):
        """A turn's reply as an AIMessage for the conversation: its tool calls, and its blocks as the model gave
        them (the default provider wants its thinking back) or its text."""
        calls = [{"name": b["name"], "args": b.get("input") or {}, "id": b["id"], "type": "tool_call"}
                 for b in res["content"] if b.get("type") == "tool_use"]
        return AIMessage(content=res["content"] if self.native else res["text"], tool_calls=calls)

    def _prompt(self, system, messages):
        """The request as LangChain messages. For the default provider their content is the wire's own blocks,
        which ChatAnthropic sends as given; another provider gets the messages as they are."""
        if not self.native:
            return [SystemMessage(system), *messages]
        return [SystemMessage(system)] + [(AIMessage if turn["role"] == "assistant" else HumanMessage)(turn["content"])
                                          for turn in wire(messages)]

    def _bound(self, tools, tool_choice):
        if not tools:
            return self.chat_model
        if self.native:
            return self.chat_model.bind_tools(tools, tool_choice=tool_choice)
        return self.chat_model.bind_tools(tools, tool_choice="none" if tool_choice == NO_TOOL else tool_choice)

    def _read(self, reply):
        """(text, stop_reason, model, usage, blocks) of a reply, in the names the answers are recorded with."""
        meta = reply.response_metadata
        if self.native:
            content, usage = _blocks(reply.content), meta.get("usage") or {}  # the API's own counts
            text = "".join(block["text"] for block in content if block.get("type") == "text")
            return (text, meta.get("stop_reason"), meta.get("model") or meta.get("model_name"),
                    {name: usage.get(name) or 0 for name in USAGE_FIELDS}, content)
        text = "".join(block.get("text", "") for block in _blocks(reply.content) if block.get("type") == "text")
        content = ([{"type": "text", "text": text}] if text else []) + _tool_uses(reply)
        finish = meta.get("finish_reason") or meta.get("stop_reason")
        counts = reply.usage_metadata or {}
        details = counts.get("input_token_details") or {}
        read, written = details.get("cache_read") or 0, details.get("cache_creation") or 0
        usage = {"input_tokens": max(0, (counts.get("input_tokens") or 0) - read - written),  # LangChain's holds both
                 "output_tokens": counts.get("output_tokens") or 0, "cache_creation_input_tokens": written,
                 "cache_read_input_tokens": read}
        stop = "tool_use" if reply.tool_calls else STOP_REASONS.get(finish, finish)
        return text, stop, meta.get("model_name") or meta.get("model") or self.model, usage, content

    def _ask(self, key, system, messages, tools=None, tool_choice=None, blocks=False):
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.is_file():
            return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
        model = self._bound(tools, tool_choice)
        with self._slots or nullcontext():
            started = time.perf_counter()  # the call itself, not the wait for a slot
            reply = model.invoke(self._prompt(system, messages))
        text, stop_reason, name, usage, content = self._read(reply)
        out = {"text": text, "stop_reason": stop_reason, "model": name, "usage": usage,
               "ms": round((time.perf_counter() - started) * 1000)}
        if blocks:
            out["content"] = content
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")  # two visitors may ask the same thing at once
            tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            try:
                tmp.replace(path)
            except OSError:  # the other one's copy is in place (Windows refuses to replace an open file)
                tmp.unlink(missing_ok=True)
        return {**out, "cached": False}
