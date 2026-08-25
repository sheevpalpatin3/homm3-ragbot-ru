"""What the tests' fake models share: an Anthropic SDK client as ChatAnthropic calls it.

LLM(client=...) sends through it in place of the network, so a test still sees the request the API would get
(`system`, `messages`, `tools`, ...) and answers with a real `anthropic.types.Message`.
"""
from types import SimpleNamespace
from typing import Any

from anthropic.types import Message
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

USAGE = {"input_tokens": 100, "output_tokens": 20, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def message(content, model, stop_reason="end_turn"):
    """A reply of the API: content is a text or a list of blocks ({"type": "text" | "tool_use", ...})."""
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
    return Message.model_validate({"id": "msg_test", "type": "message", "role": "assistant", "model": model,
                                   "content": blocks, "stop_reason": stop_reason, "stop_sequence": None,
                                   "usage": USAGE})


def sdk_messages(create):
    """`client.messages` over a function create(**request) -> Message: ChatAnthropic asks for the raw response."""
    raw = SimpleNamespace(create=lambda **request: SimpleNamespace(parse=lambda: create(**request)))
    return SimpleNamespace(create=create, with_raw_response=raw)


class PlainChat(BaseChatModel):
    """A chat model of no provider we know: plain LangChain messages in, an AIMessage with tool calls out.

    turns: a text, or a list of tool inputs (a search each), per call; seen: what each call got,
    {"messages", "tools", "tool_choice"}.
    """
    turns: list[Any]
    seen: list[Any] = []

    @property
    def _llm_type(self):
        return "plain"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tools=tools, tool_choice=tool_choice, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append({"messages": list(messages), "tools": kwargs.get("tools"),
                          "tool_choice": kwargs.get("tool_choice")})
        turn = self.turns.pop(0)
        usage = {"input_tokens": 130, "output_tokens": 20, "total_tokens": 150,
                 "input_token_details": {"cache_read": 30}}
        if isinstance(turn, str):
            reply = AIMessage(content=turn, response_metadata={"finish_reason": "stop"}, usage_metadata=usage)
        else:
            calls = [{"name": "search", "args": args, "id": f"call{len(self.seen)}{i}", "type": "tool_call"}
                     for i, args in enumerate(turn)]
            reply = AIMessage(content="", tool_calls=calls, response_metadata={"finish_reason": "tool_calls"},
                              usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=reply)])
