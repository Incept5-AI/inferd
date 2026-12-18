#!/usr/bin/env python3
"""Generate templates/nemochonk.jinja and testdata/nemochonk_golden.json with mistral-common 1.13.1 (library code only;
tekken.json is read as data). Run in a venv that has mistral-common==1.13.1:
  python nemochonk_golden_gen.py <model dir with tekken.json> <frontend dir>
Each golden case: {name, messages, tools, kwargs (reasoning_effort ...), ids} where ids = encode_chat_completion(...).tokens
(a prompt: the model's reply starts after the final [/INST] / [/TOOL_RESULTS])."""
import json
import sys

from mistral_common.integrations.chat_templates.chat_templates import convert_tokenizer_to_chat_template
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

model, fe = sys.argv[1], sys.argv[2]
T = f"{model}/tekken.json"
tpl = convert_tokenizer_to_chat_template(T, use_special_token_variables=False)
hdr = ("{#- Generated with mistral-common 1.13.1:\n"
       "    convert_tokenizer_to_chat_template('tekken.json' of mistralai/NemoChonk-Nano-95B-A7B-Preview, use_special_token_variables=False)\n"
       "    (tokenizer v15: thinking_support, image_support auto-detected, reasoning_effort low/high/max, default high). Unmodified body. #}\n")
open(f"{fe}/templates/nemochonk.jinja", "w").write(hdr + tpl)

tk = MistralTokenizer.from_file(T)
U = lambda t: {"role": "user", "content": t}
A = lambda t, **k: {"role": "assistant", "content": t, **k}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                           "unit": {"type": "string", "enum": ["c", "f"]}},
                         "required": ["city"]}}}]
cases = []


def add(name, messages, tools=None, **kw):
    req = {"messages": messages, **({"tools": tools} if tools else {}), **kw}
    r = ChatCompletionRequest.from_openai(**req)
    ids = tk.encode_chat_completion(r).tokens
    cases.append({"name": name, "messages": messages, "tools": tools, "kwargs": kw, "ids": ids})


m1 = [U("What is the capital of France?")]
add("user_unset", m1)
for e in ("low", "high", "max"):
    add(f"user_{e}", m1, reasoning_effort=e)
add("system_user", [{"role": "system", "content": "You are terse."}, U("Hi there, ünïcode ✓")], reasoning_effort="low")
conv = [U("Hello"), A("Hi! How can I help?"), U("Tell me a joke."), A("Why did the chicken cross the road?"), U("Why?")]
add("three_turn", conv)
add("three_turn_max", conv, reasoning_effort="max")
conv_t = [U("Hello"), A([{"type": "thinking", "thinking": "The user greets me."}, {"type": "text", "text": "Hi!"}]),
          U("2+2?"), A([{"type": "thinking", "thinking": "Simple arithmetic."}, {"type": "text", "text": "4"}]), U("And 3+3?")]
add("three_turn_thinking_chunks", conv_t, reasoning_effort="high")
add("tools_user", [U("Weather in Paris?")], tools=TOOLS)
call = {"role": "assistant", "content": None, "tool_calls": [{"id": "abc123xyz", "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "unit": "c"})}}]}
res = {"role": "tool", "tool_call_id": "abc123xyz", "name": "get_weather", "content": json.dumps({"temp": 21, "sky": "clear"})}
add("tool_roundtrip", [U("Weather in Paris?"), call, res], tools=TOOLS, reasoning_effort="high")
add("tool_roundtrip_followup", [U("Weather in Paris?"), call, res, A("It is 21 C and clear."), U("Thanks, and tomorrow?")],
    tools=TOOLS, reasoning_effort="low")
json.dump({"generator": "mistral-common 1.13.1 MistralTokenizer.from_file(tekken.json).encode_chat_completion", "cases": cases},
          open(f"{fe}/testdata/nemochonk_golden.json", "w"), ensure_ascii=False, indent=1)
print(len(cases), "cases")
