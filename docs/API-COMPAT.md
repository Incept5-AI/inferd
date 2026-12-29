# vLLM / OpenAI API compatibility

inferd's HTTP front end (`backends/metal/frontend/serve.py`) aims to be a drop-in for vLLM's OpenAI-compatible server:
OpenAI SDKs, LiteLLM, LangChain and code written against vLLM's extra request fields should work unchanged. Every
documented vLLM field and endpoint is in one of three states:

- **works**: it does what vLLM does (checked on the response, not only the status code);
- **ignored**: accepted with no effect, for a documented reason (listed below);
- **rejected**: a clean OpenAI-style error (`{"error": {"message", "type", "code", "param"}}`, HTTP 400 or 501).

None of them should crash, hang or silently do something else. `backends/metal/frontend/test_vllm_compat.py` checks all of
this: with `--url` it runs against a live server and prints the table below; without it, CI runs it against the real
front end and a fake engine (`.github/workflows/host-tests.yml`).

```bash
python3 backends/metal/frontend/test_vllm_compat.py --url http://127.0.0.1:8300 [--key $INFERD_API_KEY] [--markdown out.md]
```

## Endpoints

| Endpoint | inferd |
|---|---|
| `POST /v1/chat/completions` | works (streaming and not, n choices, logprobs, tools, structured output) |
| `POST /v1/completions` | works: `prompt` as a string, a list of strings, token ids or lists of token ids; `echo`; `logprobs` (int); streaming; `guided_json` / `response_format` json_schema (constrained, no instruction added). `suffix` is rejected (400), as in vLLM. guided_choice / guided_regex are chat-only (400) |
| `GET /v1/models`, `GET /v1/models/{id}` | works: `id`, `object`, `created`, `owned_by`, `root` (the checkpoint directory's name), `parent`, `max_model_len`, `permission`. `--name a,b` serves several names (vLLM's `--served-model-name`) |
| `GET /health`, `GET`/`POST /ping` | works (503 when the engine process is gone) |
| `GET /version` | works: `{"version", "engine": "inferd"}` |
| `POST /tokenize` | works: `prompt` (+ `add_special_tokens`) or `messages` (chat template, + `tools`, `add_generation_prompt`, `continue_final_message`, `chat_template_kwargs`); returns `count`, `max_model_len`, `tokens`, `token_strs` (with `return_token_strs`) |
| `POST /detokenize` | works: `{"tokens"}` -> `{"prompt"}` |
| `GET /metrics` | works: Prometheus text, names below |
| `/v1/embeddings`, `/pooling`, `/classify`, `/score`, `/v1/score`, `/rerank`, `/v1/rerank`, `/v2/rerank`, `/v1/audio/*`, `/v1/responses`, `/v1/images/generations`, `/v1/load_lora_adapter`, `/v1/unload_lora_adapter` | rejected: 501, code `unsupported_endpoint` |
| any other path or method | rejected: 404 / 405 with an OpenAI-style error body (not FastAPI's `{"detail"}`) |

inferd's own endpoints (`/v1/contexts`, `/v1/sessions`, `/v1/cache`) are in [CONTEXTS.md](CONTEXTS.md); `GET /v1/memory`
(KV memory and the elastic KV lease, `metrics` scope) is in [SERVING.md](SERVING.md#elastic-kv-several-models-on-one-mac).

## Request fields (chat and completions)

| vLLM field | inferd |
|---|---|
| `model` | accepted with any value and echoed in the response (vLLM answers 404 for a name it does not serve; `INFERD_STRICT_MODEL=1` does the same) |
| `messages` | string or content-part content; parts `text`, `input_text`, `output_text`, `refusal` (as text), `image_url` (object or string), `input_image`, `image`; `name`; `system` and `developer` (mapped to system) roles; `tool` messages; assistant `tool_calls` (arguments as a JSON string or an object); `reasoning_content`. Audio, video and file parts: 400 |
| `max_tokens`, `max_completion_tokens` | works (default 4096 for chat, 16 for completions as in vLLM / OpenAI; vLLM's chat default is the rest of the context) |
| `temperature`, `top_p`, `top_k` (-1 or 0 = off), `seed` | works. Omitted `top_k` / `top_p` come from `generation_config.json`, as vLLM. `seed` makes a request reproducible only while the speculative block choice repeats: the self-tuning draft block (`SPEC_AUTO`) depends on load, and it changes how many random draws a sampled request consumes, so two seeded runs can diverge after some tokens (greedy output is deterministic) |
| `min_p` | works (host sampler, see the cost note) |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | works, vLLM's definitions: frequency/presence over the output tokens, repetition over prompt + output (positive logits divided, negative multiplied) |
| `logit_bias` | works (token id -> bias in [-100, 100], added to the logits) |
| `allowed_token_ids` | works: every other token is masked (vLLM). Ids must lie in the tokenizer's vocabulary (else 400) |
| `bad_words` | works, vLLM's rule: each string is tokenized as written and, when that gives a different first token of the same length, with a leading space; the last token of a sequence is masked whenever the output ends with the sequence's other tokens (the prompt does not count). At most 128 strings |
| `min_tokens` | works: stop ids are masked and stop strings are not matched until `min_tokens` tokens |
| `n` | works, up to `INFERD_MAX_N` (16): n engine requests on one prompt (the prefix cache shares it); with `seed`, choice i uses seed + i. Streaming interleaves the choices by `index`. n > 1 with structured output: 400 |
| `best_of` | equal to `n` (or absent): works. Any other value: 400 (vLLM V1 dropped it too) |
| `stop` (string or list) | works: trimmed, `finish_reason: "stop"`, `stop_reason` = the string |
| `stop_token_ids` | works: `stop_reason` = the id |
| `include_stop_str_in_output` | works |
| `ignore_eos` | works (stop ids from `stop_token_ids` still apply, as in vLLM) |
| `logprobs` + `top_logprobs` (chat), `logprobs` (int, completions) | works, up to 20: the raw target model's log-softmax (vLLM's default `raw_logprobs`), for every generated token (reasoning tokens included). Speculative requests stay speculative: each token's logprob comes from its verify row (they agree with plain decoding's to ~0.01 nats). Streaming chunks carry the logprobs of the tokens they release |
| `prompt_logprobs` | rejected (400): the engine computes logits for a prompt's last position only, and positions served from the prefix cache are never recomputed (logits for every prompt row would cost a vocabulary-wide head per row, ~0.5 MB each on the 27B) |
| `return_tokens_as_token_ids` | works: logprobs token strings are `token_id:<id>` |
| `return_token_ids` (vLLM >= 0.10.2) | works: `token_ids` per choice (streaming: per chunk), `prompt_token_ids` (chat: top level and in the first chunk; completions: per choice) |
| `use_beam_search`, `length_penalty` (other than 1), `early_stopping` | rejected (400): no beam search |
| `logits_processors` | rejected (400) when non-empty: no custom processors (the built-in ones above are supported) |
| `skip_special_tokens` | `true` (given explicitly) works: special tokens other than the reasoning and tool-call markers are left out of the text (token counts, logprobs and stops are unchanged). Absent or `false`: the text keeps them, as before; this equals vLLM's default output whenever the model emits no special token outside the stop ids (the stop ids never reach the text) |
| `spaces_between_special_tokens` | ignored: it changes nothing with a fast (Rust) tokenizer, in vLLM too |
| `stream`, `stream_options.include_usage`, `stream_options.continuous_usage_stats` | works (usage in every chunk with the latter) |
| `response_format` `text` / `json_object` / `json_schema` (`strict`) | works (chat: an instruction plus validation and retries, constrained decoding when `strict`; [FEATURES.md](FEATURES.md)) |
| `guided_json`, `structured_outputs.json` (vLLM >= 0.10), `structured_outputs.json_object` | works: as `response_format` json_schema with `strict: true` (constrained) |
| `guided_choice`, `structured_outputs.choice` | works (chat): decoded under a JSON `enum` schema and unquoted, so `content` is exactly one of the choices |
| `guided_regex`, `structured_outputs.regex` | works (chat) for the grammar's regex subset: decoded as an anchored JSON string pattern and unquoted. A pattern outside the subset is 400 |
| `guided_grammar`, `structured_outputs.grammar`, `structural_tag` | rejected (400): no context-free grammars |
| `guided_decoding_backend`, `guided_whitespace_pattern`, `structured_outputs.backend` / `disable_*` / `whitespace_pattern` | ignored |
| `tools`, `tool_choice` `auto` / `none` / `required` / named | works. `none`: tool markup stays text, no `tool_calls`. `required` / named: the reply is forced to open with the call's markup (thinking off for that request); named returns exactly one call to that function. DGX Spark front end of Qwen4-35B-A3B, Flash-Next and DeepSeek (NemoChonk on a Spark runs the front end described here): `none` as here since 0.8.1 (0.8.0 ignored it); `required` / named are not enforced there yet |
| `parallel_tool_calls: false` | works: the first call only (the DGX Spark front end since 0.8.1). Not a boolean: 400 |
| `chat_template` | rejected (400) unless the server runs with `INFERD_TRUST_REQUEST_CHAT_TEMPLATE=1` (vLLM's `--trust-request-chat-template`) |
| `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`, others) | works (passed to the template) |
| `thinking_budget` (inferd; top level or under `inferd`) | works (chat, 0.8.1): caps the reply's thinking. See "Thinking budget" below |
| `add_generation_prompt`, `continue_final_message` | works (text prompts; with images: 400) |
| `echo` | works: chat prepends the last message when it is the assistant's; completions prepends the prompt |
| `documents` | works (passed to the template; Qwen3.x templates do not use them) |
| `user`, `metadata` | ignored (accepted) |
| `request_id`, `X-Request-Id` header | works: the response id is `chatcmpl-<id>` / `cmpl-<id>` (the body field wins), and the header is echoed back |
| `priority` | accepted with **inferd's** meaning: -10..10, higher is kept longer when the KV pool runs dry (vLLM: lower is scheduled first, and only with `--scheduling-policy priority`) |
| `truncate_prompt_tokens` | works: keeps the last k prompt tokens (-1: the model's limit); 400 for prompts with images or a saved context |
| `cache_salt` | rejected (400): the prefix cache is shared by every request (one trusted user, README "Security and limits"); `"cache": "drop"` keeps a request out of it |
| `lora_request` | rejected (400) |
| unknown fields | ignored, as vLLM |

**Every engine honours the same set.** The logits processing above and `logprobs` are one implementation
(`src/core/logits_proc.h`) shared by the core engine (Qwen3.x incl. Flash-Next, Qwen4-35B-A3B) and the model servers of
DeepSeek V4.1 and Inkling; an engine that cannot honour a field answers 400, never ignores it.
Before 25 Nov the GLM-5.3-Flash, DeepSeek and Hy4 servers silently ignored all of them, and the DeepSeek server
ignored `json_schema` (structured output came back unconstrained).

**Cost of logits processing.** `min_p`, the three penalties, `logit_bias`, `min_tokens`, `allowed_token_ids` and
`bad_words` change each token's
distribution with state the GPU's speculative sampler cannot see inside a block, so a request that uses any of them
(with a value that changes something) decodes one token per step on the engine's host sampler, never speculated: for
one stream that is roughly the plain-decode speed (no drafter gain). Other requests are unaffected (`src/core/scheduler.h`,
`Request::processed`). `logprobs` keeps speculation on the core engine; it switches off token-tree verification for
that request (chains only) and costs a host pass over the vocabulary per token. **DGX Spark engine:** these fields do
not switch drafting off there: such a request is scheduled as a sampled one and keeps speculating, with its drafts
verified like any other (`backends/cuda/engine/src/scheduler.h`, `Req::sampled()`), so it keeps the drafter gain and
its reply can differ from undrafted decoding as described in [PRESETS.md](PRESETS.md). On the DeepSeek and
Inkling servers a `logprobs` request also takes the host path (no GPU picks, pipelining or drafts for it).

## Thinking budget

`"thinking_budget": N` (chat; top level or under `"inferd"`) limits how long a thinking reply reasons before it must
answer. Measured in the thinkstop study (19 Dec 2026, HLE-lite, 173 items, paired against no budget): Qwen4-35B-A3B at
effort low with a 64k `max_tokens` scored 76 / 173 against 68 with a budget of 32k (p 0.008, 36% fewer tokens);
NemoChonk-Nano at max effort 95 against 91 with 32k (not significant, 36% fewer tokens); DeepSeek V4.1 Flash at low gained
nothing. Budgets under about 8k cost accuracy on every model.

- `N > 0`: the reply may think for at most N tokens. `N < 0`: its thinking is cut once the reply is within |N| tokens of
  **this request's end**, min(the model's context, prompt + `max_tokens`, `max_context`): `-2048` cuts 2,048 tokens before
  the end. `0` or absent: off; the request is exactly what it was without the field. Strings `"2k"`, `"-2k"`, `"1.5k"`
  (k = 1,024) are accepted; anything else is 400.
- At the cut the engine appends "\n\nI have to give my final answer now.\n" and the model's own end-of-thinking token
  (`</think>`, NemoChonk's `[/THINK]`) to the same sequence and the model continues into its answer: no second request,
  no re-prefill. A reply whose thinking ends before the budget is unchanged.
- **Room for the answer:** the cut never comes later than `INFERD_THINKING_ANSWER_MIN` tokens (default 1,024; front-end
  environment) plus the bridge before the end, whatever N says. A budget larger than that, or a negative offset smaller
  than it, cuts there instead; a request too short for any thinking and that much answer is cut at once. Code needs far
  more room than a multiple-choice answer: in the study, 16k after the cut was the minimum for whole programs, so give
  coding requests an offset of at least `-16k`.
- Ignored, with no error, when thinking is off, the model has no thinking block, or the reply continues a message
  (`continue_final_message`, `add_generation_prompt: false`). `/v1/completions` ignores it (no thinking split there).
- Reported only when the budget applies: `usage.completion_tokens_details.reasoning_tokens` (the reasoning, its end token
  included) and `inferd.thinking_budget` (`budget`, `cut_at` = the output index of the first forced token, `fired`,
  `reasoning_tokens`; a list over choices, and on the final chunk of a stream).
- **Cost:** on the Mac engines a budgeted request decodes on the host sampler, one token per step (as logits processing
  does, below), so one stream loses its drafter gain. The DGX Spark engine of Qwen4-35B-A3B and DeepSeek V4.1 forces
  the tokens with a logit bias on the verify rows and keeps drafting.

## Response shape

- `id`, `object` (`chat.completion` / `chat.completion.chunk` / `text_completion`), `created`, `model`,
  `system_fingerprint` (null), `choices`, `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`,
  `prompt_tokens_details.cached_tokens`; `completion_tokens` follows vLLM's `len(output.token_ids)`: the EOS or
  `stop_token_ids` token that ended a reply counts though its text is not shown, a stop string counts every token up to
  the one that completed it, `length` is `max_tokens`; streamed `continuous_usage_stats` end on the same number), plus inferd's `inferd.sampling` (the effective sampling settings; with logits
  processing, `processing` names the fields applied, which also means the request decoded on the host sampler).
- `choices[]`: `index`, `message` (`role`, `content`, `tool_calls`, `reasoning_content` and vLLM's newer `reasoning`
  alias when thinking is on), `logprobs` (null unless asked), `finish_reason` (`stop`, `length`, `tool_calls`),
  `stop_reason` (null, the stop string or the stop token id).
- Streams: a first chunk with `{"role": "assistant", "content": ""}`, content / reasoning / tool-call deltas, a
  chunk with `finish_reason` and `stop_reason`, the usage chunk when asked, then `data: [DONE]`. An engine failure after
  the stream has started is a `data: {"error": ...}` event followed by `[DONE]`. After `INFERD_SSE_KEEPALIVE` seconds
  (default 15, 0 off) without an event (queueing, a long prefill), the stream sends an SSE comment `: keep-alive`.
  A client that stops reading (the connection open, nothing read) is cut off: after `INFERD_CLIENT_STALL` seconds
  (default 300, 0 off) with its events unread, or `INFERD_EVENT_QUEUE` unread events, the request is cancelled and
  its stream ends with an error event.
- Reasoning: `reasoning_content` ends at the model's `</think>`; one quoted inside inline code (`` `</think>` ``, the
  span closed before the paragraph ends and within 400 characters) stays reasoning. A span left open at a blank line,
  past those 400 characters or at the end of the reply does not hide the marker, so a stray backtick cannot turn the
  answer into reasoning (it delays the stream by at most that much).
- Tool calls stream as OpenAI deltas while they are generated: the first delta for a call carries `index`, `id`,
  `type` and `function.name` (arguments `""`), later ones `function.arguments` pieces; string parameters stream as
  they are written, other parameters arrive whole when complete. The arguments concatenate to the same JSON string as
  the non-streamed `tool_calls`. A reply cut off by `max_tokens` inside a call ends with `finish_reason: "length"`, and
  the call is never returned as an executable call or as content: its streamed arguments never close (they do not
  parse as JSON), the non-streamed reply leaves it out of `tool_calls`, and the choice (streamed: the final chunk)
  carries `inferd.incomplete_tool_call` (`index`, `id`, `name`, `finish_reason`; non-streamed also the partial
  `arguments`). Content is the text before the call. The markup parsed is the served model's own (picked from its chat
  template): Qwen's `<tool_call><function=...>`, GLM-5.3's `<tool_call>NAME<arg_key>...</arg_key><arg_value>...`
  and DeepSeek V4.1's DSML `<｜DSML｜ calls>` blocks (before 0.5.3, GLM and DeepSeek calls came back as text).
- Errors: `{"error": {"message", "type", "code", "param"}}`; 400 malformed, 404 unknown path or model (strict), 413
  oversized, 422 structured output that never validated, 501 unsupported endpoint, 503 overloaded or engine gone
  (`Retry-After`), 504 engine silent past `INFERD_EVENT_TIMEOUT`.

## Metrics (`GET /metrics`)

vLLM's names under an `inferd:` prefix, label `model_name`. From the engine's stats at scrape time:
`inferd:num_requests_running`, `inferd:num_requests_waiting`, `inferd:kv_cache_usage_perc` (blocks held by running
sequences), `inferd:kv_cache_cached_perc` (blocks holding only cached prefixes), `inferd:num_preemptions_total`. From
the front end (per finished engine request, so n choices count n times): `inferd:prompt_tokens_total`,
`inferd:generation_tokens_total`, `inferd:prefix_cache_queries_total`, `inferd:prefix_cache_hits_total`,
`inferd:request_success_total{finished_reason}`, and the histograms `inferd:time_to_first_token_seconds` and
`inferd:e2e_request_latency_seconds` (vLLM's buckets). Counters reset when the front end restarts.

Under elastic KV only (`ELASTIC_KV`, 0.5.6; inferd's own, not vLLM's): the gauges `inferd:kv_budget_bytes` (the shared
budget), `inferd:kv_min_bytes`, `inferd:kv_committed_bytes`, `inferd:kv_active_bytes`, `inferd:kv_cached_bytes`,
`inferd:kv_reclaimable_bytes` (free or cold) and `inferd:kv_wanted_bytes`, and the counters `inferd:kv_grow_total`,
`inferd:kv_reclaim_total{reason="empty"|"cold"}`, `inferd:kv_grow_denied_total` and
`inferd:prefix_recomputed_tokens_total`.

## Probe results

Live run, Qwen3.8-27B 4-bit + DFlash2 on an M5 Max, 5 November 2026 (`--url`, 78 items). Before (main at 19805b9): 21 works, 36 ignored, 2 rejected, 19 broken. After: 60 works, 4 ignored, 14 rejected, 0 broken. "Broken" before was mostly a missing endpoint answered with FastAPI's `{"detail": "Not Found"}` instead of an OpenAI error. Seeded sampling is reproducible over short outputs only (see `seed` above); the probe accepts either result for it.

| Item | Before (19805b9) | After | Notes (after) |
|---|---|---|---|
| POST /v1/chat/completions | ignored | works |  |
| chat stream (SSE shape, [DONE], role chunk) | ignored | works |  |
| stream_options.include_usage | works | works |  |
| stream_options.continuous_usage_stats | ignored | works |  |
| POST /v1/completions (string) | broken | works |  |
| POST /v1/completions (array of strings) | broken | works |  |
| POST /v1/completions (token ids) | broken | works |  |
| POST /v1/completions echo | broken | works |  |
| POST /v1/completions suffix | broken | rejected | 400: suffix: suffix (fill-in-the-middle) is not supported, as in vLLM |
| POST /v1/completions stream | broken | works |  |
| GET /v1/models | ignored | works |  |
| GET /health | works | works |  |
| GET /ping | broken | works |  |
| GET /version | broken | works |  |
| POST /tokenize + /detokenize | broken | works |  |
| GET /metrics | broken | works |  |
| POST /v1/embeddings | broken | rejected | 501: /v1/embeddings: embeddings is not supported by inferd (a generative chat model server); se |
| POST /v1/score | broken | rejected | 501: /v1/score: scoring is not supported by inferd (a generative chat model server); see docs/A |
| POST /v1/rerank | broken | rejected | 501: /v1/rerank: reranking is not supported by inferd (a generative chat model server); see doc |
| POST /rerank | broken | rejected | 501: /rerank: reranking is not supported by inferd (a generative chat model server); see docs/A |
| POST /v1/audio/transcriptions | broken | rejected | 501: /v1/audio/transcriptions: audio is not supported by inferd (a generative chat model server |
| POST /v1/responses | broken | rejected | 501: /v1/responses: the Responses API is not supported by inferd (a generative chat model serve |
| GET /v1/nonexistent | broken | rejected | 404: GET /v1/nonexistent: Not Found |
| model (any name) | works | works | accepted (vLLM: 404 unless a served name; INFERD_STRICT_MODEL=1) |
| messages: content parts (text) | works | works |  |
| messages: input_text parts | works | works |  |
| messages: name, system | works | works |  |
| messages: developer role | rejected | works |  |
| messages: assistant tool_calls + tool result | works | works |  |
| content part audio | rejected | rejected | 400: messages[0].content[0].type: content parts of type 'input_audio' are not supported (text, |
| max_tokens | works | works |  |
| max_completion_tokens | works | works |  |
| temperature / top_p / top_k / seed (reproducible) | works | works |  |
| min_p | ignored | works |  |
| n (> 1) | ignored | works |  |
| n (> 1) streaming | ignored | works |  |
| best_of = n | ignored | works |  |
| best_of > n | ignored | rejected | 400: best_of: best_of different from n is not supported (as in vLLM V1); leave it out |
| stop (string / array) | works | works |  |
| include_stop_str_in_output | works | works |  |
| stop_token_ids | ignored | works | stop_reason 20 |
| ignore_eos | works | works |  |
| min_tokens | ignored | works |  |
| presence_penalty | ignored | works |  |
| frequency_penalty | ignored | works |  |
| repetition_penalty | ignored | works |  |
| logit_bias | ignored | works |  |
| logprobs + top_logprobs (chat) | ignored | works |  |
| logprobs (chat, streaming) | ignored | works |  |
| logprobs (completions, int) | broken | works |  |
| prompt_logprobs | broken | rejected | 400: prompt_logprobs: prompt logprobs are not supported (inferd keeps no logits for prompt posi |
| skip_special_tokens | ignored | ignored | accepted; stop tokens never reach the text either way |
| spaces_between_special_tokens | ignored | ignored | accepted |
| response_format text | works | works |  |
| response_format json_object | works | works |  |
| response_format json_schema strict | works | works |  |
| guided_json | ignored | works |  |
| structured_outputs.json (vLLM >= 0.10) | ignored | works |  |
| guided_choice | ignored | works |  |
| guided_regex | ignored | works |  |
| guided_grammar | ignored | rejected | 400: guided_grammar: context-free grammars are not supported (JSON Schema, regex and choice are |
| tools + tool_choice auto | works | works |  |
| tool_choice none | ignored | works |  |
| tool_choice required | ignored | works |  |
| tool_choice named function | ignored | works |  |
| parallel_tool_calls false | ignored | works |  |
| chat_template (request) | ignored | rejected | 400: chat_template: request chat templates are refused (as vLLM without --trust-request-chat-te |
| chat_template_kwargs enable_thinking / reasoning_content | works | works |  |
| add_generation_prompt false + continue_final_message | ignored | works |  |
| echo (chat) | ignored | works |  |
| documents | works | works |  |
| user | ignored | ignored | accepted |
| metadata | ignored | ignored | accepted |
| request_id / X-Request-Id | ignored | works |  |
| priority | works | works | inferd semantics: higher = kept on preemption |
| truncate_prompt_tokens | ignored | works |  |
| cache_salt | ignored | rejected | 400: cache_salt: not supported: inferd's prefix cache is shared by every request (one trusted u |
| error object shape (bad request) | works | works |  |
