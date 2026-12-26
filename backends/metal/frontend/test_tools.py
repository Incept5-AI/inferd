# Tool-call parsing and stop strings in serve.py, on canned model text (stdlib unittest; no engine, no model needed).
#   python3 frontend/test_tools.py
# serve.py parses argv and loads a tokenizer at import, so the tool helpers are lifted out of its source with ast.
import ast, json, math, os, re, unittest, uuid

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve.py")
_WANT = {"TOOL_OPEN", "_TOOL_RE", "_PARAM_RE", "_param_types", "_param_type", "_schema_types", "_json_type", "_coerce_param", "parse_tool_calls", "_template_messages",
         "parse_stop", "_first_stop", "cut_at_stop", "StopMatcher", "_held", "ToolDialect", "_DSML", "TOOL_DIALECTS", "tool_dialect", "ToolStream"}
_tree = ast.parse(open(_SRC).read())
_nodes = [n for n in _tree.body if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in _WANT)
          or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in _WANT for t in n.targets))]
ns = {"re": re, "json": json, "uuid": uuid, "ast": ast, "math": math}
exec(compile(ast.Module(body=_nodes, type_ignores=[]), _SRC, "exec"), ns)
parse, template_messages = ns["parse_tool_calls"], ns["_template_messages"]
parse_stop, cut_at_stop, StopMatcher = ns["parse_stop"], ns["cut_at_stop"], ns["StopMatcher"]
ToolStream = ns["ToolStream"]

TOOLS = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {
    "query": {"type": "string"}, "limit": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "shell", "parameters": {"type": "object", "properties": {
             "command": {"type": "string"}}}}}]


class ToolCalls(unittest.TestCase):
    def test_typed_parameters_the_model_writes_python_style(self):  # urgent "True" arrived as the string "True"
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
            "urgent": {"type": "boolean"}, "n": {"type": "integer"}, "x": {"type": "number"}, "xs": {"type": "array"},
            "o": {"type": "object"}, "s": {"type": "string"}}}}}]
        text = "<tool_call>\n<function=f>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in (
            ("urgent", "True"), ("n", "3.0"), ("x", "2"), ("xs", "['a', 'b']"), ("o", "{'k': None}"), ("s", "True"))) + \
            "</function>\n</tool_call>"
        args = json.loads(parse(text, tools)[1][0]["function"]["arguments"])
        self.assertEqual(args, {"urgent": True, "n": 3, "x": 2, "xs": ["a", "b"], "o": {"k": None}, "s": "True"})
        self.assertIs(args["urgent"], True)
        self.assertIsInstance(args["n"], int)
        for inf in ("Infinity", "1e999", "-Infinity"):  # int(inf) raised OverflowError out of the reply parser
            self.assertEqual(ns["_coerce_param"](inf, "integer"), float(inf))
        for w in ((1,), (5,), (len(text),)):  # the streamed arguments (what the server returns) agree, at every width
            _, calls, _, _ = run_stream(text, tools, w)
            self.assertEqual(json.loads(calls[0][2]), args, w)

    def test_optional_and_union_types(self):  # Optional[str] is anyOf string, null: "123" and "1.10" came out as numbers
        opt = {"anyOf": [{"type": "string"}, {"type": "null"}]}
        optint = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        union = {"anyOf": [{"type": "string"}, {"type": "array"}]}
        cases = [(opt, "123", "123"), (opt, "1.10", "1.10"), (opt, '{"x": 1}', '{"x": 1}'), (opt, "null", None), (opt, "None", None),
                 ({"type": ["string", "null"]}, "true", "true"), ({"enum": ["1", "2"]}, "1", "1"), ({"$ref": "#/$defs/s"}, "12", "12"),
                 (optint, "12", 12), (optint, "None", None), (union, '["a"]', ["a"]), (union, "12", "12"),
                 ({"anyOf": [{"type": "boolean"}, {"type": "null"}]}, "True", True), ({"type": ["number", "string"]}, "12", 12), ({}, "12", 12)]
        for schema, text, want in cases:
            tools = [{"type": "function", "function": {"name": "f", "parameters": {
                "type": "object", "properties": {"a": schema}, "$defs": {"s": {"type": "string"}}}}}]
            call = f"<tool_call>\n<function=f>\n<parameter=a>\n{text}\n</parameter>\n</function>\n</tool_call>"
            got = [json.loads(parse(call, tools)[1][0]["function"]["arguments"])] + \
                [json.loads(run_stream(call, tools, (w,))[1][0][2]) for w in (1, 7, len(call))]
            self.assertEqual(got, [{"a": want}] * 4, (schema, text))

    def test_plain_text_untouched(self):
        self.assertEqual(parse("Paris is the capital of France.", TOOLS), ("Paris is the capital of France.", []))

    def test_single_call(self):
        text = "<tool_call>\n<function=web_search>\n<parameter=query>\nqwen 3.8 release\n</parameter>\n" \
               "<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>"
        content, calls = parse(text, TOOLS)
        self.assertIsNone(content)
        self.assertEqual(len(calls), 1)
        c = calls[0]
        self.assertEqual(c["type"], "function")
        self.assertTrue(c["id"].startswith("call_"))
        self.assertEqual(c["function"]["name"], "web_search")
        self.assertIsInstance(c["function"]["arguments"], str)  # OpenAI: a JSON string
        self.assertEqual(json.loads(c["function"]["arguments"]), {"query": "qwen 3.8 release", "limit": 3})

    def test_string_param_stays_string(self):  # "42" is a string because the schema says so
        text = "<tool_call>\n<function=web_search>\n<parameter=query>\n42\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(json.loads(parse(text, TOOLS)[1][0]["function"]["arguments"]), {"query": "42"})

    def test_content_before_and_two_calls(self):
        text = "Let me look.\n\n<tool_call>\n<function=shell>\n<parameter=command>\nls -la\n</parameter>\n" \
               "</function>\n</tool_call>\n<tool_call>\n<function=shell>\n<parameter=command>\ndf -h\n" \
               "</parameter>\n</function>\n</tool_call>"
        content, calls = parse(text, TOOLS)
        self.assertEqual(content, "Let me look.")
        self.assertEqual([json.loads(c["function"]["arguments"])["command"] for c in calls], ["ls -la", "df -h"])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])

    def test_multiline_value_and_unknown_tool(self):
        text = "<tool_call>\n<function=write>\n<parameter=body>\nline 1\nline 2\n</parameter>\n" \
               "<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n</tool_call>"
        args = json.loads(parse(text, TOOLS)[1][0]["function"]["arguments"])
        self.assertEqual(args, {"body": "line 1\nline 2", "opts": {"a": [1, 2]}})

    def test_no_closing_tool_call_tag(self):  # generation stopped right after </function>
        text = "<tool_call>\n<function=shell>\n<parameter=command>\npwd\n</parameter>\n</function>"
        self.assertEqual(parse(text, TOOLS)[1][0]["function"]["name"], "shell")

    def test_malformed_left_as_text(self):
        text = "I would call <tool_call> but"
        self.assertEqual(parse(text, TOOLS), (text, []))

    def test_history_arguments_decoded_for_template(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "shell", "arguments": "{\"command\": \"pwd\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "/tmp"}]
        out = template_messages(msgs)
        self.assertEqual(out[1]["tool_calls"][0]["function"]["arguments"], {"command": "pwd"})
        self.assertEqual(out[1]["content"], "")
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], "{\"command\": \"pwd\"}")  # not mutated
        self.assertIs(out[2], msgs[2])


def stream(pieces, stops, keep=False):
    """Feed pieces through a StopMatcher as the server does: -> (emitted text, stopped, pieces consumed)."""
    sm, out = StopMatcher(stops, keep), []
    for n, p in enumerate(pieces, 1):
        t, hit = sm.feed(p)
        out.append(t)
        if hit:
            return "".join(out), True, n
    out.append(sm.flush())
    return "".join(out), False, len(pieces)


class StopStrings(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_stop(None), [])
        self.assertEqual(parse_stop("END"), ["END"])
        self.assertEqual(parse_stop(["a", "", "bc"]), ["a", "bc"])  # empty strings are ignored
        for bad in (3, ["a", 1], {"s": "a"}):
            with self.assertRaises(ValueError):
                parse_stop(bad)

    def test_cut(self):
        self.assertEqual(cut_at_stop("one, two, three", [", t"]), ("one", True))
        self.assertEqual(cut_at_stop("one, two", ["two", "one"]), ("", True))  # earliest wins
        self.assertEqual(cut_at_stop("abc", ["x"]), ("abc", False))
        self.assertEqual(cut_at_stop("a\n\nb", ["\n", "\n\n"], keep=True), ("a\n\n", True))  # same start: longest

    def test_stop_inside_one_piece(self):
        self.assertEqual(stream(["1, 2, 3, 4, 5"], ["4"]), ("1, 2, 3, ", True, 1))

    def test_stop_straddles_pieces(self):  # "###" arrives as "#", "##": nothing of it may be emitted
        text, hit, n = stream(["Answer: 42", "\n#", "## Next section"], ["###"])
        self.assertEqual((text, hit, n), ("Answer: 42\n", True, 3))

    def test_held_prefix_released(self):  # a partial match that does not complete goes out unchanged
        self.assertEqual(stream(["x <", "/b", "> y"], ["</a>"]), ("x </b> y", False, 3))
        sm = StopMatcher(["</a>"])
        self.assertEqual(sm.feed("x </"), ("x ", False))  # "</" is held back
        self.assertEqual(sm.flush(), "</")  # end of generation: the held text is released

    def test_keep_and_multi(self):
        self.assertEqual(stream(["a b ", "STOP c"], ["STOP", "END"], keep=True), ("a b STOP", True, 2))
        self.assertEqual(stream(["x EN", "D y STOP"], ["STOP", "END"]), ("x ", True, 2))

    def test_after_stop_nothing(self):
        sm = StopMatcher(["."])
        self.assertEqual(sm.feed("Hi. More"), ("Hi", True))
        self.assertEqual(sm.feed("text"), ("", True))

    def test_unicode(self):
        self.assertEqual(stream(["日本", "語。次", "の文"], ["。"]), ("日本語", True, 2))


WRITE = [{"type": "function", "function": {"name": "Write", "parameters": {"type": "object", "properties": {
    "file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"]}}},
         {"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {
             "path": {"type": "string"}, "edits": {"type": "array"}, "n": {"type": "integer"}}}}}]


def run_stream(text, tools, widths=(1,), only=None, one=False):
    """Feed text through ToolStream in slices; -> (content, {index: [id, name, arguments]}, events, stream)."""
    ts, evs, i, k = ToolStream(tools, only, one), [], 0, 0
    while i < len(text):
        j = i + widths[k % len(widths)]
        evs += ts.feed(text[i:j])
        i, k = j, k + 1
    evs += ts.finish()
    calls = {}
    for e in evs:
        if e[0] == "call":
            calls[e[1]] = [e[2], e[3], ""]
        elif e[0] == "args":
            calls[e[1]][2] += e[2]
    return "".join(e[1] for e in evs if e[0] == "content"), calls, evs, ts


class StreamedToolCalls(unittest.TestCase):
    """Issue #12: tool calls stream as OpenAI argument deltas; a call cut off by max_tokens is reported, not text."""
    SAMPLES = [
        "<tool_call>\n<function=web_search>\n<parameter=query>\nqwen 3.8 release\n</parameter>\n"
        "<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>",
        "Let me look.\n\n<tool_call>\n<function=shell>\n<parameter=command>\nls -la\n</parameter>\n</function>\n"
        "</tool_call>\n<tool_call>\n<function=shell>\n<parameter=command>\ndf -h\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=write>\n<parameter=body>\nline 1\nline 2\n</parameter>\n"
        "<parameter=opts>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=shell>\n<parameter=command>\npwd\n</parameter>\n</function>",
        "<tool_call>\n<function=Write>\n<parameter=file_path>\n/tmp/a.py\n</parameter>\n<parameter=content>\n"
        "print(\"</param\")\n\n# \u00e9 \\\\ \\t tab\n\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=edit>\n<parameter=edits>\n[{\"old\": \"a\", \"new\": \"b\"}]\n</parameter>\n"
        "<parameter=n>\n2\n</parameter>\n<parameter=path>\n42\n</parameter>\n</function>\n</tool_call>",
        "<tool_call><function=noargs></function></tool_call>",
    ]

    def test_same_calls_as_parse(self):  # every width: the streamed arguments are parse_tool_calls' JSON, byte for byte
        tools = TOOLS + WRITE
        for text in self.SAMPLES:
            want_c, want = parse(text, tools)
            for w in ((1,), (2,), (7,), (3, 1, 11), (len(text),)):
                content, calls, _, ts = run_stream(text, tools, w)
                self.assertEqual([(c[1], c[2]) for _, c in sorted(calls.items())],
                                 [(c["function"]["name"], c["function"]["arguments"]) for c in want], (text, w))
                self.assertEqual(content.strip() or None, want_c, (text, w))
                self.assertEqual([c["function"]["arguments"] for c in ts.calls], [c[2] for _, c in sorted(calls.items())])
                self.assertIsNone(ts.incomplete)

    def test_long_string_argument_streams(self):  # a 60k-character file: bytes go out while it is generated
        body = "x = 1\n" * 10000
        text = f"<tool_call>\n<function=Write>\n<parameter=file_path>\n/a.py\n</parameter>\n<parameter=content>\n{body}"
        ts, sent = ToolStream(WRITE), 0
        for i in range(0, len(text), 16):
            for e in ts.feed(text[i:i + 16]):
                if e[0] == "args":
                    sent += len(e[2])
        self.assertGreater(sent, len(body))  # all but a held "\n</parameter>" prefix, JSON-escaped (\n -> \\n)

    def test_cut_off_mid_argument(self):  # finish_reason length inside <parameter=content>
        text = "Writing it now.\n<tool_call>\n<function=Write>\n<parameter=file_path>\n/a.py\n</parameter>\n" \
               "<parameter=content>\npartial text"
        for w in ((1,), (5,), (len(text),)):
            content, calls, _, ts = run_stream(text, WRITE, w)
            self.assertEqual(content.strip(), "Writing it now.")       # no markup as content
            self.assertEqual(ts.calls, [])                            # nothing executable
            self.assertEqual(ts.incomplete["name"], "Write")
            self.assertEqual(ts.incomplete["index"], 0)
            self.assertEqual(calls[0][2], ts.partial)
            self.assertTrue(ts.partial.startswith('{"file_path": "/a.py", "content": "partial'))
            with self.assertRaises(ValueError):
                json.loads(ts.partial)                                # streamed arguments never parse

    def test_cut_off_points(self):  # wherever the cut falls, no tool markup reaches content and nothing parses
        full = self.SAMPLES[4]
        for cut in range(len("<tool_call>"), len(full) - len("</function>\n</tool_call>") + 1):
            content, calls, _, ts = run_stream(full[:cut], WRITE + TOOLS, (3,))
            self.assertNotIn("<", content, cut)
            if ts.calls:
                self.fail(f"a call completed at cut {cut}")
            self.assertIsNotNone(ts.incomplete, cut)
            for c in calls.values():
                with self.assertRaises(ValueError):
                    json.loads(c[2])

    def test_complete_then_cut(self):
        text = self.SAMPLES[1].rsplit("<parameter=command>", 1)[0] + "<parameter=command>\ndf"
        _, calls, _, ts = run_stream(text, TOOLS, (4,))
        self.assertEqual(len(ts.calls), 1)
        self.assertEqual(ts.incomplete["index"], 1)

    def test_filters(self):
        _, calls, _, ts = run_stream(self.SAMPLES[1], TOOLS, (5,), one=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(ts.calls), 1)
        _, calls, _, ts = run_stream(self.SAMPLES[1] + self.SAMPLES[0], TOOLS, (5,), only="web_search")
        self.assertEqual([c[1] for c in calls.values()], ["web_search"])
        self.assertEqual(list(calls), [0])

    def test_not_a_call_is_text(self):
        for text in ("Use <tool_call> tags like this.", "a <tool_call>{\"name\": 1}</tool_call> b"):
            content, calls, _, ts = run_stream(text, TOOLS, (2,))
            self.assertEqual((content, calls, ts.incomplete), (text, {}, None))


# Rendered by the real chat templates (30 Nov 2026, transformers apply_chat_template) from an assistant turn with two
# tool_calls: GLM-5.3-Flash-oQ4e-mtp's chat_template.jinja, and frontend/templates/deepseek-v4.1-flash.jinja.
GLM_RENDER = "Doing it.<tool_call>Write<arg_key>file_path</arg_key><arg_value>/a.py</arg_value><arg_key>content</arg_key><arg_value>def f():\n    return \"q\" # </x> é\n</arg_value></tool_call><tool_call>edit<arg_key>n</arg_key><arg_value>3</arg_value><arg_key>edits</arg_key><arg_value>[{\"old\": \"a\", \"new\": \"b\"}]</arg_value><arg_key>path</arg_key><arg_value>42</arg_value><arg_key>ok</arg_key><arg_value>true</arg_value></tool_call>"
DS_RENDER = "Doing it.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Write\">\n<｜DSML｜ parameter name=\"file_path\" string=\"true\">/a.py</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"content\" string=\"true\">def f():\n    return \"q\" # </x> é\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"edit\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"edits\" string=\"false\">[{\"old\": \"a\", \"new\": \"b\"}]</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"path\" string=\"true\">42</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"ok\" string=\"false\">true</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
RENDER_CALLS = [("Write", {"file_path": "/a.py", "content": "def f():\n    return \"q\" # </x> é\n"}),
                ("edit", {"n": 3, "edits": [{"old": "a", "new": "b"}], "path": "42", "ok": True})]
GLM_TPL = "...<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>..."


class Dialects(unittest.TestCase):
    """GLM-5.3(-Flash) and DeepSeek V4.1 tool calls: the same guarantees as Qwen's (issue #12)."""
    D = ns["TOOL_DIALECTS"]
    TOOLS2 = WRITE + [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {
        "n": {"type": "integer"}, "edits": {"type": "array"}, "path": {"type": "string"}, "ok": {"type": "boolean"}}}}}]

    def run_d(self, text, d, widths, tools=None, **kw):
        ts, evs, i, k = ToolStream(tools if tools is not None else self.TOOLS2, dialect=self.D[d], **kw), [], 0, 0
        while i < len(text):
            j = i + widths[k % len(widths)]
            evs += ts.feed(text[i:j])
            i, k = j, k + 1
        evs += ts.finish()
        calls = {}
        for e in evs:
            if e[0] == "call":
                calls[e[1]] = [e[3], ""]
            elif e[0] == "args":
                calls[e[1]][1] += e[2]
        return "".join(e[1] for e in evs if e[0] == "content"), calls, ts

    def test_detect(self):
        self.assertEqual(ns["tool_dialect"](GLM_TPL).name, "glm")
        self.assertEqual(ns["tool_dialect"]("x <｜DSML｜ calls> y").name, "dsml")
        self.assertEqual(ns["tool_dialect"]("<tool_call>\n<function=").name, "qwen")
        self.assertEqual(ns["tool_dialect"](None).name, "qwen")

    def test_template_renderings_round_trip(self):  # what the template renders parses back to the same calls
        for d, text in (("glm", GLM_RENDER), ("dsml", DS_RENDER)):
            want = None
            for w in ((1,), (2,), (7,), (3, 1, 11), (len(text),)):
                content, calls, ts = self.run_d(text, d, w)
                got = [(c[0], json.loads(c[1])) for _, c in sorted(calls.items())]
                self.assertEqual(got, RENDER_CALLS, (d, w))
                self.assertEqual(content.strip(), "Doing it.", (d, w))
                self.assertIsNone(ts.incomplete)
                self.assertEqual([c["function"]["arguments"] for c in ts.calls], [c[1] for _, c in sorted(calls.items())])
                args = [c[1] for _, c in sorted(calls.items())]
                want = want or args
                self.assertEqual(args, want, (d, w))  # byte-identical at every width

    def test_cut_off_points(self):  # wherever max_tokens cuts, no markup reaches content and nothing parses
        for d, text in (("glm", GLM_RENDER), ("dsml", DS_RENDER)):
            first_end = text.index("</tool_call>" if d == "glm" else "</｜DSML｜ invoke>")
            for cut in range(len("Doing it."), first_end):
                content, calls, ts = self.run_d(text[:cut], d, (3,))
                self.assertNotIn("<tool_call>", content, (d, cut))
                self.assertNotIn("calls>", content, (d, cut))  # (a reply cut inside the opening tag keeps that text)
                self.assertEqual(ts.calls, [], (d, cut))
                op = "<tool_call>" if d == "glm" else "<｜DSML｜ calls>"
                if cut >= text.index(op) + len(op):
                    self.assertIsNotNone(ts.incomplete, (d, cut))
                for c in calls.values():
                    with self.assertRaises(ValueError):
                        json.loads(c[1])

    def test_recorded_glm_output(self):  # GLM-5.3-Flash-oQ4e-mtp on a 256 GB Studio, 30 Nov (tool_choice none: raw text)
        raw = ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>2"
               "</arg_value></tool_call><tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days"
               "</arg_key><arg_value>2</arg_value></tool_call><tool_call>get_time<arg_key>city</arg_key><arg_value>Tokyo"
               "</arg_value></tool_call>")
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}}}}},
                 {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {
                     "city": {"type": "string"}}}}}]
        for w in ((1,), (3,), (len(raw),)):
            content, calls, ts = self.run_d(raw, "glm", w, tools=tools)
            self.assertEqual(content, "")
            self.assertEqual([(c[0], c[1]) for _, c in sorted(calls.items())],  # as served (streamed and not)
                             [("get_weather", '{"city": "Paris", "days": 2}'), ("get_weather", '{"city": "Tokyo", "days": 2}'),
                              ("get_time", '{"city": "Tokyo"}')])

    def test_glm_no_args_and_newlines(self):
        _, calls, ts = self.run_d("<tool_call>list_files</tool_call>", "glm", (2,))
        self.assertEqual(calls, {0: ["list_files", "{}"]})
        _, calls, _ = self.run_d("<tool_call>Write\n<arg_key>file_path</arg_key>\n<arg_value>/b</arg_value>\n</tool_call>",
                                 "glm", (1,))
        self.assertEqual(json.loads(calls[0][1]), {"file_path": "/b"})

    def test_filters_and_force(self):
        _, calls, _ = self.run_d(GLM_RENDER, "glm", (4,), only="edit")
        self.assertEqual([c[0] for c in calls.values()], ["edit"])
        _, calls, _ = self.run_d(DS_RENDER, "dsml", (4,), one=True)
        self.assertEqual([c[0] for c in calls.values()], ["Write"])
        for d in ("qwen", "glm", "dsml"):  # a forced opening + the model's continuation parses as one call
            f = self.D[d].force("Write")
            rest = {"qwen": "<parameter=file_path>\n/x\n</parameter>\n</function>\n</tool_call>",
                    "glm": "<arg_key>file_path</arg_key><arg_value>/x</arg_value></tool_call>",
                    "dsml": "<｜DSML｜ parameter name=\"file_path\" string=\"true\">/x</｜DSML｜ parameter>\n"
                            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"}[d]
            _, calls, ts = self.run_d(f + rest, d, (5,))
            self.assertEqual((calls[0][0], json.loads(calls[0][1])), ("Write", {"file_path": "/x"}), d)

    def test_text_mentioning_markup(self):
        for d, t in (("glm", "Use <tool_call> tags."), ("dsml", "See <｜DSML｜ calls> docs.")):
            content, calls, ts = self.run_d(t, d, (2,))
            if d == "glm":
                self.assertEqual((content, calls), (t, {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
