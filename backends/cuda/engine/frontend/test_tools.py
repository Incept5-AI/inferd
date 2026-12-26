# Tool-call arguments in the DGX Spark front end (the port of PR #54 from the Mac front end): a parameter whose schema
# allows several types (Optional[str] is anyOf string, null; type lists; enums; $ref) gets one of those types, and stays
# text when that may be a string. Parameters with one plain type are parsed as before. No model, no GPU.
#   python3 frontend/test_tools.py
import ast, json, os, re, unittest, uuid

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve.py")
_WANT = {"TOOL_OPEN", "_TOOL_RE", "_PARAM_RE", "_param_types", "_json_type", "_schema_types", "_param_type", "_tool_arg",
         "parse_tool_calls"}
_nodes = [n for n in ast.parse(open(_SRC).read()).body if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in _WANT)
          or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in _WANT for t in n.targets))]
_ns = {"re": re, "json": json, "uuid": uuid, "_DSML": False}
exec(compile(ast.Module(body=_nodes, type_ignores=[]), _SRC, "exec"), _ns)
parse_tool_calls = _ns["parse_tool_calls"]


def args_of(schema, text):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"a": schema}, "$defs": {"s": {"type": "string"}}}}}]
    call = f"<tool_call>\n<function=f>\n<parameter=a>\n{text}\n</parameter>\n</function>\n</tool_call>"
    content, calls = parse_tool_calls(call, tools)
    return json.loads(calls[0]["function"]["arguments"])["a"]


class ToolArgs(unittest.TestCase):
    def test_optional_and_union_types(self):  # the Mac front end's cases (test_tools.py), less its Python-style coercion
        opt = {"anyOf": [{"type": "string"}, {"type": "null"}]}
        optint = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        union = {"anyOf": [{"type": "string"}, {"type": "array"}]}
        cases = [(opt, "123", "123"), (opt, "1.10", "1.10"), (opt, '{"x": 1}', '{"x": 1}'), (opt, "null", None), (opt, "None", None),
                 ({"type": ["string", "null"]}, "true", "true"), ({"enum": ["1", "2"]}, "1", "1"), ({"$ref": "#/$defs/s"}, "12", "12"),
                 (optint, "12", 12), (optint, "None", None), (union, '["a"]', ["a"]), (union, "12", "12"),
                 ({"type": ["number", "string"]}, "12", 12), ({}, "12", 12)]
        for schema, text, want in cases:
            self.assertEqual(args_of(schema, text), want, (schema, text))

    def test_plain_types_unchanged(self):  # one plain type: what the Spark front end did before the port
        for schema, text, want in (({"type": "string"}, "123", "123"), ({"type": "integer"}, "12", 12), ({"type": "number"}, "1.10", 1.1),
                                   ({"type": "object"}, '{"x": 1}', {"x": 1}), ({"type": "array"}, "[1, 2]", [1, 2]),
                                   ({"type": "boolean"}, "true", True), ({"type": "boolean"}, "True", "True"),
                                   ({"type": "integer"}, "many", "many"), ({}, "x y", "x y")):
            self.assertEqual(args_of(schema, text), want, (schema, text))

    def test_text_without_calls(self):
        self.assertEqual(parse_tool_calls("Paris.", []), ("Paris.", []))


if __name__ == "__main__":
    unittest.main()
