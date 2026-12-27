"""Run with python3 tools/test_stable_tool_order.py."""

import unittest

from stable_tool_order import stable_tool_order


def function(name, **options):
    return {"type": "function", "function": {"name": name, **options}}


class ToolOrderTest(unittest.TestCase):
    def test_stable_without_mutation(self):
        schema = {"properties": {"z": {}, "a": {}}}
        last = function("z", parameters=schema, strict=True)
        first = function("a")
        original = [last, first]
        ordered = stable_tool_order(original)
        self.assertEqual(ordered, [first, last])
        self.assertEqual(original, [last, first])
        self.assertIs(ordered[1]["function"]["parameters"], schema)
        self.assertEqual(list(schema["properties"]), ["z", "a"])
        self.assertIs(stable_tool_order(ordered), ordered)

    def test_permission_change(self):
        a, b, c = map(function, "abc")
        self.assertEqual(stable_tool_order([c, b, a]), [a, b, c])
        self.assertEqual(stable_tool_order([c, a]), [a, c])

    def test_skip_entire_list(self):
        for third in (function("a"), function(""), function(None),
                      function("b", strict=1), function("b", parameters=[]),
                      function("b", defer_loading=True),
                      dict(function("b"), cache_control={"type": "ephemeral"}),
                      {"type": "custom"}, None):
            with self.subTest(third=third):
                items = [function("z"), function("a"), third]
                self.assertIs(stable_tool_order(items), items)


if __name__ == "__main__":
    unittest.main()
