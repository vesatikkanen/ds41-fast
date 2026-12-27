"""Opt-in client example for order-independent Chat Completions function lists."""

import re


def stable_tool_order(tools):
    """Order ordinary definitions by name without mutating the caller's list.

    Call on every turn only when ordering has no meaning to your client.
    Always pass the current authorized list. No definitions are remembered.
    Unknown envelopes, duplicates and mixed tool types retain their order.
    """
    if type(tools) is not list or not 2 <= len(tools) <= 512:
        return tools

    by_name = {}
    for tool in tools:
        if type(tool) is not dict or tool.keys() != {"type", "function"}:
            return tools
        fn = tool["function"]
        if tool["type"] != "function" or type(fn) is not dict:
            return tools
        if not fn.keys() <= {"name", "description", "parameters", "strict"}:
            return tools
        if "parameters" in fn and type(fn["parameters"]) is not dict:
            return tools
        if "description" in fn and type(fn["description"]) is not str:
            return tools
        if "strict" in fn and type(fn["strict"]) is not bool:
            return tools
        name = fn.get("name")
        if type(name) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", name):
            return tools
        if name in by_name:
            return tools
        by_name[name] = tool

    order = sorted(by_name)
    if order == list(by_name):
        return tools
    return [by_name[name] for name in order]
