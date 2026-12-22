"""Small, dependency-free helpers for Ori's chat/tool response protocol."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any


ALLOWED_VM_COMMANDS = {"cat", "echo", "ls", "pwd", "python", "python3"}


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Accept only a complete JSON object, optionally inside a JSON code fence."""
    candidate = text.strip()
    fence = chr(96) * 3
    if candidate.startswith(fence):
        lines = candidate.splitlines()
        if len(lines) < 3 or lines[-1].strip() != fence:
            return None
        fence_language = lines[0].strip()[3:].strip().lower()
        if fence_language not in {"", "json"}:
            return None
        candidate = "\n".join(lines[1:-1]).strip()

    try:
        value = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def response_looks_usable(text: str) -> bool:
    """Reject empty, repetitive, malformed, and obviously non-language generations."""
    stripped = text.strip()
    if len(stripped) < 2:
        return False
    if stripped.startswith("//") or stripped.startswith("\\\\"):
        return False
    if any(ord(character) < 32 and character not in "\n\t" for character in stripped):
        return False

    letters = sum(character.isalpha() for character in stripped)
    digits = sum(character.isdigit() for character in stripped)
    punctuation = max(len(stripped) - letters - digits, 0)
    if letters < 2 and punctuation > letters:
        return False
    if len(stripped) >= 12 and letters / len(stripped) < 0.18:
        return False

    words = re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", stripped)
    if len(words) >= 6:
        repeated = sum(
            1
            for index in range(1, len(words))
            if words[index].casefold() == words[index - 1].casefold()
        )
        if repeated >= 2:
            return False

    code_like = (
        (chr(96) * 3) in stripped
        or stripped.startswith(("{", "[", "<"))
        or " = " in stripped
        or "def " in stripped
        or "const " in stripped
        or "function " in stripped
        or "\n" in stripped
    )
    if not code_like:
        has_letter_underscore_letter = any(
            stripped[index] == "_"
            and stripped[index - 1].isalpha()
            and stripped[index + 1].isalpha()
            for index in range(1, len(stripped) - 1)
        )
        if has_letter_underscore_letter:
            return False

        # Longer replies must contain ordinary vowel-bearing, non-repeated words.
        if len(words) >= 3:
            vowel_word_ratio = sum(
                any(character in "aeiouy" for character in word.casefold())
                for word in words
            ) / len(words)
            unique_word_ratio = len({word.casefold() for word in words}) / len(words)
            if vowel_word_ratio < 0.5 or unique_word_ratio < 0.45:
                return False

        punctuation_run = 0
        for character in stripped:
            if character in "!?.,:;":
                punctuation_run += 1
                if punctuation_run >= 3:
                    return False
            else:
                punctuation_run = 0
    return True


def _safe_workspace_path(path: Any, *, allow_root: bool = False) -> bool:
    if not isinstance(path, str) or not path or len(path) > 300:
        return False
    if "\x00" in path or path.startswith(("/", "\\\\")):
        return False
    parts = path.replace("\\", "/").split("/")
    if any(part == ".." for part in parts):
        return False
    if not allow_root and path in {".", "./"}:
        return False
    return True


def normalize_tool_call(
    content: str,
    tools: list[dict[str, Any]] | None,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert one complete, validated allow-listed tool object into runtime call shape."""
    if not tools:
        return content, []

    allowed: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str) and name:
            allowed[name] = function

    candidate = extract_json_object(content)
    if not candidate:
        return content, []

    tool_name = candidate.get("tool")
    if not isinstance(tool_name, str) or tool_name not in allowed:
        return content, []

    arguments = {key: value for key, value in candidate.items() if key != "tool"}

    if tool_name == "get_vm_status":
        if arguments:
            return content, []

    elif tool_name == "list_workspace_files":
        if set(arguments) - {"path", "recursive"}:
            return content, []
        path = arguments.get("path", ".")
        recursive = arguments.get("recursive", False)
        if not _safe_workspace_path(path, allow_root=True) or not isinstance(recursive, bool):
            return content, []
        arguments = {"path": path, "recursive": recursive}

    elif tool_name == "read_workspace_file":
        if set(arguments) != {"path"} or not _safe_workspace_path(arguments.get("path")):
            return content, []

    elif tool_name == "run_sandbox_command":
        if set(arguments) - {"command", "args"}:
            return content, []
        command = arguments.get("command")
        args = arguments.get("args", [])
        if not isinstance(command, str) or command not in ALLOWED_VM_COMMANDS:
            return content, []
        if not isinstance(args, list) or len(args) > 32 or not all(
            isinstance(value, str) and len(value) <= 1000 and "\x00" not in value
            for value in args
        ):
            return content, []
        arguments = {"command": command, "args": args}

    elif tool_name == "write_workspace_file":
        if set(arguments) != {"path", "content"}:
            return content, []
        path = arguments.get("path")
        file_content = arguments.get("content")
        if not _safe_workspace_path(path) or not isinstance(file_content, str):
            return content, []
        if len(file_content.encode("utf-8")) > 100_000:
            return content, []

    else:
        # Unknown tool schemas are not executable until their validation rules
        # are deliberately implemented here.
        return content, []

    call_id = f"call_{uuid.uuid4().hex[:12]}"
    return "", [
        {
            "id": call_id,
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(arguments, separators=(",", ":")),
            },
        }
    ]


def format_tool_prompt_hint(tools: list[dict[str, Any]] | None) -> str:
    """Give the small model a compact inventory of the tools it may request."""
    if not tools:
        return ""

    descriptions: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            continue
        name = function["name"]
        parameters = function.get("parameters", {})
        properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
        if isinstance(properties, dict) and properties:
            required = set(parameters.get("required", [])) if isinstance(parameters, dict) else set()
            fields = [key if key in required else f"{key}?" for key in properties]
            descriptions.append(f"{name}({', '.join(fields)})")
        else:
            descriptions.append(name)

    if not descriptions:
        return ""
    return (
        "Tools: " + "; ".join(descriptions)
        + ". When a tool is needed, reply with one JSON object only, using a tool field and that tool's named arguments. "
    )


def is_vm_tool_request(text: str) -> bool:
    """Keep explicit VM/workspace requests out of the coding-specialist shortcut."""
    normalized = " ".join(text.casefold().split())
    indicators = (
        "ori vm",
        "vm workspace",
        "virtual machine",
        "sandbox",
        "workspace file",
        "workspace folder",
        "inside the vm",
        "in the vm",
        "on the vm",
        "check the vm",
        "check vm",
        "list vm",
        "read from the vm",
        "write to the vm",
        "run in the vm",
        "execute in the vm",
    )
    return any(indicator in normalized for indicator in indicators)


def format_system_prompt_hint(instructions: list[str] | None) -> str:
    """Preserve platform system instructions in the compact model prompt."""
    if not instructions:
        return ""
    normalized = " ".join(
        instruction.strip()
        for instruction in instructions
        if isinstance(instruction, str) and instruction.strip()
    )
    if not normalized:
        return ""
    return "System instructions: " + normalized[:2000] + " "


def build_chat_prompt(
    messages: list[Any],
    tools: list[dict[str, Any]] | None = None,
    *,
    tokenizer: Any,
    max_context_tokens: int = 128,
) -> str:
    """Build a bounded prompt that matches Ori Small's fine-tuning format.

    Platform policy is enforced outside the language model, so full system
    instructions are intentionally not copied into this tiny model's context.
    Keep recent conversation turns and a compact tool hint only when they fit.
    """
    if max_context_tokens < 8:
        raise ValueError("max_context_tokens must be at least 8")

    turns: list[tuple[str, str]] = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content", "")
        else:
            role = getattr(message, "role", None)
            content = getattr(message, "content", "")
        if not isinstance(content, str) or not content.strip():
            continue
        normalized_role = {
            "user": "User",
            "assistant": "Ori",
            "tool": "Tool",
        }.get(role)
        if normalized_role is not None:
            turns.append((normalized_role, content.strip()))

    if not turns:
        raise ValueError("A chat prompt needs at least one non-empty conversation turn")

    # A few recent turns are enough for this model's 256-token context. Older
    # messages are removed as complete turns before any current message is cut.
    turns = turns[-4:]
    tool_hint = format_tool_prompt_hint(tools)

    def render() -> str:
        conversation = " ".join(f"{role}: {content}" for role, content in turns)
        return (tool_hint + " " if tool_hint else "") + conversation + " Ori:"

    def token_count(value: str) -> int:
        return len(tokenizer.encode(value, add_bos=True, add_eos=False))

    prompt = render()
    while token_count(prompt) > max_context_tokens and len(turns) > 1:
        turns.pop(0)
        prompt = render()

    # The user turn has priority over tool hints in the compact context.
    if token_count(prompt) > max_context_tokens and tool_hint:
        tool_hint = ""
        prompt = render()

    if token_count(prompt) > max_context_tokens:
        role, body = turns[-1]
        body_ids = tokenizer.encode(body, add_bos=False, add_eos=False)
        best_body = ""
        low, high = 1, len(body_ids)
        while low <= high:
            keep = (low + high) // 2
            candidate_body = tokenizer.decode(body_ids[-keep:]).strip()
            turns[-1] = (role, candidate_body)
            candidate_prompt = render()
            if token_count(candidate_prompt) <= max_context_tokens:
                best_body = candidate_body
                low = keep + 1
            else:
                high = keep - 1
        if not best_body:
            # Keep the role and final assistant marker even when the user's
            # message alone exceeds the entire available context window.
            turns[-1] = (role, "")
        else:
            turns[-1] = (role, best_body)
        prompt = render()

    if token_count(prompt) > max_context_tokens:
        raise ValueError("Could not fit the chat prompt within the model context")
    return prompt
