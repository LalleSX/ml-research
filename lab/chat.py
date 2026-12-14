"""Interactive terminal chat with knobs:  uv run lab-chat

Commands: /temp 0.7  /top_p 0.9  /max 512  /system <text>  /reset  /show (print raw prompt)  /quit
"""

from __future__ import annotations

from lab.generate import build_prompt, complete
from lab.model import load


def main() -> None:
    lm = load()
    print(lm, "\nType /help for commands.\n")
    params = {"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 512}
    system: str | None = None
    history: list[dict[str, str]] = []
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            if cmd in ("quit", "exit", "q"):
                return
            elif cmd == "reset":
                history.clear()
                print("(history cleared)")
            elif cmd == "system":
                system = arg or None
                history.clear()
                print(f"(system = {system!r}, history cleared)")
            elif cmd in ("temp", "top_p", "max"):
                key = {"temp": "temperature", "top_p": "top_p", "max": "max_new_tokens"}[cmd]
                params[key] = int(arg) if key == "max_new_tokens" else float(arg)
                print(f"({key} = {params[key]})")
            elif cmd == "show":
                print(build_prompt(lm, history, system, add_generation_prompt=False))
            else:
                print(__doc__)
            continue
        history.append({"role": "user", "content": line})
        print("model> ", end="", flush=True)
        reply = complete(lm, build_prompt(lm, history, system), stream=True, **params)
        history.append({"role": "assistant", "content": reply.strip()})
        print()


if __name__ == "__main__":
    main()
