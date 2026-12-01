"""Repository mechanical guardrail checks."""

import sys
from pathlib import Path

_ROUTES_DIR = Path(__file__).resolve().parents[1] / "src" / "voice_agent" / "api" / "routes"
_BANNED_ROUTE_PATTERN = "request.app.state"


def main() -> int:
    violations: list[str] = []
    for py_file in sorted(_ROUTES_DIR.glob("*.py")):
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if _BANNED_ROUTE_PATTERN in line:
                violations.append(
                    f"{py_file.as_posix()}:{lineno}: banned '{_BANNED_ROUTE_PATTERN}' "
                    "(use typed Depends(...) dependencies instead)"
                )

    if violations:
        print("Guardrail check failed:", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1

    print("Guardrail checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
