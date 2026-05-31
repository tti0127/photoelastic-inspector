STATUS_COLOR = {0: "\033[92m", 1: "\033[93m", 2: "\033[91m"}
RESET = "\033[0m"
STATUS_ICON = {0: "✅", 1: "⚠️ ", 2: "🔴"}


def print_result(result: dict) -> None:
    color = STATUS_COLOR.get(result["class"], "")
    icon = STATUS_ICON.get(result["class"], "")
    print(f"\n{color}{'═' * 42}")
    print(f"  {icon}  상태    : {result['label']}")
    print(f"      신뢰도  : {result['confidence']:.1f}%")
    print(f"      체결률  : {result['torque_pct']:.1f}%")
    print(f"{'═' * 42}{RESET}\n")
