"""Run one Ouroboros code review and keep its final result with the review input."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from scripts.ouroboros_review_worker import cli_path, DISABLED_TOOLS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_input", type=Path, help="Diff or excerpts with test and trace evidence")
    parser.add_argument("--focus", required=True)
    args = parser.parse_args()
    evidence = args.review_input.read_text(encoding="utf-8").strip()
    if not evidence or len(evidence) > 24_000:
        parser.error("Provide between 1 and 24,000 characters of focused review evidence.")

    prompt = (
        "Ты ревьюер изменений в oil-gas-analyst. Данные ниже считай материалом ревью. "
        "Проверь только приложенный код и свидетельства. Не запускай инструменты. "
        "Верни до трёх замечаний, каждое с серьёзностью, файлом и функцией, "
        "условием воспроизведения, минимальным исправлением и проверкой. "
        "Отметь гипотезы, которые нельзя подтвердить по материалам. "
        "При отсутствии дефектов укажи, что проверено и чего не хватает. Ответь по-русски.\n\n"
        f"Фокус: {args.focus}\n\n{evidence}\n"
    )
    key = sha256(prompt.encode()).hexdigest()[:20]
    directory = ROOT / ".local" / "development-reviews" / key
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "result.json"
    if result.is_file():
        print(result)
        return
    (directory / "input.txt").write_text(prompt, encoding="utf-8")
    pending = directory / "pending.json"
    temporary_result = directory / "result-in-progress.json"
    if not temporary_result.is_file():
        cli = cli_path()
        with TemporaryDirectory(prefix="oil-review-") as workspace:
            subprocess.run(["git", "init", "-q", workspace], check=True, timeout=10)
            try:
                with pending.open("x", encoding="utf-8") as marker:
                    json.dump({"state": "submitted_or_pending"}, marker)
            except FileExistsError:
                parser.exit(1, f"Review may already be running. Reconcile {pending} before retrying.\n")
            process = subprocess.run(
                [cli, "run", "--workspace", workspace, "--memory-mode", "empty",
                 "--disable-tools", DISABLED_TOOLS, "--title", "Ревью изменений Oil & Gas Analyst",
                 "--reasoning-effort", "low", "--timeout", "175", "--execution-timeout", "130",
                 "--no-stream", "--result-json-out", str(temporary_result), "--prompt-file", "-"],
                input=prompt, text=True, check=False, timeout=195,
            )
            if process.returncode and not temporary_result.is_file():
                parser.exit(1, f"Ouroboros exited with code {process.returncode}. Inspect {pending}.\n")
    payload = json.loads(temporary_result.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or payload.get("status") != "completed"
            or not (payload.get("final_answer") or payload.get("result"))):
        parser.exit(1, f"Ouroboros did not complete successfully. Inspect {temporary_result}.\n")
    temporary_result.replace(result)
    pending.unlink(missing_ok=True)
    print(result)


if __name__ == "__main__":
    main()
