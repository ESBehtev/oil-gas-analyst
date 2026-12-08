"""Create local Langfuse credentials without overwriting an existing installation."""
import os
from pathlib import Path
import secrets

from dotenv import dotenv_values, set_key


ROOT = Path(__file__).resolve().parents[1]
STACK_ENV = ROOT / ".local/langfuse/stack.env"


def main():
    STACK_ENV.parent.mkdir(parents=True, exist_ok=True)
    if not STACK_ENV.exists():
        names = ("POSTGRES_PASSWORD", "SALT", "ENCRYPTION_KEY", "CLICKHOUSE_PASSWORD",
                 "REDIS_PASSWORD", "MINIO_PASSWORD", "NEXTAUTH_SECRET", "ADMIN_PASSWORD")
        values = {f"LF_{name}": secrets.token_hex(32) for name in names}
        values.update(LF_ADMIN_EMAIL="admin@oil-gas.local",
                      LANGFUSE_PUBLIC_KEY="pk-lf-" + secrets.token_hex(20),
                      LANGFUSE_SECRET_KEY="sk-lf-" + secrets.token_hex(20))
        fd = os.open(STACK_ENV, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            for name, value in values.items():
                stream.write(f"{name}={value}\n")

    env = ROOT / ".env"
    app_values = dotenv_values(env)
    stack_values = dotenv_values(STACK_ENV)
    desired = {key: stack_values[key] for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")}
    desired["LANGFUSE_BASE_URL"] = "http://localhost:3001"
    if any(app_values.get(key) not in (None, "", value) for key, value in desired.items()):
        raise SystemExit("В .env уже настроен другой экземпляр Langfuse.")
    for key, value in desired.items():
        if app_values.get(key) != value:
            set_key(env, key, value, quote_mode="never")
    env.chmod(0o600)
    print("Локальная конфигурация Langfuse готова.")


if __name__ == "__main__":
    main()
