from __future__ import annotations

import uvicorn

from .config import AppSettings


def main() -> None:
    host, port = AppSettings.server_address_from_env()
    uvicorn.run("app.main:app", host=host, port=port)


if __name__ == "__main__":
    main()
