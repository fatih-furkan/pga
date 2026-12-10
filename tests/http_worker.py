"""Localhost test worker with a filesystem rendezvous for paired POST requests."""
import asyncio
import socket
import sys
from pathlib import Path

import uvicorn
from fastapi import HTTPException, Request

from distributed.worker import app


def main() -> None:
    folder = Path(sys.argv[1])
    role = sys.argv[2]
    peer = "slow" if role == "fast" else "fast"
    paired = len(sys.argv) > 3
    count = 0

    if paired:
        @app.middleware("http")
        async def wait_for_peer(request: Request, call_next):
            nonlocal count
            if request.url.path == "/evolve":
                count += 1
                (folder / f"{role}-{count}").touch()
                target = folder / f"{peer}-{count}"
                async with asyncio.timeout(10):
                    while not target.exists():
                        await asyncio.sleep(0.01)
            return await call_next(request)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        (folder / f"{role}.port").write_text(str(listener.getsockname()[1]), encoding="ascii")
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])


if __name__ == "__main__":
    main()
