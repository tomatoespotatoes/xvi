"""Start ie-serve without passing the caller's console or pipe handles to it."""

from pathlib import Path
import subprocess
import sys


def main():
    stderr, stdout, *args = sys.argv[1:]
    # Windows PowerShell's Start-Process can leak the launcher's output
    # pipe to the server. That leaves callers waiting for the server to exit.
    with open(stderr, "wb") as err, open(stdout, "wb") as out:
        server = subprocess.Popen(
            args,
            cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.DEVNULL, stdout=out, stderr=err,
            close_fds=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    print(server.pid)


if __name__ == "__main__":
    main()
