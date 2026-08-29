import os
import threading
import time
from multiprocessing import freeze_support

from novelcast.cli import main


def watch_desktop_parent() -> None:
    raw_pid = os.environ.get("NOVELCAST_PARENT_PID", "")
    try:
        parent_pid = int(raw_pid)
    except ValueError:
        return
    if parent_pid <= 1:
        return

    def monitor() -> None:
        while True:
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                os._exit(0)
            except PermissionError:
                return
            time.sleep(1)

    threading.Thread(target=monitor, name="desktop-parent-watch", daemon=True).start()


if __name__ == "__main__":
    freeze_support()
    watch_desktop_parent()
    main()
