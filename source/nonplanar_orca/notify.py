"""Messages to the user.

A slicing plugin's result message only reaches Orca's log, so warnings are
pushed as notifications. Orca's docs say not to call ``orca.host.ui`` from the
slicing thread (the UI thread can be waiting for it), so the call runs on a
short daemon thread (the plugin asks for the thread permission when it loads).
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading

#: the last messages shown (newest last), for the settings panel
LAST_MESSAGES: list[str] = []
#: notification threads (tests join them)
THREADS: list = []


def notify(text: str, warning: bool = True) -> None:
    if not text:
        return
    LAST_MESSAGES.append(text)
    del LAST_MESSAGES[:-20]

    def run():
        try:
            import orca

            ui = orca.host.ui
            lv = ui.NotificationLevel
            ui.push_notification(lv.WarningNotificationLevel if warning else lv.RegularNotificationLevel, text)
        except Exception:  # no UI (tests, headless): the text is in the result message too
            pass

    t = threading.Thread(target=run, name="nonplanar-notify", daemon=True)
    t.start()
    THREADS.append(t)
    del THREADS[:-20]


def short(messages: list[str], limit: int = 6) -> str:
    """Messages as lines, each once, at most ``limit`` of them."""
    msgs = list(dict.fromkeys(m for m in messages if m))
    out = msgs[:limit]
    if len(msgs) > limit:
        out.append(f"...and {len(msgs) - limit} more (see the Non-planar settings panel)")
    return "\n".join(out)


#: the plugin's own log lines (newest last): when each heavy step started and how long it took
TRACE: list[str] = []


def trace(text: str) -> None:
    """A log line: kept in memory and written to the process's own stderr.
    Never to ``sys.stderr``: Orca replaces it with a copy to its Python log that
    opens the log file on every write, and a plugin opening a file asks the user
    for permission each time (a prompt per line)."""
    line = f"non-planar: {text}"
    TRACE.append(line)
    del TRACE[:-200]
    try:
        err = sys.__stderr__
        if err is not None:
            err.write(line + "\n")
            err.flush()
    except Exception:
        pass


def quiet_warnings() -> None:
    """Python warnings from the plugin's own code (numpy's "invalid value" and the
    like) are dropped: printed, they would go through Orca's log copy and ask for
    a file permission too."""
    import warnings

    warnings.filterwarnings("ignore", module=r"nonplanar_orca(\.|$)")


_NO_PYC = threading.Lock()
_NO_PYC_STATE = [0, False]  # steps running, the flag as it was before the first


@contextlib.contextmanager
def no_bytecode():
    """While the plugin's code runs, Python writes no compiled (.pyc) files. Orca keeps them in its own
    folder and Python opens each by number, which Orca can't show a file for: the user would get an
    "open" permission prompt the first time any module is imported there (R53)."""
    with _NO_PYC:
        if _NO_PYC_STATE[0] == 0:
            _NO_PYC_STATE[1] = sys.dont_write_bytecode
        _NO_PYC_STATE[0] += 1
        sys.dont_write_bytecode = True
    try:
        yield
    finally:
        with _NO_PYC:
            _NO_PYC_STATE[0] -= 1
            if _NO_PYC_STATE[0] == 0:
                sys.dont_write_bytecode = _NO_PYC_STATE[1]


def without_bytecode(fn):
    """``fn`` (an entry point Orca calls: a panel opening, a message from a page) runs under no_bytecode."""
    import functools

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with no_bytecode():
            return fn(*args, **kwargs)

    return run


def page_message(data) -> dict | None:
    """A message from one of the plugin's pages (a JSON text or a dict); None if it isn't one."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None
    return data if isinstance(data, dict) else None
