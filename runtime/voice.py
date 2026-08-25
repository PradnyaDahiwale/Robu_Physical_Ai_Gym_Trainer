"""GymMind AI — voice cue output (WS-7).

Speaks Cue.text over TTS. Pluggable backend with graceful degradation so the
pipeline runs anywhere:

    pyttsx3 (offline, cross-platform)  ->  espeak CLI  ->  console print

Speaking is done on a background thread with a single-slot queue: if cues arrive
faster than they can be spoken, we keep only the newest (stale coaching is worse
than skipped coaching). Non-blocking so it never stalls the vision loop.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading


class VoiceCoach:
    def __init__(self, backend: str = "auto", enabled: bool = True):
        self.enabled = enabled
        self._q: "queue.Queue[str | None]" = queue.Queue(maxsize=1)
        self._backend = self._select_backend(backend)
        self._engine = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- backend selection --------------------------------------------------
    def _select_backend(self, backend: str) -> str:
        if not self.enabled:
            return "silent"
        if backend != "auto":
            return backend
        try:
            import pyttsx3  # noqa: F401
            return "pyttsx3"
        except ImportError:
            pass
        if shutil.which("espeak") or shutil.which("espeak-ng"):
            return "espeak"
        return "print"

    # -- public API ---------------------------------------------------------
    def say(self, text: str) -> None:
        """Enqueue text to speak, dropping any older pending cue."""
        if not self.enabled:
            return
        try:
            self._q.get_nowait()  # drop stale
        except queue.Empty:
            pass
        try:
            self._q.put_nowait(text)
        except queue.Full:
            pass

    def close(self) -> None:
        self._q.put(None)

    @property
    def backend(self) -> str:
        return self._backend

    # -- worker thread ------------------------------------------------------
    def _run(self) -> None:
        while True:
            text = self._q.get()
            if text is None:
                return
            try:
                self._speak(text)
            except Exception as e:  # never let TTS kill the app
                print(f"[voice:{self._backend} error] {e} :: {text}")

    def _speak(self, text: str) -> None:
        if self._backend == "pyttsx3":
            if self._engine is None:
                import pyttsx3
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate", 180)
            self._engine.say(text)
            self._engine.runAndWait()
        elif self._backend == "espeak":
            exe = shutil.which("espeak") or shutil.which("espeak-ng")
            subprocess.run([exe, text], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:  # print / silent
            print(f"🔊 {text}")
