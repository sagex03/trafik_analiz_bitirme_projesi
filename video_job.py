"""Cancelable file analysis without Streamlit calls from the worker."""

from threading import Event, Lock, Thread
from time import monotonic


class AnalysisCancelled(Exception):
    pass


class VideoJob:
    def __init__(self, target):
        self.cancel = Event()
        self.lock = Lock()
        self.last_poll = monotonic()
        self.fraction = 0.0
        self.result = None
        self.error = None
        self.thread = Thread(target=self.run, args=(target,), daemon=True)
        self.thread.start()

    def check(self):
        if self.cancel.is_set() or monotonic() - self.last_poll > 30:
            raise AnalysisCancelled()

    def progress(self, value, text):
        self.check()
        with self.lock:
            self.fraction = max(self.fraction, min(value, 1.0))

    def frames(self, results):
        try:
            for result in results:
                self.check()
                yield result
        finally:
            results.close()

    def run(self, target):
        try:
            self.check()
            result = target(self)
            self.check()
        except AnalysisCancelled:
            self.cancel.set()
        except Exception as error:
            with self.lock:
                self.error = str(error) or type(error).__name__
        else:
            with self.lock:
                self.result = result

    def snapshot(self):
        with self.lock:
            self.last_poll = monotonic()
            return self.result, self.error, self.fraction
