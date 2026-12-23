"""Single-writer realtime integration; use one instance per meeting."""

from .models import pcm
from .session import Session


class Meeting:
    """All methods return lists of replacement events. Serialize calls on one worker."""

    def __init__(
        self,
        diarizer,
        encode,
        *,
        compare=None,
        enroll=None,
        config=None,
        audit=None,
        trace=None,
        rolling=None,
    ):
        self.diarizer = diarizer
        self.session = Session(encode, compare, config, audit, trace=trace)
        for speaker, reference in (enroll or {}).items():
            self.session.bank.enroll(speaker, reference)
        if rolling is not None and rolling.executor is None:
            raise ValueError("live rolling review requires a background executor")
        self.rolling = rolling
        self.eos = False

    def audio(self, start_sample, samples):
        """Absolute 16k sample index, then float32 mono. Reject duplicate/lost PCM."""
        if self.eos:
            raise RuntimeError("audio ended")
        x = pcm(samples)
        self.session.push_audio(x, start_sample)
        p = self.diarizer.push(x)
        events = []
        if len(p):
            self.session.push_activity(p)
            events = self.session.refresh()
        if self.rolling is not None:
            self.rolling.push_audio(x, start_sample)
            self.rolling.tick(overloaded=self.session.overloaded)
        return events

    def asr(self, round_id, words):
        events = self.session.submit(round_id, words)
        if self.rolling is not None and not self.eos:
            self.rolling.observe(events)
        return events

    def end_audio(self):
        """Flush pending activity while allowing delayed final ASR callbacks."""
        if self.eos:
            return []
        self.eos = True
        if self.rolling is not None:
            self.rolling.finish()
        self.session.push_activity(self.diarizer.push([], last=True))
        if abs(self.session.activity.end * 160 - self.session.audio.end) > 160:
            raise ValueError("clock drift >10ms at EOS")
        self.session.seal_activity()
        return self.session.refresh()

    def finish(self):
        """Call only after ASR has finished delivering its last words."""
        return self.end_audio() + self.session.finish()
