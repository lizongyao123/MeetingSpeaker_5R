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
    ):
        self.diarizer = diarizer
        self.session = Session(encode, compare, config, audit, trace=trace)
        for speaker, reference in (enroll or {}).items():
            self.session.bank.enroll(speaker, reference)
        self.eos = False

    def audio(self, start_sample, samples):
        """Absolute 16k sample index, then float32 mono. Reject duplicate/lost PCM."""
        if self.eos:
            raise RuntimeError("audio ended")
        x = pcm(samples)
        self.session.push_audio(x, start_sample)
        p = self.diarizer.push(x)
        if not len(p):
            return []
        self.session.push_activity(p)
        return self.session.refresh()

    def asr(self, round_id, words):
        return self.session.submit(round_id, words)

    def end_audio(self):
        """Flush pending activity while allowing delayed final ASR callbacks."""
        if self.eos:
            return []
        self.eos = True
        self.session.push_activity(self.diarizer.push([], last=True))
        if abs(self.session.activity.end * 160 - self.session.audio.end) > 160:
            raise ValueError("clock drift >10ms at EOS")
        self.session.seal_activity()
        return self.session.refresh()

    def finish(self):
        """Call only after ASR has finished delivering its last words."""
        return self.end_audio() + self.session.finish()
