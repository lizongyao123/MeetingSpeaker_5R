"""Optional adapter for single-speaker legacy rows. One instance per ordered stream."""

from collections import OrderedDict


class LabelLedger:
    """Resolve rl=0 on arrival against ORIGINAL labels. Emit atomic label-only patches.

    Feed rows in original order. Revisions use positive integer IDs assigned by
    the host. Pass all edits from one decoder transaction in one call.
    """

    def __init__(self):
        self.rows = OrderedDict()
        self.sequence = 0
        self.original = None
        self.next_row = {}
        self.last = None

    def append(self, sn, rl):
        if type(sn) is not int or sn in self.rows or type(rl) is not int or rl < 0:
            raise ValueError("invalid or duplicate row")
        if not rl and self.original is None:
            raise ValueError("missing inheritance anchor")
        name = rl or self.original
        pin = not rl and self.rows[self.last][0] != name
        if self.last is not None:
            self.next_row[self.last] = sn
        self.original = name
        self.last = sn
        self.rows[sn] = (name, 0, bool(rl or pin))
        return self._packet([sn] if pin else [], set())

    def revise(self, edits):
        # Validate the complete batch before changing the ledger.
        pending = {}
        for sn, speaker, version in edits:
            if (
                any(type(x) is not int for x in (sn, speaker, version))
                or sn not in self.rows
                or speaker <= 0
                or version <= 0
            ):
                raise ValueError("invalid edit")
            name, old, _ = self.rows[sn]
            if version == old and name != speaker:
                raise ValueError("conflicting revision")
            if version <= old:
                continue
            if sn in pending:
                raise ValueError("one effective revision per row per batch")
            pending[sn] = (speaker, version, True)
        self.rows.update(pending)
        changes = list(pending)
        for sn in pending:
            nxt = self.next_row.get(sn)
            if nxt is None:
                continue
            name, v, explicit = self.rows[nxt]
            if not explicit and name != self.rows[sn][0]:
                self.rows[nxt] = name, v, True
                changes.append(nxt)
        return self._packet(changes, pending)

    def _packet(self, keys, direct):
        if not keys:
            return None
        self.sequence += 1
        return dict(
            sequence=self.sequence,
            updates=[
                dict(
                    sn=k,
                    speaker=self.rows[k][0],
                    version=self.rows[k][1],
                    kind="rev" if k in direct else "pin",
                )
                for k in keys
            ],
        )

    def snapshot(self):
        return dict(
            sequence=self.sequence,
            rows=[
                dict(sn=k, speaker=name, version=v)
                for k, (name, v, _) in self.rows.items()
            ],
        )
