import numpy as np

from . import settings
from .stats import clustered_batch

RECORD = ("n", "wins", "p", "q", "dates", "lb_p", "lb_e", "se_p", "score")


class BeamSearch:
    def __init__(self, index, ids, words, metas, span_range, breakeven, log=print):
        self.index = index
        self.breakeven = breakeven
        self.ids = ids
        self.words = words
        self.slots = np.array([meta["slot"] for meta in metas])
        self.spans = np.array([meta["span"] for meta in metas])
        self.min_span, self.max_span = span_range
        self.log = log

    def _stats(self, block):
        counts, wins = self.index.date_counts(block)
        stats = clustered_batch(counts, wins, self.index.baseline, settings.Z_SEARCH)
        stats["score"] = np.minimum(stats["lb_p"] - self.breakeven, stats["lb_e"])
        return stats

    def _valid(self, stats):
        return (stats["n"] >= settings.MIN_TRAIN_OBS) & (stats["dates"] >= settings.MIN_TRAIN_DATES)

    def _evaluate(self, candidates, parent_words):
        out = {key: [] for key in RECORD}
        for chunk in np.array_split(candidates, max(1, int(np.ceil(len(candidates) / settings.LITERAL_CHUNK)))):
            if len(chunk) == 0:
                continue
            block = self.words[chunk] if parent_words is None else self.words[chunk] & parent_words[None, :]
            stats = self._stats(block)
            for key in out:
                out[key].append(stats[key])
        return {key: np.concatenate(value) if value else np.zeros(0) for key, value in out.items()}

    def run(self):
        all_idx = np.arange(len(self.ids))
        stats = self._evaluate(all_idx, None)
        valid = self._valid(stats)
        archive = {}

        def keep(pattern, st, i):
            key = tuple(sorted(pattern))
            record = {key_: float(st[key_][i]) for key_ in RECORD}
            if key not in archive or archive[key]["score"] < record["score"]:
                archive[key] = record

        order = np.argsort(-stats["score"])
        beam = []
        for i in order:
            if not valid[i]:
                continue
            keep((i,), stats, i)
            if len(beam) < settings.BEAM_WIDTH:
                beam.append(((int(i),), self.words[i].copy(), float(stats["score"][i])))
        self.log(f"  level 1: {int(valid.sum())} usable literals of {len(self.ids)}")
        for depth in range(2, settings.MAX_DEPTH + 1):
            pool = {}
            for pattern, words, score in beam:
                used_slots = set(self.slots[list(pattern)])
                allowed = np.array([j for j in all_idx if j not in pattern and self.slots[j] not in used_slots], dtype=np.int64)
                if len(allowed) == 0:
                    continue
                st = self._evaluate(allowed, words)
                ok = self._valid(st) & (st["score"] >= score + settings.MIN_GAIN)
                if not ok.any():
                    continue
                picks = np.nonzero(ok)[0]
                picks = picks[np.argsort(-st["score"][picks])][: settings.CHILDREN_PER_PARENT]
                for local in picks:
                    child = tuple(sorted(pattern + (int(allowed[local]),)))
                    keep(child, st, local)
                    child_score = float(st["score"][local])
                    if child not in pool or pool[child][2] < child_score:
                        pool[child] = (child, words & self.words[allowed[local]], child_score)
            if not pool:
                break
            beam = sorted(pool.values(), key=lambda item: -item[2])[: settings.BEAM_WIDTH]
            if len(archive) > settings.ARCHIVE_SIZE * 2:
                kept = sorted(archive.items(), key=lambda item: -item[1]["score"])[: settings.ARCHIVE_SIZE]
                archive = dict(kept)
            self.log(f"  level {depth}: {len(pool)} new patterns, best score {beam[0][2]:+.3f}")
        return archive

    def _pattern_words(self, key):
        words = self.words[key[0]].copy()
        for i in key[1:]:
            words &= self.words[i]
        return words

    def candidates(self, archive, limit):
        rows = []
        for key, record in archive.items():
            span = int(max(self.spans[list(key)]))
            if self.min_span <= span <= self.max_span:
                rows.append((key, record, span))
        rows.sort(key=lambda item: -item[1]["score"])
        chosen = []
        chosen_words = np.zeros((limit, self.words.shape[1]), dtype=np.uint64)
        chosen_n = np.zeros(limit, dtype=np.float64)
        for key, record, span in rows:
            words = self._pattern_words(key)
            n = float(np.bitwise_count(words).sum(dtype=np.int64))
            k = len(chosen)
            if k:
                inter = np.bitwise_count(chosen_words[:k] & words).sum(axis=1, dtype=np.int64)
                jaccard = inter / np.maximum(chosen_n[:k] + n - inter, 1.0)
                if (jaccard >= settings.MAX_JACCARD).any():
                    continue
            chosen.append((key, record, span))
            chosen_words[k] = words
            chosen_n[k] = n
            if len(chosen) >= limit:
                break
        return chosen
