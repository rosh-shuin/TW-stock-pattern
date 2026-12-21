import numpy as np


class BitIndex:
    def __init__(self, mask, y, baseline=None):
        t, s = np.nonzero(mask)
        self.t, self.s = t, s
        self.y = y[t, s].astype(np.float64)
        self.n = len(t)
        dates, starts, counts = np.unique(t, return_index=True, return_counts=True)
        self.dates = dates
        self.counts = counts
        words = (counts + 63) // 64
        self.word_start = np.concatenate([[0], np.cumsum(words)[:-1]]).astype(np.int64)
        self.n_words = int(words.sum())
        rank = np.arange(self.n) - np.repeat(starts, counts)
        self.pos = np.repeat(self.word_start * 64, counts) + rank
        self.date_of_obs = np.repeat(np.arange(len(dates)), counts)
        if baseline is None:
            sums = np.bincount(self.date_of_obs, weights=self.y, minlength=len(dates))
            baseline = sums / np.maximum(counts, 1)
        self.baseline = np.asarray(baseline, dtype=np.float64)
        self.ywords = self.pack(self.y > 0.5)

    def pack(self, values):
        bits = np.zeros(self.n_words * 64, dtype=bool)
        bits[self.pos] = values
        return np.packbits(bits, bitorder="little").view("<u8")

    def gather_pack(self, matrix):
        return self.pack(matrix[self.t, self.s])

    def unpack(self, words):
        bits = np.unpackbits(words.view(np.uint8), bitorder="little").astype(bool)
        return bits[self.pos]

    def date_counts(self, words2d):
        counts = np.bitwise_count(words2d)
        per_date = np.add.reduceat(counts, self.word_start, axis=-1, dtype=np.int64)
        wins = np.add.reduceat(np.bitwise_count(words2d & self.ywords), self.word_start, axis=-1, dtype=np.int64)
        return per_date, wins
