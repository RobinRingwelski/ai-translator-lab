"""Solve for ingredients: numbers = amount1 x ingredient1 + amount2 x ingredient2 + ..."""

import torch
from torch.nn.functional import normalize

from sentences import NEW_ENGLISH, NEW_GERMAN, NEW_TOPICS, NEW_TOPICS_GERMAN, TOPICS, TOPICS_GERMAN, plain

STAGE, INGREDIENTS, SPARSITY, STARTS = 6, 8, 0.05, 10
topics = list(TOPICS)
labels = ["German", "English"] + topics


def collect(english, german, plain_en, plain_de):
    """All texts, plus the answer key: [text, label] true or false."""
    texts, key = [], []
    for lang, group, rest in [("English", english, plain_en), ("German", german, plain_de)]:
        for topic, lines in [*((t, group[t].splitlines()) for t in topics), (None, rest)]:
            texts += lines
            key += [[name in (lang, topic) for name in labels]] * len(lines)
    return texts, torch.tensor(key)


def amounts(x, parts, sparsity, steps=200, start=None):
    """Solve for the amounts. x: [text, number], parts: [start, ingredient, number]"""
    gram, pull = parts @ parts.mT, x @ parts.mT - sparsity
    rate = 1 / torch.linalg.matrix_norm(gram, 2)[:, None, None]
    a = torch.zeros_like(pull) if start is None else start
    fast, t = a, 1.0
    for _ in range(steps):
        new = (fast + rate * (pull - fast @ gram)).clamp(min=0)
        t2 = (1 + (1 + 4 * t * t) ** 0.5) / 2
        fast, a, t = new + (t - 1) / t2 * (new - a), new, t2
    return a


def solve(x, k, sparsity, seed=0, rounds=150, starts=STARTS):
    """Solve for ingredients from several random starts. Returns them and each start's error."""
    gen = torch.Generator().manual_seed(seed)
    parts = normalize(torch.randn(starts, k, len(x), generator=gen).to(x.device) @ x, dim=-1)
    a = None
    for _ in range(rounds):
        a = amounts(x, parts, sparsity, 20, a)
        parts = torch.linalg.solve(a.mT @ a + 1e-4 * torch.eye(k, device=x.device), a.mT @ x)
        size = parts.norm(dim=-1, keepdim=True)
        # An unused ingredient gets a fresh random guess.
        fresh = normalize(torch.randn(starts, k, len(x), generator=gen).to(x.device) @ x, dim=-1)
        parts = torch.where(size > 1e-6, parts / size.clamp(min=1e-6), fresh)
        a = a * size.mT
    a = amounts(x, parts, sparsity)
    error = ((x - a @ parts) ** 2).sum((1, 2)) / 2 + sparsity * a.sum((1, 2))
    return parts, a, error


def answer_key():
    """The sentences to solve and the NEW ones to test, each with their labels."""
    return (collect(TOPICS, TOPICS_GERMAN, plain("English"), plain("German")),
            collect(NEW_TOPICS, NEW_TOPICS_GERMAN, NEW_ENGLISH, NEW_GERMAN))
