"""Tests for Layer E — Memory system."""

import torch
import pytest
from asemnx.memory.working_memory import WorkingMemory
from asemnx.memory.episodic_memory import EpisodicMemory
from asemnx.memory.neural_ltm import NeuralLongTermMemory
from asemnx.memory.compressor import SummaryCompressor


class TestWorkingMemory:
    def test_init_shape(self):
        wm = WorkingMemory(d_model=64, num_slots=32)
        mem = wm.initialize(2, torch.device("cpu"))
        assert mem.shape == (2, 32, 64)

    def test_read(self):
        wm = WorkingMemory(d_model=64, num_slots=32)
        mem = wm.initialize(2, torch.device("cpu"))
        query = torch.randn(2, 8, 64)
        out = wm.read(mem, query)
        assert out.shape == (2, 8, 64)

    def test_write(self):
        wm = WorkingMemory(d_model=64, num_slots=32)
        mem = wm.initialize(2, torch.device("cpu"))
        content = torch.randn(2, 4, 64)
        updated = wm.write(mem, content)
        assert updated.shape == (2, 32, 64)


class TestEpisodicMemory:
    def test_insert_and_retrieve(self):
        em = EpisodicMemory(d_model=64, capacity=100, top_k=4)
        # Insert some memories
        embeds = torch.randn(10, 64)
        em.insert(embeds)
        assert em.memory_count.item() == 10

        # Retrieve
        query = torch.randn(2, 8, 64)
        retrieved, scores = em.retrieve(query)
        assert retrieved.shape == (2, 4, 64)
        assert scores.shape == (2, 4)

    def test_inject(self):
        em = EpisodicMemory(d_model=64, capacity=100, top_k=4)
        x = torch.randn(2, 8, 64)
        retrieved = torch.randn(2, 4, 64)
        enriched = em.inject(x, retrieved)
        assert enriched.shape == (2, 8, 64)

    def test_empty_retrieve(self):
        em = EpisodicMemory(d_model=64, capacity=100, top_k=4)
        query = torch.randn(1, 4, 64)
        retrieved, scores = em.retrieve(query)
        assert retrieved.shape == (1, 4, 64)


class TestNeuralLTM:
    def test_read(self):
        ltm = NeuralLongTermMemory(d_model=64, memory_size=32)
        query = torch.randn(2, 8, 64)
        out = ltm.read(query)
        assert out.shape == (2, 8, 64)

    def test_write(self):
        ltm = NeuralLongTermMemory(d_model=64, memory_size=32)
        x = torch.randn(2, 8, 64)
        surprise = ltm.write(x)
        assert surprise.shape == (2,)
        assert (surprise >= 0).all() and (surprise <= 1).all()


class TestSummaryCompressor:
    def test_compression(self):
        comp = SummaryCompressor(d_model=64, compress_ratio=4)
        x = torch.randn(2, 32, 64)
        out = comp(x)
        assert out.shape == (2, 8, 64)  # 32/4 = 8

    def test_small_input(self):
        comp = SummaryCompressor(d_model=64, compress_ratio=4)
        x = torch.randn(1, 4, 64)
        out = comp(x)
        assert out.shape == (1, 1, 64)  # 4/4 = 1
