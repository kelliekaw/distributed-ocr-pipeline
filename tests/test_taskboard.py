"""Unit tests for the master's shared state (no network, no Tesseract).
Run: python -m unittest discover tests"""
import os
import random
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from master import DONE, PENDING, TaskBoard  # noqa: E402


class TaskBoardTest(unittest.TestCase):
    def test_reassignment_and_duplicate_rejection(self):
        board = TaskBoard(["a.png", "b.png"], min_workers=0)
        t1 = board.get_task("w1")
        self.assertEqual(t1, (1, "a.png"))
        # w1 fails: its image goes back to the front of the queue
        self.assertEqual(board.release_worker("w1"), ["a.png"])
        self.assertEqual(board.tasks[1]["state"], PENDING)
        self.assertEqual(board.get_task("w2"), (1, "a.png"))
        self.assertTrue(board.complete("w2", 1, "x", 1.0))
        # A late result for the same image is rejected
        self.assertFalse(board.complete("w1", 1, "y", 1.0))
        self.assertEqual(board.results[1]["text"], "x")
        self.assertEqual(board.duplicates_rejected, 1)

    def test_idle_worker_waits_for_reassigned_image(self):
        board = TaskBoard(["a.png"], min_workers=0)
        board.get_task("w1")
        got = []
        waiter = threading.Thread(target=lambda: got.append(board.get_task("w2")))
        waiter.start()
        time.sleep(0.2)
        self.assertTrue(waiter.is_alive(), "w2 must wait, not shut down, while a.png is in progress")
        board.release_worker("w1")
        waiter.join(timeout=2)
        self.assertEqual(got, [(1, "a.png")])

    def test_shutdown_when_all_done(self):
        board = TaskBoard(["a.png"], min_workers=0)
        board.get_task("w1")
        board.complete("w1", 1, "x", 1.0)
        self.assertIsNone(board.get_task("w2"))
        self.assertTrue(board.all_done.is_set())

    def test_disconnect_before_dispatch_does_not_count_towards_min_workers(self):
        board = TaskBoard(["a.png"], min_workers=2)
        board.register_worker()
        board.register_worker()
        board.unregister_worker()  # second worker leaves before the first dispatch
        got = []
        waiter = threading.Thread(target=lambda: got.append(board.get_task("w1")))
        waiter.start()
        time.sleep(0.2)
        self.assertTrue(waiter.is_alive(), "must wait: only 1 of 2 required workers is connected")
        self.assertIsNone(board.first_dispatch)
        board.register_worker()  # a replacement joins
        waiter.join(timeout=2)
        self.assertEqual(got, [(1, "a.png")])

    def test_many_threads_with_random_failures(self):
        n_images = 300
        board = TaskBoard([f"{i:04d}.png" for i in range(n_images)], min_workers=0)

        def worker(name):
            generation = 0
            while True:
                wid = f"{name}.{generation}"
                task = board.get_task(wid)
                if task is None:
                    return
                if random.random() < 0.1:  # simulate a crash mid-task
                    board.release_worker(wid)
                    generation += 1
                    continue
                board.complete(wid, task[0], task[1], 1.0)

        threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "deadlock")
        self.assertEqual(len(board.results), n_images)
        self.assertTrue(all(t["state"] == DONE for t in board.tasks.values()))
        self.assertEqual(sorted(r["filename"] for r in board.results.values()),
                         sorted(t["filename"] for t in board.tasks.values()))


if __name__ == "__main__":
    unittest.main()
