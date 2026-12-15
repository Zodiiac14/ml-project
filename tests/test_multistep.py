import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from retrieval.multistep import trajectory, prompt_ids, Q_OPEN, Q_CLOSE, R_OPEN, R_CLOSE


class MultiStepTests(unittest.TestCase):
    def test_bounded(self):
        lookup = Mock(return_value="passage")
        gen = Mock(side_effect=[("bad", -2., "q"), ("maybe", -.9, "q2"), ("yes", -.2, "q3")])
        r = trajectory("question", gen, lookup)
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(r["single"]["answer"], "maybe")
        self.assertEqual(r["single"]["operations"], 1)
        self.assertEqual(r["multi"]["answer"], "yes")
        self.assertEqual(r["multi"]["operations"], 2)
        self.assertGreaterEqual(r["multi"]["seconds"], r["single"]["seconds"])

    def test_direct_duplicate_failure(self):
        fetch = Mock(return_value="passage")
        r = trajectory("Q", lambda *_: ("done", -.1, "query"), fetch)
        self.assertEqual(r["multi"]["operations"], 0)
        generate = Mock(side_effect=[("x", -3., "Find Me"), ("x", -2., "find me?")])
        r = trajectory("Q", generate, fetch)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(r["multi"]["answer"], "")
        self.assertEqual(r["multi"]["reason"], "empty_or_duplicate_query")
        fetch.side_effect = TimeoutError()
        r = trajectory("Q", lambda *_: ("x", -1., "term"), fetch)
        self.assertEqual(r["multi"]["operations"], 1)
        self.assertEqual(r["multi"]["reason"], "retrieval_failed")

    def test_context_bound(self):
        lm = SimpleNamespace(encode=list, special={x:x for x in (Q_OPEN,Q_CLOSE,R_OPEN,R_CLOSE)})
        self.assertIsNone(prompt_ids(lm, "x"*2000, []))
        ids = prompt_ids(lm, "Q?", [("q", "x"*2000)]*2)
        self.assertLessEqual(len(ids), 1024-16)
        self.assertEqual(ids.count(R_CLOSE), 2)

    def test_pilot_grades_both_prefixes(self):
        from retrieval.multistep import pilot
        answers = iter([("unknown", -2.), ("guess", -1.), ("Paris", -.1)])
        def draft(*args, **kwargs):
            answer, score = next(answers)
            return [dict(answer=answer, mean_logprob=score)]
        lm = SimpleNamespace(encode=list, special={x:x for x in (Q_OPEN,Q_CLOSE,R_OPEN,R_CLOSE)},
                             eos_id=0, generate=draft, answer_from=lambda g: g)
        lookup = Mock(return_value=[[["France", "Paris is the capital of France."]]])
        sample = dict(id="fixture", source="popqa", prompt="What is the capital of France?", answers=["Paris"])
        result = pilot(lm, SimpleNamespace(fetch_many=lookup), [sample])
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(result["summary"]["single"]["accuracy"], 0.)
        self.assertEqual(result["summary"]["multi"]["accuracy"], 1.)
        self.assertEqual(result["summary"]["multi"]["operations"], 2)
