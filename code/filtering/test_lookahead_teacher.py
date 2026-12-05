"""CPU checks for pooled rank/margin targets and joint-deletion search."""
import math
import unittest

from filtering.lookahead_teacher import enumerate_actions, generate_trajectory


SENTENCES = ["Alpha candidate satisfies the first condition.",
             "Beta candidate satisfies the second condition.",
             "Gamma candidate satisfies the third condition.",
             "Delta candidate satisfies the fourth condition."]


def example(count=3):
    return {"query_id": "question_turn0", "question_id": "question",
            "query": "Which candidate fits?", "reasoning": "\n".join(SENTENCES[:count])}


def scorer(margins, fallback=-0.9):
    seen = []

    def score(texts):
        seen.extend(texts)
        return [[margins.get(tuple(i for i, sentence in enumerate(SENTENCES) if sentence in text), fallback), 0.0]
                for text in texts]

    return score, seen


class LookaheadTeacherTests(unittest.TestCase):
    def test_joint_deletion_escapes_greedy_stop(self):
        margins = {(0, 1, 2): 0.1, (0, 1): 0.0, (0, 2): 0.0, (1, 2): 0.0, (2,): 0.3}
        score, seen = scorer(margins)
        greedy = generate_trajectory(example(), score, 0)
        self.assertEqual(greedy["retained_indices"], [0, 1, 2])
        observed_states = []
        lookahead = generate_trajectory(example(), score, 0, mode="lookahead", on_state=observed_states.append)
        self.assertEqual(lookahead["actions"], [{"drop_indices": [0, 1]}, {"stop": True}])
        self.assertEqual(lookahead["retained_indices"], [2])
        self.assertEqual(lookahead["states"][1]["original_indices"], [2])
        self.assertEqual(lookahead["states"][1]["candidate_actions"], [[2], []])
        self.assertEqual(lookahead["final_reasoning"], SENTENCES[2])
        self.assertGreater(lookahead["final_margin"], greedy["final_margin"])
        self.assertEqual(observed_states, lookahead["states"])

    def test_action_order_is_structural_and_capped(self):
        self.assertEqual(enumerate_actions([0, 2, 5, 9], 4),
                         [[0], [2], [5], [9], [0, 2], [2, 5], [5, 9], [0, 5], []])
        self.assertEqual(enumerate_actions([0, 2], 128), [[0], [2], [0, 2], []])
        self.assertEqual(enumerate_actions([0, 2], 0), [[0], [2], []])
        self.assertEqual(enumerate_actions([], 128), [[]])
        score, _ = scorer({})
        result = generate_trajectory(example(4), score, 0, mode="lookahead", max_pairs=2)
        self.assertEqual(result["states"][0]["candidate_actions"], enumerate_actions([0, 1, 2, 3], 2))

    def test_exact_ties_stop_and_empty_reasoning_is_valid(self):
        score = lambda texts: [[0.2, 0.1] for _ in texts]
        result = generate_trajectory(example(), score, 0, mode="lookahead")
        self.assertEqual(result["retained_indices"], [0, 1, 2])
        self.assertEqual(result["states"][0]["target_action"], len(result["states"][0]["candidate_actions"]) - 1)
        empty = example(0)
        result = generate_trajectory(empty, score, 0, mode="lookahead")
        self.assertEqual(result["states"][0]["candidate_actions"], [[]])
        self.assertEqual(result["candidate_queries"], 1)

    def test_known_positive_rank_precedes_margin_and_uses_pessimistic_ties(self):
        scores = {tuple(range(3)): [0.0, 0.0, 0.0], (1, 2): [0.0, 0.5, 0.4],
                  (0, 2): [0.0, -0.01, 0.01], (0, 1): [0.0, -0.2, -0.1],
                  (0,): [0.0, 0.0, 0.0], (1,): [0.0, 0.0, 0.0], (2,): [0.0, 0.0, 0.0], (): [0.0, 0.0, 0.0]}
        def score(texts):
            return [scores[tuple(i for i, sentence in enumerate(SENTENCES) if sentence in text)] for text in texts]
        result = generate_trajectory(example(), score, 0)
        self.assertEqual(result["initial_rank"], 3)
        self.assertEqual(result["final_rank"], 1)
        self.assertEqual(result["actions"][0], {"drop_indices": [2]})

    def test_score_cache_reuses_texts_and_budget_never_emits_partial_action_set(self):
        margins = {(0, 1, 2): 0.0, (1, 2): 0.1, (2,): 0.2, (): 0.3}
        score, seen = scorer(margins)
        result = generate_trajectory(example(), score, 0, mode="lookahead")
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(result["candidate_queries"], len(seen))
        self.assertGreater(result["cache_hits"], 0)
        score, seen = scorer(margins)
        capped = generate_trajectory(example(), score, 0, mode="lookahead", max_candidates=2)
        self.assertEqual(capped["stop_reason"], "candidate_budget")
        self.assertEqual(capped["candidate_queries"], 1)
        self.assertEqual(capped["retained_indices"], [0, 1, 2])
        self.assertEqual(capped["states"][0]["candidate_actions"], [[]])
        self.assertTrue(capped["states"][0]["budget_exhausted"])
        self.assertEqual(capped["states"][0]["omitted_actions"], 6)

    def test_inputs_and_scores_are_validated(self):
        valid = lambda texts: [[0.2, 0.0] for _ in texts]
        for kwargs in [{"mode": "beam"}, {"max_pairs": -1}, {"max_candidates": 0}]:
            with self.assertRaises(ValueError):
                generate_trajectory(example(), valid, 0, **kwargs)
        for positive in [-1, 2, True, 0.5]:
            with self.assertRaises(ValueError):
                generate_trajectory(example(), valid, positive)
        for indices in [[2, 1], [0, 0], [-1], [True]]:
            with self.assertRaises(ValueError):
                enumerate_actions(indices)
        for bad in [lambda texts: [], lambda texts: [[math.nan, 0.0] for _ in texts],
                    lambda texts: [[0.0] for _ in texts]]:
            with self.assertRaises(ValueError):
                generate_trajectory(example(), bad, 0)
        calls = 0
        def inconsistent(texts):
            nonlocal calls
            calls += 1
            return [[0.2] * (2 if calls == 1 else 3) for _ in texts]
        with self.assertRaisesRegex(ValueError, "columns changed"):
            generate_trajectory(example(), inconsistent, 0)


if __name__ == "__main__":
    unittest.main()
