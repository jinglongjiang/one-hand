import json
import unittest

import torch
from p4.benchmark import tensor_probe


class BenchmarkTests(unittest.TestCase):
    def test_three_distinct_workloads_have_finite_timing(self):
        torch.set_num_threads(1)
        result = tensor_probe(torch, 'cpu', 3)
        self.assertEqual(set(result), {'serial_value_proxy', 'batched_actions_proxy', 'training_batch_proxy'})
        for row in result.values():
            self.assertEqual(row['repetitions'], 3)
            self.assertGreater(row['elapsed_seconds'], 0)
            self.assertGreater(row['per_second'], 0)
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
