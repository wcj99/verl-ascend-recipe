# SPDX-License-Identifier: Apache-2.0
"""CPU checks for Qwen4 FSDP-Turbo router replay and LM head precision."""

import unittest
from types import SimpleNamespace

import torch

from verl.workers.engine.fsdp.fsdp_turbo_impl import _Float32LMHead
from verl.workers.engine.fsdp.qwen4_routing import Qwen4Routing


class Gate(torch.nn.Module):
    norm_topk_prob = True

    def forward(self, logits):
        values, ids = logits.softmax(-1).topk(2)
        return logits, values / values.sum(-1, keepdim=True), ids


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        self.gates = [Gate(), Gate()]
        layers = [SimpleNamespace(mlp=SimpleNamespace(gate=gate)) for gate in self.gates]
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
            config=SimpleNamespace(text_config=SimpleNamespace(num_experts_per_tok=2)),
        )
        self.routing = Qwen4Routing(model)
        self.routing.begin_replay()
        self.addCleanup(self.routing.clear)
        self.tokens = torch.nested.nested_tensor([torch.tensor([23, 24, 25])], layout=torch.jagged)

    def test_recompute_uses_layer_routes_and_local_weights(self):
        targets = torch.tensor([[[2, 3], [3, 2]], [[0, 2], [1, 2]], [[0, 0], [0, 0]]], dtype=torch.int16)
        routes = torch.nested.nested_tensor([targets], layout=torch.jagged)
        self.routing.prepare({"input_ids": self.tokens, "routed_experts": routes}, pad_size=1)
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]] * 4, requires_grad=True)
        for layer in (0, 1, 1, 0):
            _, weights, ids = self.gates[layer](logits)
            torch.testing.assert_close(ids[:2], targets[:2, layer].long())
            # The uncaptured final token and the packed padding row keep native routing.
            torch.testing.assert_close(ids[2:], torch.tensor([[0, 1], [0, 1]]))
            torch.testing.assert_close(weights, logits.gather(1, ids).softmax(-1))
            weights[:, 0].sum().backward()
        self.assertEqual((self.routing.num_fired, self.routing.num_targets), (2, 2))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        self.routing.clear()
        _, _, ids = self.gates[0](logits)
        torch.testing.assert_close(ids, logits.topk(2).indices)

    def test_replayed_subset_normalization(self):
        targets = torch.tensor([[[2, 3], [1, 2]]], dtype=torch.int16).expand(3, -1, -1)
        self.routing.prepare({"input_ids": self.tokens, "routed_experts": targets}, pad_size=0)
        logits = torch.tensor([[200.0, 2.0, 1.0, 0.0]] * 3, requires_grad=True)
        _, weights, ids = self.gates[0](logits)
        torch.testing.assert_close(ids, targets[:, 0].long())
        torch.testing.assert_close(weights, logits[:, 2:].softmax(-1))
        weights[:, 0].sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[:, 2:].abs().sum().item(), 0)

        self.gates[1].norm_topk_prob = False
        ordinary = torch.tensor([[3.0, 2.0, 1.0, 0.0]] * 3)
        _, weights, ids = self.gates[1](ordinary)
        torch.testing.assert_close(ids, targets[:, 1].long())
        torch.testing.assert_close(weights, ordinary.softmax(-1)[:, 1:3])

    def test_reject_missing_or_misshaped_routes(self):
        with self.assertRaisesRegex(RuntimeError, "Missing rollout routes"):
            self.routing.prepare({"input_ids": self.tokens}, pad_size=0)
        with self.assertRaisesRegex(ValueError, "expected"):
            self.routing.prepare({"input_ids": self.tokens, "routed_experts": torch.zeros(3, 1, 2)}, pad_size=0)

    def test_chunked_loss_receives_original_parameters_and_labels(self):
        head = _Float32LMHead(4, 8, bias=False, dtype=torch.bfloat16)
        hidden = torch.randn(3, 4, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.tensor([0, 1, 2])

        def loss_function(states, weight, bias, targets):
            self.assertIs(states, hidden)
            self.assertIs(weight, head.weight)
            self.assertIsNone(bias)
            self.assertIs(targets, labels)
            logits = torch.nn.functional.linear(states.float(), weight.float())
            return torch.nn.functional.cross_entropy(logits, targets)

        loss = head(hidden, loss_function=loss_function, labels=labels)
        self.assertEqual(loss.ndim, 0)
        loss.backward()
        for param in (hidden, head.weight):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_fp32_projection_keeps_bf16_parameters_and_gradients(self):
        old = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
        head = _Float32LMHead(old.in_features, old.out_features, bias=False, device="meta")
        head.weight = old.weight
        hidden = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = head(hidden)
        reference = torch.nn.functional.linear(hidden.float(), old.weight.float())
        self.assertEqual(logits.dtype, torch.float32)
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        self.assertIs(head.weight, old.weight)
        self.assertEqual(list(head.state_dict()), ["weight"])
        logits.log_softmax(-1).mean().backward()
        for param in (hidden, old.weight):
            self.assertEqual(param.grad.dtype, torch.bfloat16)
            self.assertGreater(param.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
