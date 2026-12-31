import unittest

from foodyrec.models.train import should_stop


class EarlyStoppingPolicy(unittest.TestCase):
    def test_default_patience_is_epochs_not_eval_checks(self):
        self.assertFalse(should_stop(25,10))
        self.assertTrue(should_stop(30,10))

    def test_fixed_budget_diagnostic_does_not_stop_on_validation_dip(self):
        self.assertFalse(should_stop(300,10,enabled=False))

    def test_improved_checkpoint_resets_counter(self):
        self.assertFalse(should_stop(30,25))


if __name__=='__main__':unittest.main()
