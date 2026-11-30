import unittest

from person4_backtest import backtest, nonoverlapping_positions


class BacktestTests(unittest.TestCase):
    def test_charges_entry_and_final_exit_fees(self):
        rows = [
            ("2020-01-01", "2020-01-02", 0.1),
            ("2020-01-02", "2020-01-03", 0.0),
        ]
        daily, summary = backtest("long", [1, 1], rows, 0.001)

        self.assertAlmostEqual(daily[0]["net_return"], 0.099)
        self.assertAlmostEqual(daily[1]["net_return"], -0.001)
        self.assertAlmostEqual(summary["total_return"], 1.099 * 0.999 - 1)
        self.assertEqual(summary["turnover_units"], 2)

    def test_flat_position_has_no_market_exposure(self):
        rows = [("2020-01-01", "2020-01-02", 0.1)]
        daily, summary = backtest("flat", [0], rows, 0.001)

        self.assertEqual(daily[0]["net_return"], 0)
        self.assertEqual(summary["total_return"], 0)
        self.assertEqual(summary["turnover_units"], 0)

    def test_model_signal_is_held_for_five_sessions(self):
        positions = nonoverlapping_positions([1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 0, 1])

        self.assertEqual(positions, [1] * 5 + [-1] * 5 + [0] * 2)


if __name__ == "__main__":
    unittest.main()
