import copy
import unittest
from collections import Counter
import pipeline as p
from .sampling import select_origins,describe


class SamplingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.rows=p.load_data()

    def test_all_hours_and_quarters_balanced_in_each_split(self):
        for split in ('train','validation','test'):
            origins=select_origins(self.rows,split);info=describe(self.rows,origins)
            self.assertEqual(set(info['hours']),set(range(24)))
            self.assertEqual(set(info['quarters']),{0,15,30,45})
            self.assertLessEqual(max(info['hours'].values())-min(info['hours'].values()),1)
            self.assertLessEqual(max(info['quarters'].values())-min(info['quarters'].values()),2)
            self.assertEqual(len(origins),len({self.rows[i]['timestamp'][:10] for i in origins}))
            for i in origins:
                self.assertEqual(self.rows[i-1535]['split'],split)
                self.assertEqual(self.rows[i+2880]['split'],split)

    def test_deterministic_and_independent_of_delay_labels(self):
        modified=[dict(row,delay_A='999',delay_B='0',delay_C='555') for row in self.rows]
        for split in ('train','validation','test'):
            self.assertEqual(select_origins(self.rows,split).tolist(),select_origins(modified,split).tolist())

    def test_legacy_reproduces_original_fixed_clocks(self):
        expected={'train':'17:45','validation':'10:30','test':'02:00'}
        for split,clock in expected.items():
            origins=select_origins(self.rows,split,sampling='legacy_stride')
            self.assertEqual({self.rows[i]['timestamp'][11:16] for i in origins},{clock})


if __name__=='__main__':unittest.main()
