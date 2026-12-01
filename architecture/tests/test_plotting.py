"""Date-time plot formatting and valid-period checks."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plotting import delay_figure
import matplotlib.dates as mdates


class PlotChecks(unittest.TestCase):
    def test_full_date_and_time_ticks_and_three_series(self):
        stamps=[datetime(2025,12,1,tzinfo=timezone.utc)+timedelta(minutes=15*i) for i in range(8)]
        figure,axes=delay_figure(stamps,np.ones((8,3)))
        label=axes[-1].xaxis.get_major_formatter()(mdates.date2num(stamps[0]))
        self.assertEqual(label,'01.12.2025\n00:00')
        self.assertEqual(len(figure.axes),3)
        self.assertTrue(all(len(axis.lines[0].get_ydata())==8 for axis in axes))

    def test_empty_or_reversed_period_is_rejected(self):
        at=datetime(2025,12,1,tzinfo=timezone.utc)
        for start,end in ((at+timedelta(days=1),None),(at+timedelta(days=1),at)):
            with self.assertRaises(ValueError):
                delay_figure([at],np.ones((1,3)),start,end)


if __name__=='__main__': unittest.main()
