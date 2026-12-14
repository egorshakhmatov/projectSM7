"""Date-time plot formatting and valid-period checks."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plotting import (delay_figure,date_period,shift_day,parse_chart_date,parse_chart_bound,
                      PROJECT_TZ,open_delay_chart,VIEW_MODES,SCALE_MODES,UNIT_MODES)
import matplotlib.dates as mdates


class PlotChecks(unittest.TestCase):
    def test_full_date_and_time_ticks_and_three_series(self):
        stamps=[datetime(2025,12,1,tzinfo=timezone.utc)+timedelta(minutes=15*i) for i in range(8)]
        figure,axes=delay_figure(stamps,np.ones((8,3)))
        label=axes[-1].xaxis.get_major_formatter()(mdates.date2num(stamps[0]))
        self.assertEqual(label,'30.11.2025\n18:00')
        self.assertEqual(len(figure.axes),3)
        self.assertTrue(all(len(axis.lines[0].get_ydata())==8 for axis in axes))

    def test_shared_scale_uses_all_selected_roads_and_stays_linked(self):
        at=datetime(2025,12,1,tzinfo=PROJECT_TZ)
        stamps=[at+timedelta(minutes=15*i) for i in range(4)]
        values=np.array([[.1, .4, .6],[.2,.5,1.8],[.1,.2,1.2],[90,80,70]])
        figure,axes=delay_figure(stamps,values,at,stamps[2])
        limits=[a.get_ylim() for a in axes]
        self.assertEqual(limits,[limits[0]]*3)
        self.assertGreaterEqual(limits[0][1],1.8)
        self.assertLess(limits[0][1],3)
        self.assertEqual(limits[0][0],0)
        axes[1].set_ylim(.1,.5)
        self.assertTrue(all(a.get_ylim()==(.1,.5) for a in axes))
        figure.clear()

    def test_global_scale_overlay_and_units(self):
        at=datetime(2025,12,1,tzinfo=PROJECT_TZ)
        stamps=[at+timedelta(days=i) for i in range(3)]
        values=np.array([[1,2,3],[2,3,4],[3,4,5]])
        f,a=delay_figure(stamps,values,at,at,global_scale=True)
        g,b=delay_figure(stamps,values,stamps[1],stamps[1],global_scale=True,combined=True)
        self.assertEqual(a[0].get_ylim(),b[0].get_ylim())
        self.assertEqual(len(b[0].lines),3)
        h,c=delay_figure(stamps,values,seconds=True,combined=True)
        self.assertEqual(c[0].get_ylabel(),'Задержка, с')
        np.testing.assert_allclose(c[0].lines[1].get_ydata(),values[:,1]*60)
        self.assertGreaterEqual(c[0].get_ylim()[1],300)
        for figure in (f,g,h):figure.clear()
        f,a=delay_figure(stamps,np.zeros_like(values))
        self.assertGreater(a[0].get_ylim()[1],0)
        f.clear()

    def test_day_week_month_and_date_only_end(self):
        day=date(2024,2,29)
        begin,end=date_period(day)
        self.assertEqual(begin,datetime(2024,2,29,tzinfo=PROJECT_TZ))
        self.assertEqual(end,begin+timedelta(hours=23,minutes=45))
        self.assertEqual(parse_chart_date('29.02.2024'),day)
        self.assertEqual(parse_chart_bound('2024-02-29',is_end=True),end)
        self.assertEqual(parse_chart_bound('29.02.2024 10:15'),begin+timedelta(hours=10,minutes=15))
        self.assertEqual(date_period(day,'7 дней')[1],end+timedelta(days=6))
        a,b=date_period(day,'Месяц')
        self.assertEqual(a.date(),date(2024,2,1))
        self.assertEqual(b,end)
        self.assertEqual(shift_day(day,'Месяц',1),date(2024,3,1))
        self.assertEqual(shift_day(date(2025,12,31),'День',1),date(2026,1,1))

    def test_empty_or_reversed_period_is_rejected(self):
        at=datetime(2025,12,1,tzinfo=timezone.utc)
        for start,end in ((at+timedelta(days=1),None),(at+timedelta(days=1),at)):
            with self.assertRaises(ValueError):
                delay_figure([at],np.ones((1,3)),start,end)


class PlotWindowChecks(unittest.TestCase):
    def test_ui_date_navigation_scale_and_overlay(self):
        import tkinter as tk
        from tkinter import ttk
        import gc
        start=datetime(2025,12,13,tzinfo=PROJECT_TZ)
        stamps=[start+timedelta(minutes=15*i) for i in range(3*96)]
        values=np.array([[i%96/100, i%96/50, i%96/25 + i//96] for i in range(len(stamps))])
        root=tk.Tk()
        root.withdraw()
        errors=[]
        root.report_callback_exception=lambda *err:errors.append(err)
        window=None
        def widgets(parent):
            for widget in parent.winfo_children():
                yield widget
                yield from widgets(widget)
        try:
            with patch('plotting.delay_series',return_value=(stamps,values)), patch('plotting.delay_figure',wraps=delay_figure) as draw:
                window=open_delay_chart(root)
                root.update()
                controls=list(widgets(window))
                buttons={w.cget('text'):w for w in controls if isinstance(w,ttk.Button)}
                choices={tuple(w['values']):w for w in controls if isinstance(w,ttk.Combobox)}
                date_entry=next(w for w in controls if isinstance(w,ttk.Entry) and w.get()=='2025-12-15')
                date_entry.delete(0,'end')
                date_entry.insert(0,'14.12.2025')
                buttons['Показать дату'].invoke()
                root.update()
                self.assertEqual(draw.call_args.args[2].date(),date(2025,12,14))
                figure=draw.call_args.kwargs['figure']
                self.assertEqual(len(figure.axes),3)
                self.assertEqual(len(set(a.get_ylim() for a in figure.axes)),1)
                buttons['←'].invoke()
                root.update()
                self.assertEqual(draw.call_args.args[2].date(),date(2025,12,13))
                buttons['→'].invoke()
                root.update()
                self.assertEqual(draw.call_args.args[2].date(),date(2025,12,14))
                view=choices[VIEW_MODES]
                view.current(1);view.event_generate('<<ComboboxSelected>>')
                root.update()
                self.assertEqual(len(figure.axes),1)
                self.assertTrue(draw.call_args.kwargs['combined'])
                scale=choices[SCALE_MODES]
                scale.current(1);scale.event_generate('<<ComboboxSelected>>')
                root.update()
                self.assertTrue(draw.call_args.kwargs['global_scale'])
                y=figure.axes[0].get_ylim()[1]
                buttons['←'].invoke()
                root.update()
                self.assertEqual(figure.axes[0].get_ylim()[1],y)
                unit=choices[UNIT_MODES]
                unit.current(1);unit.event_generate('<<ComboboxSelected>>')
                root.update()
                self.assertTrue(draw.call_args.kwargs['seconds'])
                self.assertAlmostEqual(figure.axes[0].get_ylim()[1],y*60)
                self.assertFalse(errors)
        finally:
            if window is not None:
                window.tk.call(window.protocol('WM_DELETE_WINDOW'))
            root.destroy()
            gc.collect()
            self.assertFalse(errors)


if __name__=='__main__': unittest.main()
