"""Open a private copy of the shipped forecast; never alter its reference."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

HERE=Path(__file__).resolve().parent

def prepare_copy(destination,empty=False):
    session=json.loads((HERE/'session.json').read_text(encoding='utf-8'))
    shutil.copytree(HERE/session['forecast_directory'],destination,
        ignore=shutil.ignore_patterns('facts.json','imports','*.lock') if empty else shutil.ignore_patterns('*.lock'))
    return Path(destination)


def main():
    import tkinter as tk
    from tkinter import filedialog
    from monthly_forecast.ui import open_month
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--empty',action='store_true',help='Start with no uploaded facts')
    args=parser.parse_args()
    runtime=HERE.parents[1]/'.runtime';runtime.mkdir(exist_ok=True)
    parent=Path(tempfile.mkdtemp(prefix='external-replay-',dir=runtime))
    directory=prepare_copy(parent/'forecast',empty=args.empty)
    original=filedialog.askopenfilename
    def choose_file(**kwargs):
        kwargs.setdefault('initialdir',str(HERE))
        return original(**kwargs)
    filedialog.askopenfilename=choose_file
    root=tk.Tk();root.withdraw();window=open_month(root,directory)
    window.protocol('WM_DELETE_WINDOW',root.destroy)
    root.mainloop()


if __name__=='__main__':main()
