"""
Smoke-test the scripts in examples/.

The examples are user-facing documentation, but nothing executed them, so several
broke silently during the v3.6.0 refactor (removed cum_births, fp.pars and
fp.MultiSim). Running them here means that breakage shows up as a test failure.

Each script runs in the test process, as __main__, with every sim it makes cut to the
last few years of its time span (and at most 500 agents), so that the suite stays quick;
the examples themselves are unchanged. The two slowest examples are instead imported
and run in pieces, or smaller.
"""

import os
import re
import runpy
from unittest import mock
import sciris as sc
import pytest
import matplotlib.pyplot as plt
import fpsim as fp

examples_dir = sc.thispath(__file__).parent / 'examples'

# The calibration examples run full Optuna studies, which are far too slow for CI
skip_scripts = ['example_calib_auto.py', 'example_calib_manual.py']

# These are slow as written, so they are run in pieces, or smaller, by the tests below
split_scripts = ['example_add_method.py', 'example_dmpasc.py']

scripts = sorted(p.name for p in examples_dir.glob('*.py') if p.name not in skip_scripts + split_scripts)

# Every scenario function in example_add_method.py, each run as its own test
add_method_file = examples_dir / 'example_add_method.py'
add_method_scens = re.findall(r'^def (scenario_\w+)\(', add_method_file.read_text(), flags=re.M)


quick_years = 6 # Each sim runs over the last 6 years of its span, which still includes every example's scenario years
max_agents = 500


def quick_pars(pars, remap_pars=fp.Sim.remap_pars, defaults=fp.make_sim_pars()):
    """ Remap the pars as fp.Sim does, then cut the sim to its last few years, and fewer agents """
    pars = remap_pars(pars)
    stop = pars.get('stop', defaults.stop)
    pars['start'] = max(pars.get('start', defaults.start), stop - quick_years)
    pars['n_agents'] = min(pars.get('n_agents', defaults.n_agents), max_agents)
    return pars


@pytest.mark.filterwarnings('ignore:FigureCanvasAgg is non-interactive') # From plt.show(), which does nothing here
@pytest.mark.parametrize('script', scripts)
def test_example(script):
    """ Run an example script, with quicker sims, and check it runs cleanly """
    cwd = os.getcwd()
    try:
        os.chdir(examples_dir)
        with mock.patch.object(fp.Sim, 'remap_pars', staticmethod(quick_pars)): # Every fp.Sim passes its pars through this
            runpy.run_path(str(examples_dir / script), run_name='__main__')
    finally:
        os.chdir(cwd)
        plt.close('all')
    return


@pytest.mark.parametrize('scen', add_method_scens)
def test_example_add_method(scen):
    """ Run one scenario of example_add_method.py, and plot it, as main() does """
    ex = sc.importbypath(add_method_file)
    ex.PARS = dict(ex.PARS, n_agents=500, start=2009, stop=2012)  # Shorter, still spanning INTRODUCTION_YEAR
    out = getattr(ex, scen)()
    if isinstance(out, dict):
        fig = ex.plot_duration_comparison(out)
    else:
        fig = ex.plot_scenario_comparison(*out, scen)
    plt.close(fig)
    return out


def test_example_dmpasc():
    """ Run example_dmpasc.py, smaller and starting later (but spanning all its intervention years) """
    ex = sc.importbypath(examples_dir / 'example_dmpasc.py')
    ex.main(do_save=False, do_show=False, workers=1, n_agents=200, start=2024, stop=2041)
    return


if __name__ == '__main__':
    for script in scripts:
        print(f'Running {script}...')
        test_example(script)
    for scen in add_method_scens:
        test_example_add_method(scen)
    test_example_dmpasc()
    print('Done.')
