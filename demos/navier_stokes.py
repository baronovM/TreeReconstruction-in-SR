# Incompressible Navier-Stokes equations. Run with python -m demos.navier_stokes [--quick].
from demos.common import run_model

run_model('navier_stokes', repeats=10, trials=10, alphas=21)
