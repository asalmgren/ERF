# Perlmutter GPU build of the Satartia case (heavy-gas-species branch).
# Build from this directory, or set ERF_HOME to the clone of the branch, e.g.
#   make -j16 ERF_HOME=$HOME/ERF
# The AMReX submodule of that clone is used (git clone --recursive), not an external AMReX.
COMP = gnu
PRECISION = DOUBLE

TINY_PROFILE = TRUE

USE_MPI  = TRUE
USE_OMP  = FALSE
USE_CUDA = TRUE

DEBUG = FALSE
TEST  = FALSE
USE_ASSERTION = FALSE

# Not needed: the terrain is read from a text file, and the run is fully compressible (no FFT)
USE_NETCDF = FALSE
USE_FFT    = FALSE

ERF_HOME ?= ../../../..
ERF_PROBLEM_DIR = $(ERF_HOME)/Exec
Bpack := $(ERF_PROBLEM_DIR)/Make.package
Blocs := $(ERF_PROBLEM_DIR)
include $(ERF_HOME)/Exec/Make.ERF
