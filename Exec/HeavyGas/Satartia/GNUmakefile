# AMReX
COMP = gnu
PRECISION = DOUBLE

# Profiling
PROFILE       = FALSE
TINY_PROFILE  = TRUE
COMM_PROFILE  = FALSE
TRACE_PROFILE = FALSE
MEM_PROFILE   = FALSE
USE_GPROF     = FALSE

# Performance
USE_MPI = TRUE
USE_OMP = FALSE

USE_CUDA = FALSE    # TRUE for NVIDIA GPUs (USE_HIP / USE_SYCL for AMD / Intel)
USE_HIP  = FALSE
USE_SYCL = FALSE

# Debugging
DEBUG = FALSE

TEST = FALSE
USE_ASSERTION = FALSE

# Not needed: the terrain is read from a text file
USE_NETCDF = FALSE

# Not needed: the decks are fully compressible (no anelastic projection)
USE_FFT = FALSE

# GNU Make
# This case uses the generic problem in Exec, as the Real_Terrain cases do
ERF_HOME ?= ../../..
ERF_PROBLEM_DIR = $(ERF_HOME)/Exec
Bpack := $(ERF_PROBLEM_DIR)/Make.package
Blocs := $(ERF_PROBLEM_DIR)
include $(ERF_HOME)/Exec/Make.ERF
