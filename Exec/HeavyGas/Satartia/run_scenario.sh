#!/bin/bash
# Run one wind scenario for the Satartia case in its own directory.
#
#   ./run_scenario.sh SPEED DIRECTION [NPROCS] [extra ERF inputs overrides...]
#
# SPEED is the wind speed [m/s] at 10 m above the local ground and DIRECTION is the
# direction the wind blows FROM [deg, meteorological: 270 = westerly].
# The run goes to scenarios/U<SPEED>_D<DIRECTION>/, or .../U<SPEED>_D<DIRECTION>_<TAG>/
# with TAG=name in the environment.  INPUTS=file runs another deck than inputs_satartia,
# and EXE=path another executable.
#   e.g.  ./run_scenario.sh 3 135 4 stop_time=600
set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n 2,12p "$0"; exit 1
fi
SPEED=$1; DIR=$2; NP=${3:-4}; shift $(( $# < 3 ? $# : 3 ))

HERE=$(cd "$(dirname "$0")" && pwd)
# EXE=path in the environment runs another executable, e.g. EXE=../build/ERF3d*.ex
if [ -n "${EXE:-}" ]; then
    EXE=$(cd "$HERE" && ls -d $EXE 2>/dev/null | head -1); [ -n "$EXE" ] && EXE=$(cd "$HERE" && realpath "$EXE")
else
    EXE=$(ls "$HERE"/ERF3d*.ex 2>/dev/null | head -1)
fi
[ -n "$EXE" ] || { echo "no ERF executable in $HERE; run make first"; exit 1; }

DECK="$HERE/${INPUTS:-inputs_satartia}"
[ -f "$DECK" ] || { echo "no deck $DECK"; exit 1; }
Z0=$(awk '$1=="erf.most.z0" {print $3}' "$DECK")
HREF=$(awk '$1=="inflow_log_law.height" {print $3}' "$DECK")

RUN="$HERE/scenarios/U${SPEED}_D${DIR}${TAG:+_$TAG}"   # TAG=name in the environment for variants
mkdir -p "$RUN"
cd "$RUN"
ln -sf "$HERE/terrain_erf.txt" .
ln -sf "$HERE/terrain_erf_blend600.txt" .
ln -sf "$HERE/release_rate.txt" .
python3 "$HERE/make_sounding.py" --speed "$SPEED" --height "$HREF" \
        --direction "$DIR" --z0 "$Z0" --out input_sounding
mpirun -np "$NP" "$EXE" "$DECK" \
       inflow_log_law.speed="$SPEED" inflow_log_law.direction="$DIR" "$@" \
       2>&1 | tee run.log
