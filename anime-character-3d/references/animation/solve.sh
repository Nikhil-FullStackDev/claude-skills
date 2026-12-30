set -e; set -o pipefail   # solve.sh : fit, rig, checks; stops at the first error so that old results are never scored
rm -f anim/work/rig.npz; python -W ignore anim/fit.py > anim/work/fit.log 2>&1 || { tail -5 anim/work/fit.log; exit 1; }; tail -2 anim/work/fit.log | cut -c1-300
cp anim/work/fit.npz anim/work/fit_raw.npz; python anim/legpath.py 184 284 > anim/work/path.log 2>&1 || { tail -5 anim/work/path.log; exit 1; }; cp anim/work/fit.npz anim/work/fit_before_arms.npz; python anim/armpath.py 184 284 >> anim/work/path.log 2>&1 || { tail -5 anim/work/path.log; exit 1; }; grep limit anim/work/path.log
python -W ignore anim/rig.py > anim/work/rig.log 2>&1 || { tail -6 anim/work/rig.log; exit 1; }
python anim/score.py | grep -v per; python -W ignore anim/faults.py | grep -v "\[\]\|fist\|open\|turn >75deg in one frame hand"; python anim/motion_check.py | grep "forward\|jerk" | cut -c1-420
