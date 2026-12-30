# body.sh : solve the body only (no cloth), then its checks
BODY=1 python -W ignore anim/rig.py > anim/work/rig.log 2>&1; grep "Trace\|Error\|off the picture" -A2 anim/work/rig.log | cut -c1-220
