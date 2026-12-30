# all checks of the body solve (BODY=1), side by side; prints a short summary. bash anim/bodychecks.sh [npz]
N=${1:-anim/work/body.npz}; W=anim/work
(python anim/steady.py $N > $W/s_new.txt; python anim/curves.py $W/c0.png $N $W/rig_before.npz) & (python anim/human.py $N > $W/h.txt; python anim/limbhit.py $N > $W/l.txt) & (python anim/hinge.py $N > $W/g.txt; RIG=$N python anim/score.py > $W/sc.txt; python anim/headshake.py $N > $W/hs.txt; python anim/kickheight.py $N > $W/kh.txt) & wait
grep -v "^foot\|^   neck" $W/s_new.txt | sed 's/path [0-9]* net [0-9-]*//g' | cut -c1-260; tail -9 $W/h.txt | cut -c1-260; tail -2 $W/l.txt; grep "detour" $W/g.txt | grep -v "\[\]" | cut -c1-260; head -3 $W/sc.txt | cut -c1-420; grep "wrong" $W/kh.txt | grep -v "\[\]" | cut -c1-170
