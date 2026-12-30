# feet.sh : body only, then boots, legs and joint limits as numbers and three sheets
rm -f anim/work/body.npz; bash anim/body.sh > anim/work/body.log; [ -f anim/work/body.npz ] || { tail -4 anim/work/rig.log; exit 1; }
grep "BOOT\|LEGROLL\|LEG R 24\|LEG R 26\|LEG . 25\|LEG L 26\|LEG . 27" anim/work/rig.log | cut -c1-1500
(python -W ignore anim/legcross.py "[*range(256,277)]" anim/work/body.npz | cut -c1-34; python -W ignore anim/human.py anim/work/body.npz) &
python anim/footview.py "[(f,s) for f in range(238,250) for s in 'RL']" anim/work/f0.png 4 & python anim/footview.py "[(f,s) for f in range(257,273) for s in 'RL']" anim/work/f1.png 4 & python anim/footview.py "[(f,s) for f in range(219,232) for s in 'RL']" anim/work/f2.png 4 & wait
