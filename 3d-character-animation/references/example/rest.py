"""Rest joints of the standing model, metres (x right in picture, y away from camera, z up)."""
import numpy as np
S=1.85/1515
q=lambda c,r,d:np.array([(c-520)*S,d*S,(1518-r)*S])
R=dict(P=q(522,670,0),N=q(521,264,4),H=q(517,140,-14),
 SR=q(368,300,8),ER=q(316,525,10),FR=q(290,752,-52),WR=q(291,700,-46),
 SL=q(674,288,12),EL=q(702,518,18),FL=q(748,752,-40),WL=q(746,702,-34),
 QR=q(457,690,2),KR=q(398,1075,2),AR=q(350,1400,4),TR=q(302,1490,-150),
 QL=q(587,690,2),KL=q(642,1078,2),AL=q(691,1400,4),TL=q(740,1490,-150))
