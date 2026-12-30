"""Smallest complete use of sdfkit: a hollow T-shirt body with one sleeve pair, flat colour and ink line.
blender -b --factory-startup --python minimal_example.py -- OUT.blend"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import bpy; bpy.ops.wm.read_factory_settings(use_empty=True)
import sdfkit as k; from sdfkit import *
k.configure(height_m=1.8, height_px=786, front_cx=190.5, side_cy=424, foot_row=832)
#              row, front xl, xr, side back, side front   (all read off the sheet, in px)
T = np.array([[153,161,220,398,433],[181,112,269,385,453],[229,128,253,381,471],[301,137,247,394,478],[389,121,264,397,487]], float)
body = lambda g, off=0: loft(g, T[:,0], fx(T[:,1])-off, fx(T[:,2])+off, sy(T[:,4])-off, sy(T[:,3])+off, p=2.35, sm=6)
g = Grid((-114,-70,row(396)), (114,50,row(140)), 1.5)
d = body(g)
for s in (1, -1): d = smin(d, cone(g, (s*62,sy(415),row(185)), (s*86,sy(412),row(252)), 24, 25), 5)   # smin = soft seam
d = smax(d, -np.maximum(body(g, -3.4), g.z-row(380)), 2)                                            # hollow hem
ob = to_mesh('Shirt', g, d, 8); ob.data.materials.append(flat_material('Cloth', '#cb5418')); outline(ob, .72)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[-1]))
