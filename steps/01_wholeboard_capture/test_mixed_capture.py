import unittest
import cv2
import numpy as np
import mixed_capture as mc


class TestMixedCapture(unittest.TestCase):
    def test_layout_and_transition(self):
        g = np.full((24,135,240),70,np.uint8)
        g[:8,:,:130]=225
        g[8:16,:,110:]=225
        self.assertEqual([s[:3] for s in mc.layouts(g)], [(0,8,False),(8,16,True)])

    def test_motion_is_not_writing(self):
        g = np.full((6,135,240),210,np.uint8)
        g[1::2,6:20,190:200]=60
        sc=dict(gray=g,t=np.arange(6))
        self.assertTrue(mc.inset_motion(sc,dict(size=[240,135],pip_box=[180,0,240,34])))
        self.assertFalse(mc.layouts(g))

    def test_shift(self):
        a = np.zeros((200,400),np.uint8)
        cv2.putText(a,'ABC',(15,60),0,1,1,2)
        self.assertEqual(mc.align(a,mc.shift(a,(8,-5))), (8,-5))

    def test_blank_old_and_new_across_cut(self):
        img = np.full((420,840,3),(73,78,60),np.uint8)
        cv2.putText(img,'OLD',(100,80),0,2,(190,200,185),3)
        state = {}
        self.assertFalse(list(mc.changes([(0,img,None),(4,img,None)],state)))
        new = img.copy()
        cv2.putText(new,'NEW',(200,230),0,2,(190,200,185),3)
        rows = list(mc.changes([(60,new,None),(64,new,None),(68,new,None)],state))
        self.assertTrue(rows)
        self.assertGreater(rows[0][4][1],100)
        self.assertFalse(list(mc.changes([(90,new,None),(94,new,None)],state)))

    def test_hidden_is_not_blank(self):
        img = np.full((420,840,3),(73,78,60),np.uint8)
        hidden=img.copy()
        hidden[100:300]=0
        cv2.putText(img,'OLD',(200,230),0,2,(190,200,185),3)
        self.assertFalse(list(mc.changes([(0,hidden,None),(4,img,None),(8,img,None)],{})))
