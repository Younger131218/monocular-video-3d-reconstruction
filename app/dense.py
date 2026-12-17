from pathlib import Path
import sys,time,json,numpy as np,cv2 as cv
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
cv.setNumThreads(1)
K=np.load('allposes.npz')['K']
D=np.load('allposes.npz')['D']
def setup(w):
 h=round(w*16/9);k=K.copy();k[:2,2]+=.5;k[:2,:]*=w/720;k[:2,2]-=.5
 m=cv.initUndistortRectifyMap(K,D,None,k,(w,h),cv.CV_16SC2)
 return w,h,k,m
