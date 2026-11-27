"""Pixel condition baselines; always preserve pixels outside the coarse mask."""
import numpy as np
from PIL import Image


def precolor(image,mask,rgb,mode='rgb_replace'):
    if image.size!=mask.size:raise ValueError('Source/mask size mismatch')
    if len(rgb)!=3 or any(not isinstance(v,(int,np.integer)) or not 0<=v<=255 for v in rgb):
        raise ValueError('Expected three integer RGB values in [0,255]')
    source=np.array(image.convert('RGB'))
    selected=np.array(mask.convert('L'))>=128
    output=source.copy()
    if mode=='rgb_replace':output[selected]=rgb
    elif mode=='lab_ab':
        from skimage.color import rgb2lab,lab2rgb
        lab=rgb2lab(source.astype(np.float64)/255)
        target=rgb2lab(np.array(rgb,dtype=np.float64).reshape(1,1,3)/255)[0,0]
        lab[...,1:][selected]=target[1:]
        converted=np.clip(np.floor(lab2rgb(lab)*255+0.5),0,255).astype(np.uint8)
        output[selected]=converted[selected]
    else:raise ValueError('Unknown precolor mode')
    return Image.fromarray(output)
