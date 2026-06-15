# Core libraries
import os
import numpy as np
from PIL import Image

import numpy as np
from PIL import Image
import numpy
from scipy.stats import norm
from scipy import interpolate
import matplotlib.pyplot as plt
import torchvision
import torch
import cv2

def hist1d(v, b, r):
    hist = numpy.histogram(v, b, r)[0]
    cdf = hist.cumsum()
    return cdf

def normaliseDepth(depth):
    # 16 bit histogram normalization
    cdf = hist1d(depth.flatten(), 65536, numpy.asarray([0, 65536]))  # Collect 16 bits histogram (65536 = 2^16).
    cdf_m = numpy.ma.masked_equal(cdf, 0)  # Find the minimum histogram value (excluding 0)
    cdf_m = minMaxNormHist(cdf_m)  # Normalize the histogram

    cdf = numpy.ma.filled(cdf_m,0).astype('uint16')
    # Now we have the look-up table...
    depth = cdf[depth]
    return depth / 65536

def minMaxNormHist(cdf):
    cdf = (cdf - cdf.min()) * 65536 / (cdf.max() - cdf.min())
    return cdf

def getAspectPreservingSize(images, newSize):
    # Keep the original image size
    h, w, _ = images.shape
    # Compute resizing ratio and the new size
    ratio = float(newSize[0]) / max(h, w)
    h, w = tuple([int(x * ratio) for x in (h, w)])
    # left, top, right and bottom
    left = (newSize[1] - w) // 2
    top = (newSize[0] - h) // 2
    right = newSize[1] - w - left
    bottom = newSize[0] - h - top
    return (h, w), (left, top, right, bottom)

def loadResizeDepthImage(img_path, size):      
    # Load the image
    img = Image.open(img_path)
    composite = normaliseDepth(np.asarray(img.copy())).astype(np.float32)
    newSize, padding = getAspectPreservingSize(composite[:, :, None], size)
    composite = torch.from_numpy(composite[:, :, None].transpose((2, 0, 1)))
    composite = torchvision.transforms.functional.resize(composite, newSize, antialias=None)
    composite = torchvision.transforms.functional.pad(composite, padding, padding_mode='constant')        
    composite = composite.numpy().transpose((1, 2, 0))
    composite = cv2.merge([composite, composite, composite])
    return composite

"""
File contains input/output utility functions
"""

# Create a sorted list of all files with a given extension at a given directory
# If full_path is true, it will return the complete path to that file
def allFilesAtDirWithExt(directory, file_extension, full_path=True):
    # Make sure we're looking at a folder
    if not os.path.isdir(directory): print(directory)
    assert os.path.isdir(directory)

    # Gather the files inside
    if full_path:
        files = [os.path.join(directory, x) for x in sorted(os.listdir(directory)) if x.endswith(file_extension)]
    else:
        files = [x for x in sorted(os.listdir(directory)) if x.endswith(file_extension)]

    return files

# Similarly, create a sorted list of all folders at a given directory
def allFoldersAtDir(directory, full_path=True):
    # Make sure we're looking at a folder
    if not os.path.isdir(directory): print(directory)
    assert os.path.isdir(directory)

    # Find all the folders
    if full_path:
        folders = [os.path.join(directory, x) for x in sorted(os.listdir(directory)) if os.path.isdir(os.path.join(directory, x))]
    else:
        folders = [x for x in sorted(os.listdir(directory)) if os.path.isdir(os.path.join(directory, x))]

    return folders

# Load an image into memory, pad it to img size with a black background
def loadResizeImage(img_path, size):      
    # Load the image
    img = Image.open(img_path)

    # Keep the original image size
    old_size = img.size

    # Compute resizing ratio
    ratio = float(size[0])/max(old_size)
    new_size = tuple([int(x*ratio) for x in old_size])

    # Actually resize it
    img = img.resize(new_size, Image.LANCZOS)

    # Paste into centre of black padded image
    new_img = Image.new("RGB", (size[0], size[1]))
    new_img.paste(img, ((size[0]-new_size[0])//2, (size[1]-new_size[1])//2))

    # Convert to numpy
    new_img = np.array(new_img, dtype=np.uint8)

    return new_img
