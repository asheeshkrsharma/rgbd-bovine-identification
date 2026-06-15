# Core libraries
import os
import sys
import cv2
import json
import random
import numpy as np
import open3d as o3d

# PyTorch
import torch
from torch.utils import data

# Local libraries
from utilities.ioutils import *


"""
Manages loading the dataset into a PyTorch form
"""

def random_point_dropout(batch_pc, max_dropout_ratio=0.875):
    ''' batch_pc: BxNx3 '''
    for b in range(batch_pc.shape[0]):
        dropout_ratio =  np.random.random()*max_dropout_ratio # 0~0.875
        drop_idx = np.where(np.random.random((batch_pc.shape[1]))<=dropout_ratio)[0]
        if len(drop_idx)>0:
            batch_pc[b,drop_idx,:] = batch_pc[b,0,:] # set to the first point
    return batch_pc

def random_scale_point_cloud(batch_data, scale_low=0.8, scale_high=1.25):
    """ Randomly scale the point cloud. Scale is per point cloud.
        Input:
            BxNx3 array, original batch of point clouds
        Return:
            BxNx3 array, scaled batch of point clouds
    """
    B, N, C = batch_data.shape
    scales = np.random.uniform(scale_low, scale_high, B)
    for batch_index in range(B):
        batch_data[batch_index,:,:] *= scales[batch_index]
    return batch_data

def shift_point_cloud(batch_data, shift_range=0.1):
    """ Randomly shift point cloud. Shift is per point cloud.
        Input:
          BxNx3 array, original batch of point clouds
        Return:
          BxNx3 array, shifted batch of point clouds
    """
    B, N, C = batch_data.shape
    shifts = np.random.uniform(-shift_range, shift_range, (B,3))
    for batch_index in range(B):
        batch_data[batch_index,:,:] += shifts[batch_index,:]
    return batch_data

class PCDCows(data.Dataset):
    # Class constructor
    def __init__(
        self,
        fold,
        fold_file,
        split="train",
        combine=False,
        known=True,
        transform=False,
        numPoints=8192,
        suppress_info=True,
        trainJson="train.json",
        testJson="test.json",
        cache_size=None,
        cache_dir='./pcdCache',
        augment=True,
        returnImagePath=False,
        datasetRoot=""
    ):
        self.augment = augment
        type = "pcd"
        self.__cace_dir = cache_dir
        self.__returnImagePath = returnImagePath

        # Create cache directory if it doesn't exist
        os.makedirs(self.__cace_dir, exist_ok=True)

        if datasetRoot == None:
            raise ValueError("Dataset root is not provided, please prive the root directory of the dataset.")
        else:
            self.__root = datasetRoot

        # The fold we're currently considering
        self.__fold = str(fold)

        # The file containing the category splits for this fold
        self.__fold_file = fold_file

        # The split we're after (e.g. train/test)
        self.__split = split

        # Whether we should just load everything
        self.__combine = combine

        # Whether we're after known or unknown categories, irrelevant if combine is true
        self.__known = known

        self.__transform = transform

        # The directory containing actual imagery
        with open(os.path.join(self.__root, trainJson), "r") as f:
            train_files = json.load(f)
            for k, v in train_files.items():
                train_files[k] = [
                    os.path.normpath(os.path.join(self.__root, x[type])) for x in v
                ]

        with open(os.path.join(self.__root, testJson), "r") as f:
            test_files = json.load(f)
            for k, v in test_files.items():
                test_files[k] = [
                    os.path.normpath(os.path.join(self.__root, x[type])) for x in v
                ]

        assert len(train_files) == len(test_files)
        self.__num_classes = len(train_files)

        # Load the folds dictionary containing known and unknown categories for each fold
        if os.path.exists(self.__fold_file):
            with open(self.__fold_file, "rb") as handle:
                self.__folds_dict = json.load(handle)
        else:
            print(f"File path doesn't exist: {self.__fold_file}")
            sys.exit(1)

        # A quick check
        assert self.__fold in self.__folds_dict.keys()

        # The number of points to sample from each point cloud
        self.__numPoints = numPoints

        # A dictionary storing seperately the list of image filepaths per category for
        # training and testing
        self.__sorted_files = {}

        # A dictionary storing separately the complete lists of filepaths for training and
        # testing
        self.__files = {}

        """
        Class setup
        """

        # List of categories to be removed
        remove = []

        # Should we be just returning all the classes (not removing unknown or known classes)
        if not self.__combine:
            # Create a list of categories to be removed according to whether we're after known
            # or unknown classes
            if self.__known:
                remove = self.__folds_dict[self.__fold]["unknown"]
            else:
                remove = self.__folds_dict[self.__fold]["known"]

        # Remove these from the dictionaries (might not remove anything)
        self.__sorted_files["train"] = {
            k: v for (k, v) in train_files.items() if k not in remove
        }
        self.__sorted_files["test"] = {
            k: v for (k, v) in test_files.items() if k not in remove
        }

        # Consolidate this into one long list of filepaths for training and testing
        train_list = [v for k, v in self.__sorted_files["train"].items()]
        test_list = [v for k, v in self.__sorted_files["test"].items()]
        self.__files["train"] = [item for sublist in train_list for item in sublist]
        self.__files["test"] = [item for sublist in test_list for item in sublist]

        # Labels 001 to N for each category, and sometime may have missing categories.
        # This is a dictionary mapping category name to label number
        self.catMap = {k: i for i, k in enumerate(sorted(list(train_files.keys())))}
        if not suppress_info:
            self.printStats()

        self.cache = {}  # from index to (point_set, cls) tuple
        self.cache_size = cache_size if cache_size is not None else len(self)

    # Print stats about the current state of this dataset
    def printStats(self):
        print("Loaded the RGBDCows202066 dataset_____________________________")
        print(
            f"Fold = {int(self.__fold)+1}, split = {self.__split}, combine = {self.__combine}, known = {self.__known}"
        )
        # print(
        #     f"Found {self.__num_classes} categories: {len(self.__folds_dict[self.__fold]['known'])} known, {len(self.__folds_dict[self.__fold]['unknown'])} unknown"
        # )
        print(
            f"With {len(self.__files['train'])} train images, {len(self.__files['test'])} test images"
        )
        print(f"Unknown categories {self.__folds_dict[self.__fold]['unknown']}")
        print("_______________________________________________________________")

    # Get the number of items for this dataset (depending on the split)
    def __len__(self):
        return len(self.__files[self.__split])

    def pc_normalize(self, pc):
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
        pc = pc / m
        return pc

    def checkPCD(self, pc):
        # Check if the point cloud has more points than we need
        # if so, downsample it
        if pc.shape[0] > self.__numPoints:
            pcd = o3d.geometry.PointCloud(
                o3d.utility.Vector3dVector(pc[:, :3])
            )
            pcd.colors = o3d.utility.Vector3dVector(pc[:, 3:6])
            pcd = pcd.farthest_point_down_sample(self.__numPoints)

            # convert back to xyzrgb
            pc = np.concatenate(
                [
                    np.asarray(pcd.points),
                    np.asarray(pcd.colors),
                ],
                axis=1,
            )
            # Check if pc looks good by visualising it
            # pcd = o3d.geometry.PointCloud(o3d.cuda.pybind.utility.Vector3dVector(pc[:, :3]))
            # pcd.colors = o3d.cuda.pybind.utility.Vector3dVector(pc[:, 3:6])
            # o3d.visualization.draw_geometries([pcd])
            return pc
        else:
            return pc

    def retreave_file(self, index):
        if index in self.cache:
            img_path, point_set, cls = self.cache[index]
        else:
            img_path = self.__files[self.__split][index]
            cls = self.__retrieveCategoryForFilepath(img_path)
            # get file name
            basename = os.path.basename(img_path)
            path = f"{self.__cace_dir}/{cls}_{basename}_{self.__numPoints}.npy"
            # Check if the file exists
            if os.path.exists(path):
                point_set = np.load(path)
            else:
                # Read and check the point cloud
                point_set = np.loadtxt(img_path).astype(np.float32)
                point_set = self.checkPCD(point_set)
                np.save(path, point_set)
            # Update cache
            if len(self.cache) < self.cache_size:
                self.cache[index] = (img_path, point_set, cls)
        return img_path, point_set, cls

    def __getitem__once(self, index):
        # if index in self.cache:
        img_path, point_set, cls = self.retreave_file(index)
        # else:
        #     # Get and load the anchor image
        #     img_path = self.__files[self.__split][index]
        #     # Retrieve the class/label this index refers to
        #     cls = self.__retrieveCategoryForFilepath(img_path)

        #     # Read and check the point cloud
        #     point_set = np.loadtxt(img_path).astype(np.float32)
        #     point_set = self.checkPCD(point_set)

        #     # Save to cache
        #     if len(self.cache) < self.cache_size:
        #         self.cache[index] = (img_path, point_set, cls)

        # Normalise the point cloud
        point_set[:, 0:3] = self.pc_normalize(point_set[:, 0:3])
        return img_path, point_set, cls

    def __getitem__(self, index):
        # Get points at the given index
        path_x, x, cls_x = self.__getitem__once(index)

        # Get a positive (another random pointCloud from this class)
        p_idx = self.__retrievePositive(cls_x, path_x)
        path_p, p, cls_p = self.__getitem__once(p_idx)

        # Get a negative (a random image from a different random class)
        n_idx = self.__retrieveNegative(cls_x, path_x)
        path_n, n, cls_n = self.__getitem__once(n_idx)

        # Convert all labels into numpy form
        label_anchor = np.array([int(self.catMap[cls_x])])
        label_neg = np.array([int(self.catMap[cls_n])])

        assert cls_x == cls_p
        assert cls_x != cls_n

        if self.__transform:
            x, p, n = self.__transformImages(x, p, n)
            label_anchor, label_neg = self.__transformLabels(label_anchor, label_neg)
        if self.__returnImagePath:
            return x, p, n, label_anchor, label_neg, path_x
        else:
            return x, p, n, label_anchor, label_neg

    # Transform the numpy images into pyTorch form
    def __transformImages(self, x, p, n):
        # @todo: instead of discarding the rgb values, provide
        # an option to use them as well
        x, p, n = x[:, :3], p[:, :3], n[:, :3]
        if self.augment:
            # Concat xpn to batch, N, 3
            xpn = np.array([x, p, n])

            # Randomly scale the point cloud
            xpn = random_scale_point_cloud(xpn)

            # Randomly shift the point cloud
            xpn = shift_point_cloud(xpn)

            # Randomly drop points
            xpn = random_point_dropout(xpn)

            # De-concatenate
            x, p, n = xpn[0], xpn[1], xpn[2]
        # else:
        #     print("Not using any augmentations")

        # Now convert into pyTorch form
        x = torch.from_numpy(x).float().transpose(1, 0)
        p = torch.from_numpy(p).float().transpose(1, 0)
        n = torch.from_numpy(n).float().transpose(1, 0)
        return x, p, n

    # Get another positive sample from this class
    def __retrievePositive(self, category, filepath):
        # Copy the list of possible positives and remove the anchor
        possible_list = list(self.__sorted_files[self.__split][category])
        assert filepath in possible_list
        possible_list.remove(filepath)

        # Randomly select a filepath
        try:
            img_path = random.choice(possible_list)
            index = self.__files[self.__split].index(img_path)
            return index
        except Exception as e:
            print(f"{len(possible_list)}, Error: {e}, {category}, {filepath}")
            return None

    def __retrieveNegative(self, category, filepath):
        # Get the list of categories and remove that of the anchor
        possible_categories = list(self.__sorted_files[self.__split].keys())
        assert category in possible_categories
        possible_categories.remove(category)
        # Randomly select a category
        random_category = random.choice(possible_categories)
        # Randomly select a filepath in that category
        img_path = random.choice(self.__sorted_files[self.__split][random_category])
        index = self.__files[self.__split].index(img_path)
        return index

    # For a given filepath, return the category which contains this filepath
    def __retrieveCategoryForFilepath(self, filepath):
        # Iterate over each category
        for category, filepaths in self.__sorted_files[self.__split].items():
            if filepath in filepaths:
                return category

    # Transform the numpy labels into pyTorch form
    def __transformLabels(self, label_anchor, label_neg):
        # Convert into pyTorch form
        label_anchor = torch.from_numpy(label_anchor).long()
        label_neg = torch.from_numpy(label_neg).long()

        return label_anchor, label_neg

    def getNumClasses(self):
        return self.__num_classes

    def getNumTrainingFiles(self):
        return len(self.__files["train"])

    def getNumTestingFiles(self):
        return len(self.__files["test"])
