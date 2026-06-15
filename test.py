# Core libraries
import os
import sys
import torch
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import auc, roc_curve

import matplotlib.pyplot as plt

# PyTorch
import torch
from torch.utils import data
from torch.autograd import Variable

# Local libraries
from utilities.utils import Utilities
from models.embeddings import resnet50
from models.PointNet import PointNet

import numpy
from sklearn import metrics
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import faiss
import json

MODEL_LOAD_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def roc_micro_macro(train_embeddings, train_labels, test_embeddings, test_labels, n_neighbors=5):
	neigh = FaissKNeighbors(k=n_neighbors)
	neigh.fit(train_embeddings, train_labels)
	y_score = neigh.predict_proba(test_embeddings)

	# Binarise test labels
	label_binarizer = LabelBinarizer().fit(train_labels)
	y_onehot_test = label_binarizer.transform(test_labels)

	# store the fpr, tpr, and roc_auc for all averaging strategies
	fpr, tpr, roc_auc = dict(), dict(), dict()
	# Compute micro-average ROC curve and ROC area
	fpr["micro"], tpr["micro"], _ = roc_curve(y_onehot_test.ravel(), y_score.ravel())
	roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
	# to list for json serialisation
	fpr["micro"] = fpr["micro"].tolist()
	tpr["micro"] = tpr["micro"].tolist()
	roc_auc["micro"] = roc_auc["micro"].tolist()
	print(f"Micro-averaged One-vs-Rest ROC AUC score:\n{roc_auc['micro']:.2f}")

	# ROC curve using the OvR macro-average
	n_classes = numpy.unique(train_labels).size
	for i in range(n_classes):
		fpr[i], tpr[i], _ = roc_curve(y_onehot_test[:, i], y_score[:, i])
		roc_auc[i] = auc(fpr[i], tpr[i])

	fpr_grid = numpy.linspace(0.0, 1.0, 1000)
	# Interpolate all ROC curves at these points
	mean_tpr = numpy.zeros_like(fpr_grid)
	for i in range(n_classes):
		mean_tpr += numpy.interp(fpr_grid, fpr[i], tpr[i])  # linear interpolation
	# Average it and compute AUC
	mean_tpr /= n_classes
	fpr["macro"] = fpr_grid.tolist()
	tpr["macro"] = mean_tpr.tolist()
	roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
	print(f"Macro-averaged One-vs-Rest ROC AUC score:\n{roc_auc['macro']:.2f}")

	# Save everthing to a dict
	roc_dict = dict()
	roc_dict["fpr"] = fpr
	roc_dict["tpr"] = tpr
	roc_dict["roc_auc"] = roc_auc
	return roc_dict

class FaissKNeighbors:
    def __init__(self, k=5):
        self.index = None
        self.y = None
        self.k = k

    def fit(self, X, y):
        self.index = faiss.IndexFlatL2(X.shape[1])
        self.index.add(X.astype(numpy.float32))
        self.y = y
        self.n_classes_ = len(numpy.unique(y))

    def predict(self, X):
        distances, indices = self.index.search(X.astype(numpy.float32), k=self.k)
        votes = self.y[indices]
        predictions = numpy.array(
            [numpy.argmax(numpy.bincount(x.astype(int))) for x in votes]
        )
        return predictions
    def predict_proba(self, X):
        distances, indices = self.index.search(X.astype(numpy.float32), k=self.k)
        class_idx = self.y[indices]
        counts = numpy.apply_along_axis(
            lambda x: numpy.bincount(x, minlength=self.n_classes_), axis=1,
            arr=class_idx.astype(numpy.int16))
        preds_proba = counts / self.k
        return preds_proba

# Import our dataset class
from datasets.OpenSetCows2020.OpenSetCows2020 import OpenSetCows2020

"""
File for inferring the embeddings of the test portion of a selected database and
evaluating its classification performance using KNN
"""

# For a trained model, let's evaluate it
def evaluateModel(args):
	# Load the relevant datasets
	train_dataset = Utilities.selectDataset(args, True)
	test_dataset = Utilities.selectDataset(args, False)
	if args.dataset == 'PCDCows':
		train_embeddings, train_labels = inferEmbeddingsPCD(args, train_dataset, "train")
		test_embeddings, test_labels = inferEmbeddingsPCD(args, test_dataset, "test")
	else:
		# Get the embeddings and labels of the training set and testing set
		train_embeddings, train_labels = inferEmbeddings(args, train_dataset, "train")
		test_embeddings, test_labels = inferEmbeddings(args, test_dataset, "test")

	# Classify them
	subset_label_sets = getKnownUnknownLabelSets(args, test_dataset)
	classificationReport = KNNAccuracy(
		train_embeddings,
		train_labels,
		test_embeddings,
		test_labels,
		subset_label_sets=subset_label_sets
	)

	# Save the report to a json file
	save_path = os.path.join(args.save_path, f"stats.json")
	dumped = json.dumps(classificationReport, cls=NumpyEncoder)
	with open(save_path, 'w') as f:
		json.dump(dumped, f)
	# Write it out to the console so that subprocess can pick them up and close
	sys.stdout.write(f"Accuracy={str(classificationReport['accuracy'])}\n")
	sys.stdout.flush()
	sys.exit(0)

def getKnownUnknownLabelSets(args, dataset):
	with open(args.folds_file, "r") as f:
		folds = json.load(f)

	fold_key = str(args.current_fold)
	if fold_key not in folds:
		raise KeyError(f"Fold {fold_key} not found in {args.folds_file}")

	def category_to_label(category):
		if hasattr(dataset, "catMap"):
			if category not in dataset.catMap:
				return None
			return int(dataset.catMap[category])
		return int(float(category))

	return {
		"known": [label for label in [category_to_label(category) for category in folds[fold_key]["known"]] if label is not None],
		"unknown": [label for label in [category_to_label(category) for category in folds[fold_key]["unknown"]] if label is not None],
	}

def classificationSubsetReport(test_labels, predictions, subset_labels=None):
	if subset_labels is None:
		mask = np.ones(test_labels.shape, dtype=bool)
	else:
		subset_labels = np.asarray(subset_labels, dtype=int)
		mask = np.isin(test_labels.astype(int), subset_labels)

	subset_test_labels = test_labels[mask]
	subset_predictions = predictions[mask]
	if len(subset_test_labels) == 0:
		return {
			"accuracy": None,
			"support": 0,
			"D": [],
			"roc": {},
		}

	classificationReport = metrics.classification_report(
		subset_test_labels,
		subset_predictions,
		output_dict=True,
		zero_division=0
	)
	D = metrics.confusion_matrix(subset_test_labels, subset_predictions)
	classificationReport["D"] = D.tolist()
	classificationReport["support"] = int(len(subset_test_labels))
	classificationReport["roc"] = {}
	return classificationReport

# Use KNN to classify the embedding space
def KNNAccuracy(train_embeddings, train_labels, test_embeddings, test_labels, n_neighbors=5, subset_label_sets=None):
	# Define the KNN classifier
	# neigh = KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-4)
	neigh = FaissKNeighbors(k=n_neighbors)

	# Give it the embeddings and labels of the training set
	neigh.fit(train_embeddings, train_labels)

	# Get the predictions from KNN
	predictions = neigh.predict(test_embeddings)

	# How many were correct?
	classificationReport = classificationSubsetReport(test_labels, predictions)
	# rocData = roc_micro_macro(train_embeddings, train_labels, test_embeddings, test_labels, n_neighbors=n_neighbors)
	# classificationReport["roc"] = rocData
	if subset_label_sets is not None:
		for subset_name, subset_labels in subset_label_sets.items():
			classificationReport[subset_name] = classificationSubsetReport(
				test_labels,
				predictions,
				subset_labels=subset_labels
			)

	return classificationReport

# Infer the embeddings for a given dataset
def inferEmbeddingsPCD(args, dataset, split):
	# Wrap up the dataset in a PyTorch dataset loader
	data_loader = data.DataLoader(dataset, batch_size=args.batch_size, num_workers=6, shuffle=False)

	# Define our embeddings model
	# Get number of classes from the model weights itself,
	# the number of classes in the dataset is irrelevant,
	# because we just care about the embedding layer
	weights = torch.load(args.model_path, map_location=MODEL_LOAD_DEVICE)
	num_classes = weights['model_state']['softmax.weight'].shape[0]
	model_state = weights['model_state']
	del weights
	model = PointNet(k=num_classes, normal_channel=False)
	model.load_state_dict(model_state)

	# Put the model on the GPU and in evaluation mode
	if torch.cuda.is_available():
		model.cuda()
	model.eval()

	# Embeddings/labels to be stored on the testing set
	outputs_embedding = np.zeros((0,args.embedding_size))
	labels_embedding = np.zeros((0))
	total = 0
	correct = 0
	image_path_list = []
	# Iterate through the testing portion of the dataset and get
	for images, _, _, labels, _, anchor_paths in tqdm(data_loader, desc=f"Inferring {split} embeddings"):
		image_path_list.extend(anchor_paths)
		# Visualise a single image to make sure that it looks okay
		# img1 = images[0, :, :, :]
		# # Firstly, transform from NCWH -> NHWC
		# img1 = img1.numpy().transpose(1, 2, 0) * 255
		# plt.imshow(img1, cmap='jet')
		# plt.show()
		# break

		# Put the images on the GPU and express them as PyTorch variables
		if torch.cuda.is_available():
			images = Variable(images.cuda())
		else:
			images = Variable(images)

		# Get the embeddings of this batch of images
		_, _, outputs, _ = model(images)

		# Express embeddings in numpy form
		embeddings = outputs.data
		embeddings = embeddings.cpu().numpy()

		# Convert labels to readable numpy form
		labels = labels.view(len(labels))
		labels = labels.cpu().numpy()

		# Store testing data on this batch ready to be evaluated
		outputs_embedding = np.concatenate((outputs_embedding,embeddings), axis=0)
		labels_embedding = np.concatenate((labels_embedding,labels), axis=0)

	# If we're supposed to be saving the embeddings and labels to file
	if args.save_embeddings:
		# Construct the save path
		save_path = os.path.join(args.save_path, f"{split}_embeddings.npz")
		
		# Save the embeddings to a numpy array
		np.savez(save_path,  embeddings=outputs_embedding, labels=labels_embedding, paths=np.asarray(image_path_list))

	return outputs_embedding, labels_embedding

# Infer the embeddings for a given dataset
def inferEmbeddings(args, dataset, split):
	# Wrap up the dataset in a PyTorch dataset loader
	data_loader = data.DataLoader(dataset, batch_size=args.batch_size, num_workers=6, shuffle=False)

	# Define our embeddings model
	# Get number of classes from the model weights itself,
	# the number of classes in the dataset is irrelevant,
	# because we just care about the embedding layer
	weights = torch.load(args.model_path, map_location=MODEL_LOAD_DEVICE)
	num_classes = weights['model_state']['fc_softmax.weight'].shape[0]
	del weights
	# model = resnet50(pretrained=True, num_classes=dataset.getNumClasses(), ckpt_path=args.model_path, embedding_size=args.embedding_size)
	model = resnet50(pretrained=True, num_classes=num_classes, ckpt_path=args.model_path, embedding_size=args.embedding_size)
	
	# Put the model on the GPU and in evaluation mode
	if torch.cuda.is_available():
		model.cuda()
	model.eval()

	# Embeddings/labels to be stored on the testing set
	outputs_embedding = np.zeros((0, args.embedding_size))
	labels_embedding = np.zeros((0))
	image_path_list = []
	total = 0
	correct = 0
	i = 0
	# Iterate through the testing portion of the dataset and get
	for images, _, _, labels, _, anchor_paths in tqdm(data_loader, desc=f"Inferring {split} embeddings"):
		image_path_list.extend(anchor_paths)
		# image = image_paths[0] # The anchor image path is stored in the first element
		# Visualise a single image to make sure that it looks okay
		# img1 = images[0, :, :, :]
		# # Firstly, transform from NCWH -> NHWC
		# img1 = img1.numpy().transpose(1, 2, 0) * 255
		# plt.imshow(img1, cmap='jet')
		# plt.show()
		# break

		# Put the images on the GPU and express them as PyTorch variables
		if torch.cuda.is_available():
			images = Variable(images.cuda())
		else:
			images = Variable(images)

		# Get the embeddings of this batch of images
		outputs = model(images)

		# Express embeddings in numpy form
		embeddings = outputs.data
		embeddings = embeddings.cpu().numpy()

		# Convert labels to readable numpy form
		labels = labels.view(len(labels))
		labels = labels.cpu().numpy()

		# Store testing data on this batch ready to be evaluated
		outputs_embedding = np.concatenate((outputs_embedding,embeddings), axis=0)
		labels_embedding = np.concatenate((labels_embedding, labels), axis=0)

	# If we're supposed to be saving the embeddings and labels to file
	if args.save_embeddings:
		# Construct the save path
		save_path = os.path.join(args.save_path, f"{split}_embeddings.npz")
		
		# Save the embeddings to a numpy array
		np.savez(save_path,  embeddings=outputs_embedding, labels=labels_embedding, paths=np.asarray(image_path_list))

	return outputs_embedding, labels_embedding

# Main/entry method
if __name__ == '__main__':
	# Collate command line arguments
	parser = argparse.ArgumentParser(description='Params')

	# Required arguments
	parser.add_argument('--model_path', nargs='?', type=str, required=True, 
						help='Path to the saved model to load weights from')
	parser.add_argument('--folds_file', type=str, default="", required=True,
						help="The file containing known/unknown splits")
	parser.add_argument('--save_path', type=str, required=True,
						help="Where to store the embeddings")

	parser.add_argument('--dataset', nargs='?', type=str, default='SixteenBitCows',
						help='Which dataset to use')
	parser.add_argument('--batch_size', nargs='?', type=int, default=16,
						help='Batch Size')
	parser.add_argument('--embedding_size', nargs='?', type=int, default=128, 
						help='Size of the dense layer for inference')
	parser.add_argument('--current_fold', type=int, default=0,
						help="The current fold we'd like to test on")
	parser.add_argument('--save_embeddings', type=bool, default=True,
						help="Should we save the embeddings to file")
	parser.add_argument('--type', type=str, default='depth', help='Which type of image to use: [depth, rgb]')
	parser.add_argument('--trainJson', type=str, default='train.json', help='Name of the train json file')
	parser.add_argument('--testJson', type=str, default='test.json', help='Name of the test json file')
	parser.add_argument('--augment', nargs='?', type=bool, default=False,
						help='Whether to augment the data or not, only applicable to PointNet')
	parser.add_argument('--returnImagePaths', nargs='?', type=bool, default=True,
						help='Whether to return image paths through the dataset loader, usefull to visualise failiure cases')	
	parser.add_argument('--numPoints', nargs='?', type=int, default=2048,
					help='Number of points in PCD')
	parser.add_argument('--datasetRoot', type=str, default="", required=True,
					help="The folder containing the dataset")
	args = parser.parse_args()

	# Let's infer some embeddings
	evaluateModel(args)
