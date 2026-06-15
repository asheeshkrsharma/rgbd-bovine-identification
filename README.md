# Cow Depth Identification

PyTorch code for cow identification experiments using RGB/depth images and point-cloud data. The repository supports ResNet-based triplet models for image inputs and PointNet for PCD inputs, with evaluation through embedding inference and FAISS KNN classification.

## Environment

The recommended setup uses `mamba`, because conda can spend a long time solving the PyTorch/CUDA environment.

```bash
conda install -n base -c conda-forge mamba
mamba env create -f config.yaml
conda activate opencows
```

## Dataset Format

For `SixteenBitCows` and `PCDCows`, pass the root directory with `--datasetRoot`. That directory is expected to contain JSON index files such as:

- `train.json`
- `test.json`
- optional temporal splits such as `train_temporal_0.json`

The JSON files map cow/category IDs to lists of records. For PCD experiments, each record should include a `pcd` path relative to `--datasetRoot`. For image experiments, records should include the image keys used by the selected `--type`.

Fold split files live under `datasets/*/splits/`, for example:

```text
datasets/SixteenBitCows/splits/10-90.json
```

## Training

### PointNet / PCD Example

```bash
python train.py \
  --out_path=output_pcd_n_0/ \
  --dataset=PCDCows \
  --folds_file=datasets/SixteenBitCows/splits/10-90.json \
  --loss_function=OnlineTripletSoftmaxLoss \
  --model=PointNet \
  --num_epochs=1 \
  --fold_number=0 \
  --trainJson=train_temporal_0.json \
  --testJson=test_temporal_0.json \
  --batch_size=24 \
  --pretrained_pointnet_weights=model40checkpoints/modelnet40_2048_128.pth \
  --datasetRoot="<path_to_dataset_root>"
```

Note: for `--model=PointNet`, the code uses the PointNet-specific loss in `models/PointNet.py`; the `--loss_function` value is ignored by that branch.

### ResNet / Depth Example

```bash
python train.py \
  --out_path=output_depth_n_0/ \
  --dataset=SixteenBitCows \
  --folds_file=datasets/SixteenBitCows/splits/10-90.json \
  --loss_function=OnlineTripletSoftmaxLoss \
  --model=TripletResnetSoftmaxSCM \
  --num_epochs=1 \
  --fold_number=0 \
  --trainJson=train_temporal_0.json \
  --testJson=test_temporal_0.json \
  --batch_size=24 \
  --type=depth \
  --datasetRoot="<path_to_dataset_root>"
```

## Evaluation

Evaluate a saved checkpoint with `test.py`. For PCD checkpoints, use `--embedding_size=256`, matching `models/PointNet.py`.

### Pointnet example
```bash
python test.py --model_path=output_pcd_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_0/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train_temporal_0.json --testJson=test_temporal_0.json  --batch_size=24 --embedding_size=256 --datasetRoot="<path_to_dataset_root>"
```

Evaluation writes:

- `stats.json`
- `train_embeddings.npz`
- `test_embeddings.npz`

when `--save_embeddings` is enabled.

## Point-Cloud Cache

`PCDCows` uses a disk cache at:

```text
pcdCache/
```

The cache is populated dynamically during dataset loading. On a cache miss, the loader reads the source `.xyzrgb` file, downsamples it if needed, and saves a `.npy` file. On later runs, it loads the `.npy` file directly.

The in-memory cache is per `DataLoader` worker. With multiple workers, the same point cloud can exist in memory in more than one worker process.

## Outputs

Training creates one output folder per fold:

```text
output_name/
  fold_0/
    current_model_state.pkl
    logs.npz
```

Large generated outputs, caches, and checkpoints should not be committed.

## Notes

- `train.py` and `test.py` automatically use CUDA when `torch.cuda.is_available()` is true.
- The pretrained PointNet checkpoint included under `model40checkpoints/` is used by the PCD experiments.

## Citation

If you use this code, dataset, models, or experimental setup, please cite:

Asheesh Sharma, Lucy Randewich, William Andrew, Sion Hannuna, Neill Campbell, Siobhan Mullan, Andrew W. Dowsey, Melvyn Smith, Mark Hansen, Tilo Burghardt,  
Universal bovine identification via depth data and deep metric learning  
Computers and Electronics in Agriculture, Volume 229, 2025, 109657.  
https://doi.org/10.1016/j.compag.2024.109657.
(https://www.sciencedirect.com/science/article/pii/S0168169924010482)

```bibtext
@article{SHARMA2025109657,
title = {Universal bovine identification via depth data and deep metric learning},
journal = {Computers and Electronics in Agriculture},
volume = {229},
pages = {109657},
year = {2025},
issn = {0168-1699},
doi = {https://doi.org/10.1016/j.compag.2024.109657},
url = {https://www.sciencedirect.com/science/article/pii/S0168169924010482},
author = {Asheesh Sharma and Lucy Randewich and William Andrew and Sion Hannuna and Neill Campbell and Siobhan Mullan and Andrew W. Dowsey and Melvyn Smith and Mark Hansen and Tilo Burghardt},
keywords = {Bovine identification, Depth maps, Precision livestock farming, Deep metric learning},
abstract = {This paper proposes and evaluates, for the first time, a top-down (dorsal view), depth-only deep learning system for accurately identifying individual cattle and provides associated code, datasets, and training weights for immediate reproducibility. An increase in herd size skews the cow-to-human ratio at the farm and makes the manual monitoring of individuals more challenging. Therefore, real-time cattle identification is essential for the farms and a crucial step towards precision livestock farming. Underpinned by our previous work, this paper introduces a deep-metric learning method for cattle identification using depth data as a novel biometric measure acquired with an off-the-shelf 3D camera. In contrast to our previous work, which was limited to breeds with distinct coat patterns, this study introduces a breed-agnostic pipeline for universal cattle identification. The results show that depth, as a biometric, can potentially broaden the real-world applicability of our method to the rest 68% of UK cattle breeds that lack distinctive coat patterns. The method relies on Convolutional Neural Network (CNN) and Multi-Layered Perceptron (MLP) backbones that learn well-generalised embedding spaces from the body shape to differentiate individuals — requiring neither species-specific coat patterns nor close-up muzzle prints for operation. The network embeddings are clustered using a simple algorithm such as k-Nearest Neighbours (k-NN) for highly accurate identification, thus eliminating the need to retrain the network for enrolling new individuals. We evaluate two backbone architectures, Residual Neural Network (ResNet), as previously used to identify Holstein Friesians using RGB images, and PointNet, which is specialised to operate on 3D point clouds. We also present CowDepth2023, a new dataset containing 21,490 synchronised colour-depth image pairs of 99 cows, to evaluate the backbones. Both ResNet and PointNet architectures, which consume depth maps and point clouds, respectively, led to high accuracy that is on par with the coat pattern-based backbone. This new universal methodology also addresses the case of all-black and all-white breeds, where the previous coat pattern-based approach fell short. The ResNet colour backbone resulted in 99.97% k-NN identification accuracy, while the PointNet accuracy was 99.36%. Furthermore, we also show that the PointNet architecture is robust to noise and missing data by significantly reducing the number of 3D points and observing the drop in accuracy. Our research indicates that these techniques can identify animals using dorsal-view depth maps alone. Regardless of the substantial inter-class variety in the body shape, we show that the models spatially rely on similar body surfaces using Gradient-weighted Class Activation Mapping (Grad-CAM) and Point Cloud Saliency Mapping (PC-SM).}
}
```