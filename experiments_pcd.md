# Experiments

## n==0, color

```bash
python train.py --out_path=output_pcd_n_0/ --dataset=PCDCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=PointNet --num_epochs=100 --fold_number=0 --trainJson=train_temporal_0.json --testJson=test_temporal_0.json --batch_size=24 --pretrained_pointnet_weights=model40checkpoints/modelnet40_2048_128.pth
python test.py --model_path=output_pcd_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_0/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train_temporal_0.json --testJson=test_temporal_0.json  --batch_size=24 --embedding_size=256
Accuracy=99.03513824884793%
python test.py --model_path=output_pcd_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_0/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train.json --testJson=test.json  --batch_size=24 --embedding_size=256 --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.3786832087974%
```

## n==2, color

```bash
python train.py --out_path=output_pcd_n_2/ --dataset=PCDCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=PointNet --num_epochs=100 --fold_number=0 --trainJson=train_temporal_2.json --testJson=test_temporal_2.json --batch_size=24 --pretrained_pointnet_weights=model40checkpoints/modelnet40_2048_128.pth
python test.py --model_path=output_pcd_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_2/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train_temporal_2.json --testJson=test_temporal_2.json  --batch_size=24 --embedding_size=256
Accuracy=98.89112903225806%
python test.py --model_path=output_pcd_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_2/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train.json --testJson=test.json  --batch_size=24 --embedding_size=256 --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.23769913999718%
```

## n==4, color

```bash
python train.py --out_path=output_pcd_n_4/ --dataset=PCDCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=PointNet --num_epochs=100 --fold_number=0 --trainJson=train_temporal_4.json --testJson=test_temporal_4.json --batch_size=24 --pretrained_pointnet_weights=model40checkpoints/modelnet40_2048_128.pth
python test.py --model_path=output_pcd_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_4/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train_temporal_4.json --testJson=test_temporal_4.json  --batch_size=24 --embedding_size=256
Accuracy=94.03470715835141%
python test.py --model_path=output_pcd_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_4/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train.json --testJson=test.json  --batch_size=24 --embedding_size=256 --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=94.54391653743127%
```

## n==6, color
```bash
python train.py --out_path=output_pcd_n_6/ --dataset=PCDCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=PointNet --num_epochs=100 --fold_number=0 --trainJson=train_temporal_6.json --testJson=test_temporal_6.json --batch_size=24 --pretrained_pointnet_weights=model40checkpoints/modelnet40_2048_128.pth
python test.py --model_path=output_pcd_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_6/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train_temporal_6.json --testJson=test_temporal_6.json  --batch_size=24 --embedding_size=256
Accuracy=94.1276727610784%
python test.py --model_path=output_pcd_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_6/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train.json --testJson=test.json  --batch_size=24 --embedding_size=256 --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=94.19145636543071%
```

## n==8, color
```bash
python train.py --out_path=output_pcd_n_8/ --dataset=PCDCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=PointNet --num_epochs=100 --fold_number=0 --trainJson=train_temporal_8.json --testJson=test_temporal_8.json --batch_size=24 --pretrained_pointnet_weights=model40checkpoints/modelnet40_2048_128.pth
python test.py --model_path=output_pcd_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_8/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train_temporal_8.json --testJson=test_temporal_8.json  --batch_size=24 --embedding_size=256
Accuracy=89.66074313408724%
python test.py --model_path=output_pcd_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_8/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train.json --testJson=test.json  --batch_size=24 --embedding_size=256 --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=88.60848724094177%
```

## n==10, color

```bash
python train.py --out_path=output_pcd_n_10/ --dataset=PCDCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=PointNet --num_epochs=100 --fold_number=0 --trainJson=train_temporal_10.json --testJson=test_temporal_10.json --batch_size=24 --pretrained_pointnet_weights=model40checkpoints/modelnet40_2048_128.pth
python test.py --model_path=output_pcd_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_10/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train_temporal_10.json --testJson=test_temporal_10.json  --batch_size=24 --embedding_size=256
Accuracy=90.05992973754908%                      
python test.py --model_path=output_pcd_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_pcd_n_10/fold_0 --dataset=PCDCows --current_fold=0 --trainJson=train.json --testJson=test.json  --batch_size=24 --embedding_size=256 --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=88.01635415198082%   
```
