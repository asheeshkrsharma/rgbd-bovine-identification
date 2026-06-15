# Experiments

## n==0, depth

```bash
python train.py --out_path=output_depth_softmaxResnet50_n_0/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
python test.py --model_path=output_depth_softmaxResnet50_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
Accuracy=99.74078341013825%
python test.py --model_path=output_depth_softmaxResnet50_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.64753982799944%
```

## n==2, depth

```bash
python train.py --out_path=output_depth_softmaxResnet50_n_2/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
python test.py --model_path=output_depth_softmaxResnet50_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
Accuracy=99.76958525345621%
python test.py --model_path=output_depth_softmaxResnet50_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.59114620047934%
```

## n==4, depth

```bash
python train.py --out_path=output_depth_softmaxResnet50_n_4/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
python test.py --model_path=output_depth_softmaxResnet50_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
Accuracy=98.83792996591261%
python test.py --model_path=output_depth_softmaxResnet50_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.6888481601579%
```

## n==6, depth

```bash
python train.py --out_path=output_depth_softmaxResnet50_n_6/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
python test.py --model_path=output_depth_softmaxResnet50_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
Accuracy=98.45057328788349%
python test.py --model_path=output_depth_softmaxResnet50_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.57606090511773%
```

## n==8, depth

```bash
python train.py --out_path=output_depth_softmaxResnet50_n_8/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
python test.py --model_path=output_depth_softmaxResnet50_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
Accuracy=96.0016155088853%
python test.py --model_path=output_depth_softmaxResnet50_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=96.61638234879459%
```

## n==10, depth

```bash
python train.py --out_path=output_depth_softmaxResnet50_n_10/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
python test.py --model_path=output_depth_softmaxResnet50_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
Accuracy=96.56953916098368%
python test.py --model_path=output_depth_softmaxResnet50_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_softmaxResnet50_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=96.32031580431412% 
```
