# Experiments

## n==0, depth

```bash
python train.py --out_path=output_depth_n_0/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
python test.py --model_path=output_depth_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
Accuracy=99.7839861751152%
python test.py --model_path=output_depth_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.61934301423939%
```

## n==2, depth

```bash
python train.py --out_path=output_depth_n_2/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
python test.py --model_path=output_depth_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
Accuracy=99.72638248847926%
python test.py --model_path=output_depth_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
ccuracy=99.52065416607924%
```

## n==4, depth

```bash
python train.py --out_path=output_depth_n_4/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
python test.py --model_path=output_depth_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
Accuracy=98.54353889061048
python test.py --model_path=output_depth_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.5619624982377%
```


## n==6, depth
```bash
python train.py --out_path=output_depth_n_6/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
python test.py --model_path=output_depth_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
Accuracy=98.60551595909513%   
python test.py --model_path=output_depth_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.64655293951785%
```

## n==8, depth
```bash
python train.py --out_path=output_depth_n_8/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
python test.py --model_path=output_depth_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
Accuracy=95.69870759289176%
python test.py --model_path=output_depth_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=96.48949668687439%  
```

## n==10, depth
```bash
python train.py --out_path=output_depth_n_10/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=depth --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
python test.py --model_path=output_depth_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
Accuracy=95.74292209134119%    
python test.py --model_path=output_depth_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_depth_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=depth  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=96.82785845199491%
```