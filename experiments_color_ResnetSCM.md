# Experiments

## n==0, color

```bash
python train.py --out_path=output_color_n_0/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
python test.py --model_path=output_color_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
Accuracy=99.76958525345621%
python test.py --model_path=output_color_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.77442548991964% 
```

## n==2, color

```bash
python train.py --out_path=output_color_n_2/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
python test.py --model_path=output_color_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
Accuracy=99.79838709677419%
python test.py --model_path=output_color_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.77442548991964%  
```

## n==4, color

```bash
python train.py --out_path=output_color_n_4/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
python test.py --model_path=output_color_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
Accuracy=99.51967771924389%
python test.py --model_path=output_color_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.46426053855915% 
```

## n==6, color

```bash
python train.py --out_path=output_color_n_6/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
python test.py --model_path=output_color_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
Accuracy=99.27176944530524%   
python test.py --model_path=output_color_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.33737487663893%  
```

## n==8, color

```bash
python train.py --out_path=output_color_n_8/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
python test.py --model_path=output_color_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
Accuracy=98.88933764135702% 
python test.py --model_path=output_color_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.9426194839983%
```

## n==10, color

```bash
python train.py --out_path=output_color_n_10/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmaxSCM --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
python test.py --model_path=output_color_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
Accuracy=98.1401115933044%
python test.py --model_path=output_color_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.9426194839983%
```