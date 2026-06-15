# Experiments

## n==0, color

```bash
python train.py --out_path=output_color_softmaxResnet50_n_0/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
python test.py --model_path=output_color_softmaxResnet50_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_0.json --testJson=test_temporal_0.json
Accuracy=99.76958525345621%
python test.py --model_path=output_color_softmaxResnet50_n_0/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_0/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.73213026927958%     
```

## n==2, color

```bash
python train.py --out_path=output_color_softmaxResnet50_n_2/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
python test.py --model_path=output_color_softmaxResnet50_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_2.json --testJson=test_temporal_2.json
Accuracy=99.79838709677419%
python test.py --model_path=output_color_softmaxResnet50_n_2/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_2/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"

```

## n==4, color

```bash
python train.py --out_path=output_color_softmaxResnet50_n_4/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
python test.py --model_path=output_color_softmaxResnet50_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_4.json --testJson=test_temporal_4.json
Accuracy=99.4267121165169%
python test.py --model_path=output_color_softmaxResnet50_n_4/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_4/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.5629493867193%
```

## n==6, color

```bash
python train.py --out_path=output_color_softmaxResnet50_n_6/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
python test.py --model_path=output_color_softmaxResnet50_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_6.json --testJson=test_temporal_6.json
Accuracy=99.4267121165169%
python test.py --model_path=output_color_softmaxResnet50_n_6/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_6/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.53475257295925%
```

## n==8, color

```bash
python train.py --out_path=output_color_softmaxResnet50_n_8/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
python test.py --model_path=output_color_softmaxResnet50_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_8.json --testJson=test_temporal_8.json
Accuracy=98.54604200323102%
python test.py --model_path=output_color_softmaxResnet50_n_8/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_8/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=99.02720992527844%
```

## n==10, color

```bash
python train.py --out_path=output_color_softmaxResnet50_n_10/ --dataset=SixteenBitCows --folds_file=datasets/SixteenBitCows/splits/10-90.json --loss_function=OnlineTripletSoftmaxLoss --model=TripletResnetSoftmax --num_epochs=10 --fold_number=0 --type=color --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
python test.py --model_path=output_color_softmaxResnet50_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train_temporal_10.json --testJson=test_temporal_10.json
Accuracy=98.49142384790245%
python test.py --model_path=output_color_softmaxResnet50_n_10/fold_0/current_model_state.pkl --folds_file=datasets/SixteenBitCows/splits/10-90.json --save_path=output_color_softmaxResnet50_n_10/fold_0 --dataset=SixteenBitCows --current_fold=0 --type=color  --trainJson=train.json --testJson=test.json --datasetRoot="/home/asheesh/Documents/Repositories/Depth-Only-Identification/sion-lucy-dataset-prep/Sion_Lucy_Asheesh_Dataset"
Accuracy=98.82983222895813%
```
