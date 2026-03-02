
## Environment Requirements

* Python == 3.9.21
* PyTorch == 2.5.1 
* PyTorch Geometric == 2.3.1 
* pandas == 2.2.3
* numpy == 1.26.4 
* tqdm == 4.67.1

## Training & Evaluation

* ML-1M 
  ```bash
  python main.py --dataset ml-1m  --offset 3.5 --dim 256 --lr 0.005 --batch_size 1024 --p_layers 4 --n_layers 5 --o_layers 4 --epoch 1000 --reg 0.1 
  ```
* Yelp
  ```bash
  python main.py --dataset yelp   --offset 3.5 --dim 256 --lr 0.003 --batch_size 1024  --p_layers 4 --n_layers 5 --o_layers 4 --epoch 1000 --reg 0.05
  ```
* Douban
  ```bash
  python main.py --dataset douban --version 1 --offset 3.5 --dim 128 --lr 0.005 --batch_size 512  --p_layers 4 --n_layers 5 --o_layers 4 --epoch 1000 --reg 0.1 
  ```
