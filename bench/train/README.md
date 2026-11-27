# Training benchmarks

`contention.py`: how much a loader and a trainer slow each other down on one GPU.

The trainer is the ResNet training step of [ffcv-imagenet](https://github.com/libffcv/ffcv-imagenet)
(Apache-2.0, Leclerc et al., "FFCV: Accelerating Training by Removing Data Bottlenecks", CVPR 2023),
reimplemented from its `train_imagenet.py` (no code copied verbatim): BlurPool before strided convs,
channels_last, fp16 autocast + GradScaler, SGD (momentum 0.9, weight decay 5e-5, none on BN), label
smoothing 0.1, cyclic LR (1e-4 x lr -> lr at epoch 2 -> 0 at epoch 16), configs rn18 lr 0.5 / rn50 lr 1.7 at
batch 1024. Input: RandomResizedCrop (0.08-1) + flip at 160-192 px, fp16 normalised. Progressive resizing
is measured per resolution (`--res 160`, `--res 192`), not ramped.

ResNet-18 is loader-bound on an A100 (ffcv-imagenet: 16 epochs in 35 min = ~9.7k img/s); ResNet-50 sits near
the crossover. Per loader: trainer alone (GPU-resident batches), loader alone, joint; contention =
1 - joint / min(trainer, loader); step slowdown = joint GPU ms per step / alone - 1.
