# Models and settings

| File | Model | Parameters | Trained by us? |
|---|---|---|---|
| `weights/finetuned_attention_unet.pt` | Attention U-Net, ResNet-18 encoder | 14.5M | Yes, used by the demo |
| `weights/best_attention_unet.pt` | Same model, first version | 14.5M | Yes, kept to compare |
| `weights/best_colorization_model.pth` | ECCV16 (Zhang et al.) | 32.2M | Only the last layer of `model8` |
| `weights/my_simple_srcnn.pth` | SimpleSRCNN, 5 convolutions | 98,051 | Yes, from scratch |
| `big-lama-half.pt` (downloaded) | Big LaMa (Suvorov et al.), 16-bit copy | 51.0M | No, pretrained |

## Training settings

| | Mask, first version | Colorization | Sharpening |
|---|---|---|---|
| Epochs | 15, best kept (epoch 9) | 5, best kept (epoch 5) | 30 |
| Batch size | 8 | 8 | 16 |
| Optimizer | AdamW, 1e-4 encoder, 1e-3 decoder, weight decay 1e-4 | Adam, 1e-5 | Adam, 1e-3 |
| Loss | BCE + Dice | L1 on a and b | L1 + 0.1 x Sobel edge loss |
| Seed | 42 for the split | 42 for the split | 42 |

The settings for the fine-tuned mask model are not in this repository yet.

## Settings in the demo

| Setting | Value | Why |
|---|---|---|
| Corner detection width | 640 px | Best of the widths we tried on real phone photos |
| Median blur, dilation | 21, 2 passes | Defaults of `flatten.py` |
| Largest side | 1024 px | Speed on a CPU |
| Mask cut-off | 0.5 | Same as the notebook |
| Second look at half size, opening with a 23 px circle | | Finds wide tears, which the model misses at full size |
| Mask growth before filling | 1/50 of the longest side | `restoration.ipynb` found that growing an exact mask does not help. Our predicted mask misses the soft edge of a rip, and LaMa copies that edge back into the gap. The cost is a slightly worse LPIPS on the dataset's faint scratches (0.340 instead of 0.321) |

We also fine-tuned Big LaMa. It scored better on LPIPS (0.287 against 0.301) but sometimes left red traces where the scratch was, so the demo uses the original.
