# Representation Adaptation in Transfer Learning
Transfer learning enables deep neural networks to adapt to new tasks by reusing representations learned during pretraining, reducing the need for large labeled datasets and extensive computational resources. However, the extent to which pretrained features remain transferable across different visual domains, and how they evolve during fine-tuning, remains an active area of research. This project investigates representation learning and adaptation in pretrained computer vision models, using cross-domain image classification as an experimental setting.  
  
**The research will include:**  
Until end of November (hopefully):
- Baseline Implementatino: Build conventional transfer learning baselines unsing ImageNet-pretrained ResNet, including linear probing and partial fine-tuning, maybe some partial fine-tuning.
- Dataset Selection: Evaluate transfer learning on datasets with varying degrees of domain shift, including medical imaging datasets maybe even with limited labeled data and class imbalance. Start with the Pneumonia dataset.
- Literature Review: Investigate recent research on representation adaptation in finetuning and efficient finetuning strategies.
- SpotTune: Reimplmement SpotTune and evaluate performance against the baselines
- Representation Analysis: Try out some methods to evaluate representation adaptation, with PCA, attached linear classifiers and CKA, see what happens.
- Write a small little report

From December on:  
- Maybe the gained insight can be used as a basis for investigating an interesting research question. Think of something that could improve the proposed method in SpotTune.
- Investigate whether findings generalize to different model architectures, datasets, and levels of domain shift.


The scope remains intentionally exploratory, allowing research questions, experimental methods, and potential extensions to evolve based on empirical findings. The emphasis is on reproducible experimentation, rigorous evaluation, and hypothesis-driven analysis rather than achieving state-of-the-art classification performance.

Pretrained model sources:
ResNet-50 pretrained on imagenet-1k(torchvision): https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html  
Paper: https://arxiv.org/pdf/1512.03385  
ViT pretrained on imagenet-1k(huggingfac):  
https://huggingface.co/timm/vit_small_patch16_224.augreg_in1k  
Paper: https://arxiv.org/pdf/2010.11929  
Convnext-tiny pretrained on imagenet-1k(torchvision):  
https://docs.pytorch.org/vision/main/models/generated/torchvision.models.convnext_tiny.html?utm_source=chatgpt.com  
Paper:https://arxiv.org/pdf/2201.03545  
https://docs.pytorch.org/vision/main/models/generated/torchvision.models.convnext_tiny.html?utm_source=chatgpt.com  

