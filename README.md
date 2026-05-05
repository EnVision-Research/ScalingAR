<h2 align="center"> [ICML'26] Go with Your Gut: Scaling Confidence for Autoregressive Image Generation</h2>
<div align="center">

_**[Harold H. Chen](https://haroldchen19.github.io/)<sup>1,2*</sup>, [Xianfeng Wu](https://github.com/XianfengWu01)<sup>3*</sup>, [Wen-Jie Shu](https://scholar.google.com/citations?user=bM_lvLAAAAAJ&hl=en)<sup>2</sup>, [Rongjin Guo](https://scholar.google.com/citations?user=kd5fk8EAAAAJ&hl=en)<sup>4</sup>, [Disen Lan](https://landisen.github.io/)<sup>5</sup>, [Harry Yang](https://leehomyc.github.io/)<sup>2</sup>, [Ying-Cong Chen](https://www.yingcong.me/)<sup>1,2†</sup>**_
<br><br>
<sup>*</sup>Equal Contribution; <sup>†</sup>Corresponding Author
<br>
<sup>1</sup>HKUST(GZ), <sup>2</sup>HKUST, <sup>3</sup>PolyU, <sup>4</sup>CityUHK, <sup>5</sup>FDU

<h5 align="center"> If you like our project, please give us a star ⭐ on GitHub for latest update.  </h2>

 <a href='https://arxiv.org/abs/2509.26376'><img src='https://img.shields.io/badge/arXiv-2509.26376-b31b1b.svg'></a>
<br>

</div>


## Abstract
Test-time scaling (TTS) has demonstrated remarkable success in enhancing large language models, yet its application to next-token prediction (NTP) autoregressive (AR) image generation remains largely uncharted. Existing TTS approaches for visual AR (VAR), which rely on frequent partial decoding and external reward models, are ill-suited for NTP-based image generation due to the inherent incompleteness of intermediate decoding results. To bridge this gap, we introduce ScalingAR, the first TTS framework specifically designed for NTP-based AR image generation that eliminates the need for early decoding or auxiliary rewards. ScalingAR leverages *token entropy* as a novel signal in visual token generation and operates at two complementary scaling levels: (***i***) ***Profile Level***, which streams a calibrated confidence state by fusing intrinsic and conditional signals; and (***ii***) ***Policy Level***, which utilizes this state to adaptively terminate low-confidence trajectories and dynamically schedule guidance for phase-appropriate conditioning strength. Experiments on both general and compositional benchmarks show that ScalingAR **(1)** improves base models by 12.5% on GenEval and 15.2% on TIIF-Bench, **(2)** efficiently reduces visual token consumption by 62.0% while outperforming baselines, and **(3)** successfully enhances robustness, mitigating performance drops by 26.0% in challenging scenarios.

<table class="center">
    <tr>
    <td><img src="asset/scalingar.png"></td>
    </tr>
</table>

## 🚩 Model Zoo

Please download models, put them in the folder `./pretrained_models`.
### VQ-VAE
Method | params | tokens | weight
--- |:---:|:---:|:---:
vq_ds16_t2i | 72M | 16x16 | [vq_ds16_t2i.pt](https://huggingface.co/peizesun/llamagen_t2i/resolve/main/vq_ds16_t2i.pt)

### T5
```bash
huggingface-cli download  --resume-download google/flan-t5-xl --local-dir google/flan-t5-xl
```

### LlamaGen
Method | params | tokens | weight 
--- |:---:|:---:|:---:
LlamaGen-XL  | 775M | 32x32 | [t2i_XL_stage2_512.pt](https://huggingface.co/peizesun/llamagen_t2i/resolve/main/t2i_XL_stage2_512.pt)

### AR-GRPO
```bash
huggingface-cli download  --resume-download gCSshihao/AR-GRPO_T2I_XL_256 --local-dir CSshihao/AR-GRPO_T2I_XL_256
```


## 🚀 Install

1. Clone this repository and navigate to source folder
```bash
cd ScalingAR
```

2. Build Environment 


```Shell
echo "Creating conda environment"
conda create -n ScalingAR python=3.10
conda activate ScalingAR

echo "Installing dependencies"
pip install -r requirements.txt
```


## 📍 Inference

### LlamaGen

```bash
PYTHONPATH=. python llamagen/sample_entropy.py --vq-ckpt ${VQ_CKPT} --gpt-ckpt ${LlamaGen_CKPT} --gpt-model GPT-XL --t5-path ${T5_PATH} --image-size 512
```

### AR-GRPO

```bash
PYTHONPATH=. python AR_GRPO/sample_entropy.py --ckpt-path ${AR-GRPO_CKPT} --t5-path ${T5_PATH} --delay_load_text_encoder True --image-size 256
```

## 📝 Citation
Please consider citing our paper if our code is useful:
```bib
@article{chen2025go,
  title={Go with Your Gut: Scaling Confidence for Autoregressive Image Generation},
  author={Chen, Harold Haodong and Wu, Xianfeng and Shu, Wen-Jie and Guo, Rongjin and Lan, Disen and Yang, Harry and Chen, Ying-Cong},
  journal={arXiv preprint arXiv:2509.26376},
  year={2025}
}
```

## 🍗 Acknowledgement

Our ScalingAR is developed based on the codebases of [LlamaGen](https://github.com/FoundationVision/LlamaGen) and [AR-GRPO](https://github.com/Kwai-Klear/AR-GRPO), and we would like to thank the developers of both.

