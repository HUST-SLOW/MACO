<h1 align="center">Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification</h1>

<p align="center">
    <img src="assets/logo.png" width="400"/>
</p>

**This is an official PyTorch implementation for "Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification". We propose *MACO*, a novel multi-class anomaly classification framework that learns comprehensive anomaly representations and dynamically estimates class number without prior knowledge.**


Authors:  [Xurui Li](https://xrli-u.github.io/) | [Enjie Xu](https://github.com/hw0wh/) | [Chenzhou Li](https://github.com/Li-chenzhou/) | [Shilei Zeng](https://github.com/ShileiZeng) | [Dayou Huang](https://github.com/d339293440) | [Tianyi Ma](https://github.com/T1any1-Ma) | [Yu Zhou](https://github.com/zhouyu-hust)

Institutions: Huazhong University of Science and Technology

### <img src="assets/memo/mako-star.png" width="35" alt=""> Paper: [Arxiv](https://arxiv.org/pdf/2410.14379.pdf)

## <img src="assets/memo/mako-surprise.png" width="35" alt=""> Updates:
***2026-12-07***

The complete code of our method **MACO** is released.
All image data and model weights can be downloaded below.

***2026-12-01***

Our method **MACO** has been accepted to AAAI 2027 !

<span id='all_catelogue'/>

## <img src="assets/memo/mako-success.png" width="35" alt=""> Catalogue

* <a href='#abstract'>1. Abstract</a>
* <a href='#setup'>2. Environment setup</a>
* <a href='#datasets'>3. Datasets</a>
  * <a href='#datasets_mvtec_ad'>MVTec AD</a>
  * <a href='#datasets_mtd'>MTD</a>
  * <a href='#datasets_aebad'>AeBAD</a>
* <a href='#quick_use'>4. Run MACO </a>
  * <a href='#maco_training'>Training</a>
  * <a href='#maco_testing'>Testing</a>
* <a href='#results_datasets'>5. Results </a>
* <a href='#citation'>6. Citation</a>
* <a href='#thanks'>7. Acknowledgements</a>
* <a href='#license'>8. License</a>

<span id='abstract'/>

## Abstract: <a href='#all_catelogue'>[Back to Catalogue]</a>
Multi-class anomaly classification in industrial vision remains challenging due to noisy/incomplete anomaly representations and the unknown number of anomaly classes.
To overcome this, we propose MACO, a novel multi-class anomaly classification framework that learns comprehensive representations and dynamically estimates class number without prior knowledge.

First, a soft-focus attention uses anomaly maps to concentrate on relevant abnormal regions, while suppressing background noise.
Second, auxiliary classification (\texttt{[A-CLS]}) tokens complement the \texttt{[CLS]} token.
They collectively attend to diverse anomaly sub-regions, yielding more holistic and discriminative features.
These \texttt{[A-CLS]} tokens are also effective across more tasks and domains.
To infer the class number, we propose Correlation-based Number Estimation strategy.
It computes the average correlation among labeled classes and transfers its separability cue to the unlabeled set.

Experiments on MVTec AD and MTD datasets demonstrate our superiority.
Under known class number, MACO improves ARI by 6.5\% and $\textbf{16.3\%}$ on both datasets, respectively.
In the more challenging unknown number scenario, it achieves an $\textbf{11.2\%}$ NMI gain on MTD and outperforms existing number estimation strategies by $\textbf{24.1\%}$ UPS on MVTec AD.

![pipline](./assets/pipeline.png) 

<span id='setup'/>

## <img src="assets/memo/mako-think.png" width="35" alt=""> Setup: <a href='#all_catelogue'>[Back to Catalogue]</a>
### Environment:
- Python 3.8
- CUDA 11.8
- PyTorch 1.9.0

Clone the repository:

```
git clone https://github.com/HUST-SLOW/MACO.git
```

Create virtual environment:

```
conda create --name MACO python=3.8
conda activate MACO
```

Install the required packages:

```
conda install pytorch==1.9.0 torchvision==0.10.0 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

<span id='datasets'/>

## <img src="assets/memo/mako-code.png" width="35" alt=""> Datasets: <a href='#all_catelogue'>[Back to Catalogue]</a>
We conduct the multi-class anomaly classification on industrial datasets MVTec AD [(download)](https://www.mvtec.com/company/research/datasets/mvtec-ad/) and Magnetic Tile Defect [(download)](https://github.com/abin24/Magnetic-tile-defect-datasets.).
These datasets and their corresponding anomaly maps are placed under the `./data` folder.

<span id='datasets_mvtec_ad'/>

### [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad/)

The output of the anomaly detection model should be organized according to the following directory structure. The data can be downloaded via [\[Google drive ](https://drive.google.com/file/d/1Fe798qpfsEArUXCrElc57UVuoiuxTN2f/view?usp=sharing)[| Baidu drive\]](https://pan.baidu.com/s/1Gu7ooHcpkyEs38VGq8X3Mg?pwd=miku).

```
data
|-- mvtec_musc_anomaly_maps
|-----|-- bottle
|-----|-----|-- anomaly_maps
|-----|-----|-----|-- good
|-----|-----|-----|-----|-- 000.png
|-----|-----|-----|-----|-- 001.png
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- broken_large
|-----|-----|-----|-----|-- 000.png
|-----|-----|-----|-----|-- 001.png
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- broken_small
|-----|-----|-----|-- ...
|-----|-----|-- images
|-----|-----|-----|-- good
|-----|-----|-----|-----|-- 000.png
|-----|-----|-----|-----|-- 001.png
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- broken_large
|-----|-----|-----|-----|-- 000.png
|-----|-----|-----|-----|-- 001.png
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- broken_small
|-----|-----|-----|-- ...
|-----|-- cable
|-----|-- ...
```


<span id='datasets_mtd'/>

### [Magnetic Tile Defect (MTD)](https://github.com/abin24/Magnetic-tile-defect-datasets.)

The output of the anomaly detection model should be organized according to the following directory structure. The data can be downloaded via [\[Google drive ](https://drive.google.com/file/d/12SzQFFyameL94i75PTE19KXjJDzDBa3t/view?usp=sharing)[| Baidu drive\]](https://pan.baidu.com/s/1rIP8e__w0FlRf2McpQj7Qg?pwd=miku).
```

data
|-- mtd_musc_anomaly_maps
|-----|--- MTD
|-----|-----|-- anomaly_maps
|-----|-----|-----|-- MT_Free
|-----|-----|-----|-----|-- exp1_num_10181.jpg
|-----|-----|-----|-----|-- exp1_num_10334.jpg
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- MT_Blowhole 
|-----|-----|-----|-----|-- exp1_num_108719.jpg
|-----|-----|-----|-----|-- exp1_num_108889.jpg
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- MT_Break
|-----|-----|-----|-- ...
|-----|-----|-- images
|-----|-----|-----|-- MT_Free
|-----|-----|-----|-----|-- exp1_num_10181.jpg
|-----|-----|-----|-----|-- exp1_num_10334.jpg
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- MT_Blowhole 
|-----|-----|-----|-----|-- exp1_num_108719.jpg
|-----|-----|-----|-----|-- exp1_num_108889.jpg
|-----|-----|-----|-----|-- ...
|-----|-----|-----|-- MT_Break
|-----|-----|-----|-- ...
```

<span id='datasets_aebad'/>

### [Aero-engine Blade Anomaly Detection Dataset (AeBAD)](https://github.com/zhangzilongc/MMR)

For the labeled set $\mathcal{D^\mathbf{l}}$ (base class), we use the sub-dataset AeBAD-S in the AeBAD dataset [(download)](https://github.com/zhangzilongc/MMR).
It contains four anomaly classes: breakdown, ablation, fracture, and groove.

Following AnomalyNCD [(Code)](https://github.com/HUST-SLOW/AnomalyNCD), the AeBAD dataset needs to be processed by running the script ```python datasets/aebad_preprocess.py```.
```
python datasets/aebad_preprocess.py
```
We also provide the processed dataset `AeBAD_crop` [\[Google drive ](https://drive.google.com/file/d/194hkHxqjYXh5RD6I4Fb6sqfD7pGrjifS/view?usp=sharing)[| Baidu drive\]](https://pan.baidu.com/s/1Lcsci7VKlzBu9t9dyD2TGA?pwd=miku).

<span id='quick_use'/>

## <img src="assets/memo/mako-code.png" width="35" alt=""> Run MACO: <a href='#all_catelogue'>[Back to Catalogue]</a>

<span id='maco_training'/>

### Training process

We provide training scripts for both the MVTec AD and MTD datasets. The code covers two experimental settings: 1) the number of classes is known, and 2) the number of classes is unknown.
All the training scripts in ``scripts/maco.sh``:
```
bash scripts/maco.sh
```

The key arguments of the script are as follows:

- ``gpu``: The gpu id for training.

- ``runner_name``: The name of experiment. 

- ``dataset``: The name of the unlabeled image dataset.

- ``category``: The product name of unlabeled images $\mathcal{D^\mathbf{u}}$.

- ``novel_data_path``: The directory path of unlabeled images and anomaly maps.

- ``base_data_path``: The directory path of labeled images and anomaly maps.

- ``unknown_tag``: If set to ``False``, the code runs under the "the number of classes is known"​ setting. If set to ``True``, it uses the "the number of classes is unknown"​ setting.

All checkpoints and metrics will be stored in the `./outputs/<RUN_EXP>`.

<span id='maco_testing'/>

### Testing process

We provide testing scripts for both the MVTec AD and MTD datasets. The code covers two experimental settings: 1) the number of classes is known, and 2) the number of classes is unknown.
All the testing scripts in ``scripts/maco_test.sh``:
```
bash scripts/maco_test.sh
```

The additional key arguments of the script are as follows:

- ``only_test``: If set to ``True``, the test mode is enabled; otherwise, the training mode is used.

- ``checkpoint_path``: The path to the trained ``model.pt`` weight file.

The trained model checkpoints are available for download via the following links:
|      -       |            known class number            |           unknown class number           |
| :----------: | :--------------------------------------: | :--------------------------------------: |
| __MVTec AD__ | [Baidu drive](https://pan.baidu.com/s/1wIX2vrww2065-a0hYv6d2A?pwd=miku) | [Baidu drive](https://pan.baidu.com/s/1GGHm2lEchDGMrJVnIe6L6A?pwd=miku) |
|   __MTD__    | [Baidu drive](https://pan.baidu.com/s/1RGdtI1l5_qCB0ZhFRRUPSg?pwd=miku) | [Baidu drive](https://pan.baidu.com/s/1ELhJJAL1Kf06jMhGfAgx_A?pwd=miku) |

<span id='results_datasets'/>

## <img src="assets/memo/mako-celebrate.png" width="35" alt=""> Results: <a href='#all_catelogue'>[Back to Catalogue]</a>
We report the quantitative results on the MVTec AD and MTD datasets.
All the results are implemented by the default settings in our paper.

### The class number is known
| Datasets | Metric |  UNO  |  GCD  | SimGCD | AMEND | AC (Unsup.) | AnomalyNCD+MuSc | MACO+MuSc |
| :------: | :----: | :---: | :---: | :----: | :---: | :---------: | :-------------: | :-------: |
| MVTec AD |  NMI   | 0.146 | 0.417 | 0.452  | 0.431 |    0.525    |      0.613      | **0.657** |
|          |  ARI   | 0.052 | 0.302 | 0.346  | 0.333 |    0.431    |      0.526      | **0.591** |
|          |   F1   | 0.342 | 0.553 | 0.569  | 0.542 |    0.604    |      0.712      | **0.749** |
|   MTD    |  NMI   | 0.034 | 0.211 | 0.105  | 0.138 |    0.179    |      0.268      | **0.422** |
|          |  ARI   | 0.011 | 0.115 | 0.048  | 0.067 |    0.120    |      0.228      | **0.391** |
|          |   F1   | 0.221 | 0.381 | 0.293  | 0.324 |    0.346    |      0.509      | **0.631** |

### The class number is unknown
| Datasets | Metric |  w/o  |  DTC  | DAEM  |  GCD  |  CMS  | ProtoGCD | MACO (ours) |
| :------: | :----: | :---: | :---: | :---: | :---: | :---: | :------: | :---------: |
| MVTec AD | MAPE ↓ | 1.450 | 0.490 | 0.450 | 0.560 | 0.610 |  0.600   |  **0.384**  |
|          | UPS ↑  | 0.491 | 0.576 | 0.517 | 0.323 | 0.267 |  0.563   |  **0.817**  |
|   MTD    | MAPE ↓ | 0.830 | 0.500 | 0.500 | 0.670 | 0.670 |  0.330   |  **0.000**  |
|          | UPS ↑  | 0.546 | 0.400 | 0.400 | 0.200 | 0.200 |  0.600   |  **1.000**  |


<span id='citation'/>

## <img src="assets/memo/mako-wave.png" width="35" alt=""> Citation: <a href='#all_catelogue'>[Back to Catalogue]</a>

If you find this repo useful for your research, please consider citing our related papers:
```
@inproceedings{aaai2027maco,
  title={Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification},
  author={Li, Xurui and Xu, Enjie and Li, Chenzhou and Zeng, Shilei and Huang, Dayou and Ma, Tianyi and Zhou, Yu},
  booktitle={Proceedings of the AAAI conference on artificial intelligence (AAAI)},
  year={2027}
}
```

```
@inproceedings{cvpr2025anomalyncd,
  title={AnomalyNCD: Towards Novel Anomaly Class Discovery in Industrial Scenarios},
  author={Huang, Ziming and Li, Xurui and Liu, Haotian and Xue, Feng and Wang, Yuzhe and Zhou, Yu},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2025}
}
```

```
@article{pami2026muscv2,
  title={Musc-v2: Zero-shot multimodal industrial anomaly classification and segmentation with mutual scoring of unlabeled samples},
  author={Li, Xurui and Xue, Feng and Zhou, Yu},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  year={2026},
  publisher={IEEE}
}
```

```
@inproceedings{iclr2024musc,
  title={MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images},
  author={Li, Xurui and Huang, Ziming and Xue, Feng and Zhou, Yu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
}
```

<span id='thanks'/>

## <img src="assets/memo/mako-thanks.png" width="35" alt=""> Acknowledgements: <a href='#all_catelogue'>[Back to Catalogue]</a>

The codebase is built on repos: https://github.com/CVMI-Lab/SimGCD, https://github.com/sgvaze/generalized-category-discovery, and https://github.com/HUST-SLOW/AnomalyNCD.

<span id='license'/>

## License: <a href='#all_catelogue'>[Back to Catalogue]</a>

MACO is released under the **MIT Licence**, and is fully open for academic research and also allow free commercial usage. To apply for a commercial license, please contact yuzhou@hust.edu.cn.
