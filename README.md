# Adapro
:pushpin: This is a PyTorch implementation of **Adapro**

## 🛠Setup

```bash
git clone https://github.com/labiip/Adapro.git
cd Adapro
conda create -n Adapro python=3.8
conda activate Adapro
cd Adapro && pip install -r requirements.txt
```

**Tips A**: We test the framework using pytorch=1.12.0, and the CUDA compile version=11.3. Other versions should be also fine but not totally ensured.

## 📚Data Preparation
**PALM**:  The dataset is based on a publicly available fundus image dataset, which can be accessed from [here]([https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset](https://springernature.figshare.com/collections/PALM_Open_Fundus_Photograph_Dataset_with_Pathologic_Myopia_Recognition_and_Anatomical_Structure_Annotation/6224616/1)). 
In this work, we re-selected and re-organized a subset of the original data to construct a PPA lesion segmentation dataset used in our experiments.

**MTPPA**:  This dataset is a private clinical dataset collected in collaboration with a medical institution.

For access to the curated PALM and MTPPA datasets used in this work, please contact the authors.
Access will be subject to institutional approval and applicable regulations.
