# **TinyOcuNet**

*A Lightweight Deep Learning Model for Ocular Disease Classification*

### **Model Design**

| **Classification Type**        | **Architecture / Features**                                                                                                              | **Purpose**                                 |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| **Binary Classification**      | Derived from **VGG**, with fewer convolutional layers for efficiency                                                                     | Classify **Cataract vs. Normal Eye**        |
| **Multi-Class Classification** | Incorporates **Squeeze-and-Excitation (SE) blocks** at the end of each convolutional block; learns discriminative channel-level features | Generalizes to **multiple ocular diseases** |

> Training uses **mixed precision** to reduce model size and training time while maintaining strong performance.

---

### **Usage**

#### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 2. Run the Streamlit Demo

```bash
streamlit run ./demo/main.py
```

---

### **Loss and Accuracy Curves**

Results for **Multiple Ocular Eye Disease Classification**.

| Best Epoch | Train Loss | Test Loss | Train Acc | Test Acc |
| ---------- | ---------- | --------- | ------------------ | ----------------- |
| 81         | 0.2602     | 0.1780    | 90.37              | 92.87             |

**Training Curves:**
![Loss curve](assets/loss.png)
![Accuracy curve](assets/acc.png)

---

### **Pretrained Models**

Pre-trained weights are available in the `models/` directory.
To load the trained model (in Colab or locally):

```python
model.load_state_dict(torch.load("models/MultipleEyeDiseaseDetectModel.pth"))
```

---

### **Repository Structure**

```
TinyOcuNet/
│
├── demo/                     # Streamlit demo application
├── models/                   # Pre-trained model weights
├── notebooks/                # Training notebooks
├── requirements.txt          # Dependencies
├── Multiple_Eye_Disease_Detection.ipynb
└── main.py
```

<img src="https://user-images.githubusercontent.com/74038190/213844263-a8897a51-32f4-4b3b-b5c2-e1528b89f6f3.png" width="25px" /> *If you find this project useful, consider starring the repository to support further development.*
