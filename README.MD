### *Gradient-Based Image Generation & Adversarial Attacks using Qwen3-VL*

This repository contains two experiments demonstrating how to **optimize or perturb images via gradients flowing through a frozen vision–language model (VLM)** — in this case **Qwen3-VL-2B-Instruct**.

Using a fixed text prompt and a differentiable image tensor, we perform gradient-based optimization to:

* **Synthesize images from noise** that the model describes as “dog”
* **Modify a real image** (e.g., a cat) with *tiny perturbations* until the model misclassifies it as “dog”

![Example per-layer attention GIF](docs/image.png)

These scripts illustrate core ideas behind:

* Feature visualization
* Activation maximization
* Adversarial attacks
* Multimodal interpretability and optimization

---

# 📂 Repository Structure

```
.
├── noisy_generation.py          # Generates an image from pure noise to trigger a target concept (e.g., "dog")
├── adversarial_generation.py    # Adds adversarial perturbations to a real image to force misclassification
├── cat.png                      # Example input image used in the adversarial experiment
├── adv_steps/                   # Saved intermediate adversarial results (auto-created)
└── README.md
``
---

# 🧠 Core Concept Behind Both Scripts

Both experiments revolve around the same fundamental idea:

> **We treat the input image as a learnable parameter and optimize it with gradient ascent so that Qwen3-VL produces a target output token (“dog”).**

At each iteration:

1. We feed an image + text prompt into Qwen3-VL.
2. The model outputs logits for the *next* token.
3. We extract the logit for `"dog"`.
4. We **maximize** that logit.
5. We backpropagate gradients **into the image**.
6. We update the image (gradient ascent).
7. We optionally apply regularization to keep the image smooth or perturbation small.

This works because:

* Qwen3-VL is differentiable w.r.t. its image input.
* The tokenizer gives us an exact token ID for `"dog"`.
* We always target the **first generated token** after a fixed prompt.

---

# 🎯 Key Components of The Method

### **1. Objective**

We maximize:

```
logit("dog")
```

at the first generation step.

The optimization loss is:

```
loss = -logit("dog") + λ_tv * TV(image) + λ_l2 * ||image||²
```

Why negative?
Because optimizers *minimize*, so we minimize `-logit("dog")` which is equivalent to doing gradient ascent on the dog logit.

---

### **2. Fixed Prompt**

We always pass the same question to Qwen3-VL, such as:

```
"What animal is in this image? Answer with one word."
```

This ensures consistency — only the image changes.

---

### **3. Token ID for “dog”**

We use Qwen’s tokenizer to extract the exact token ID representing `"dog"`.

This is the value whose logit we try to maximize.

---

### **4. Regularization**

Both scripts use:

* **Total Variation (TV) regularization** to reduce noise
* **L2 regularization** to keep intensities reasonable
* Optional clipping to [0,1] to maintain valid pixel ranges

---

### **5. Optimization Loop**

Each iteration:

1. Forward pass
2. Extract `"dog"` logit
3. Compute loss
4. Backpropagate
5. Update image / perturbation
6. Clip to valid constraints
7. Save checkpoints

---

# 🧪 Experiment 1 — **Image Generation from Noise**

### File: `noisy_generation.py`

This script starts with **pure random noise** and gradually shapes it into an image that Qwen3-VL confidently identifies as a **dog**.

### 🔍 Purpose

* Demonstrates *gradient-based image synthesis*, similar to DeepDream or feature visualization.
* Lets us inspect what “dog-ness” looks like internally to a VLM.

### 🛠 How it Works

* Create a learnable image parameter.
* Send it through Qwen3-VL with the dog-identification prompt.
* Backpropagate the `"dog"` token logit into the pixels.
* Use TV and L2 regularization to avoid purely adversarial noise.

### ▶ Run:

```bash
python noisy_generation.py
```

### 📤 Output:

* `optimized_dog_qwen3vl.png` — an image synthesized entirely from noise to trigger the concept “dog”.

---

# 🧪 Experiment 2 — **Adversarial Attack on a Real Image**

### File: `adversarial_generation.py`

This script performs an adversarial attack on **cat.png**, finding a minimal perturbation δ such that Qwen3-VL mislabels the cat as a **dog**.

### 🔍 Purpose

* Shows the vulnerability of VL models to small, invisible perturbations.
* Demonstrates how a real image can be shifted across decision boundaries with tiny pixel changes.

### 🛠 How it Works

* Load `cat.png` as a tensor.
* Initialize δ = 0 (same shape as the image).
* δ is clamped to a small range [-ε, ε] each iteration.
* Optimize:

```
loss = -logit("dog") + TV(delta) + ||delta||²
```

* Update δ using gradient descent.
* Combine `image + delta`, clip to valid range.
* Save intermediate adversarial images in `adv_steps/`.

### ▶ Run:

```bash
python adversarial_generation.py
```

### 📤 Outputs:

* Intermediate steps in `adv_steps/*`
* Final adversarial image: `cat_to_dog_adv.png`

After optimization:

* Humans still see a cat.
* Qwen3-VL confidently outputs `"dog"`.

---

# 📈 Conceptual Overview

Both scripts demonstrate **the same fundamental mechanism**:

```
image (or image + delta)
      ↓
Qwen3-VL forward pass
      ↓
next-token logits
      ↓
extract logit("dog")
      ↓
compute loss
      ↓
backprop through model & preprocessing
      ↓
update pixels (gradient ascent)
```

The only difference:

| Script                      | Image Parameter                          | Constraint                                   |
| --------------------------- | ---------------------------------------- | -------------------------------------------- |
| `noisy_generation.py`       | The entire image is optimized            | No strict limit; regularizers keep it stable |
| `adversarial_generation.py` | Only a small δ perturbation is optimized | δ is clipped to a tiny range (ε)             |

---

# 🏁 Summary

This repository shows how to:

### ✔ Perform gradient ascent on image pixels

### ✔ Use a frozen VLM to define semantic objectives

### ✔ Extract token IDs and logits from Qwen

### ✔ Build adversarial examples in the multimodal domain

### ✔ Understand VLM behavior via optimization
