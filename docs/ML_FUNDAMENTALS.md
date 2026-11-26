# Phase 2 — ML Fundamentals for ImageGuard

> **Goal:** Understand every ML concept you'll use in this project, so you can explain each line of code in your viva. No code is written yet — just concepts.
>
> Each section follows: **Concept → Analogy → ImageGuard link → Tiny example → Exercise**

---

## 1. AI → ML → DL (The Nesting Dolls)

### Concept
These three terms are nested like Russian dolls:

- **Artificial Intelligence (AI):** Any technique that lets a computer do something that normally requires human intelligence — playing chess, recognizing faces, translating languages. Rule-based systems ("if pixel is bright, it's daytime") count as AI.
- **Machine Learning (ML):** A *subset* of AI where the computer **learns patterns from data** instead of following hand-written rules. You give it thousands of examples, and it figures out the rules itself.
- **Deep Learning (DL):** A *subset* of ML that uses **neural networks with many layers** (hence "deep"). It's especially good at unstructured data like images, audio, and text.

```
┌─────────────────────────────┐
│  AI (broadest)              │
│  ┌───────────────────────┐  │
│  │  ML (learns from data)│  │
│  │  ┌─────────────────┐  │  │
│  │  │  DL (neural nets)│  │  │
│  │  │  ← ImageGuard    │  │  │
│  │  └─────────────────┘  │  │
│  └───────────────────────┘  │
└─────────────────────────────┘
```

### Analogy
Think of cooking:
- **AI** = any way to make food (microwave instructions, grandma's recipe book, a chef's intuition)
- **ML** = a chef who tastes 1,000 dishes and *learns* what makes food taste good, without reading a recipe
- **DL** = that chef using an extremely complex palate (many layers of taste buds) that can detect subtle flavor combinations humans describe as "I don't know, it just tastes off"

### ImageGuard Link
ImageGuard uses **Deep Learning** — specifically a convolutional neural network (CNN) — to look at an image and learn patterns that distinguish real photos from AI-generated ones. We're not writing rules like "if the eyes are blurry, it's fake." The model learns those patterns itself from thousands of examples.

### Tiny Example
Spam filter:
- **Rule-based AI:** `if "FREE MONEY" in email → spam` (you wrote the rule)
- **ML:** You feed 10,000 emails labeled spam/not-spam. The model discovers that emails with "FREE," "WINNER," and "CLICK HERE" together are usually spam — you never told it that rule.
- **DL:** Instead of hand-picking which words to look at, a deep neural network reads the raw email text and figures out *which* word patterns matter, all by itself.

### Exercise 1
> In one sentence, explain why ImageGuard uses DL (not traditional rule-based AI) to detect fake images. Think about what rules you'd have to write manually — could you list them all?

---

## 2. Supervised Learning

### Concept
There are three main types of ML:
- **Supervised learning:** You give the model inputs AND the correct answers (labels). It learns to map inputs → labels. *"Here's a photo. It's FAKE. Here's another. It's REAL. Now learn."*
- **Unsupervised learning:** Only inputs, no labels. The model finds structure on its own (grouping similar things).
- **Reinforcement learning:** The model takes actions in an environment and gets rewards/penalties (like training a dog).

ImageGuard uses **supervised learning** because we have a labeled dataset: each image is tagged as either REAL or FAKE.

### Analogy
Supervised learning is like studying with an answer key:
- A teacher gives you 100 math problems **with solutions** (labeled data).
- You study the patterns: "when I see this type of problem, the answer follows this pattern."
- Then the teacher gives you a **new** problem without the answer (inference) — and you use what you learned to solve it.

Unsupervised would be: here are 100 problems, no answers, just sort them into groups that seem similar.

### ImageGuard Link
Our dataset (CIFAKE) has thousands of images, each labeled REAL or FAKE. We train the model in supervised fashion: it sees an image + the correct label, adjusts itself to get better at guessing, and repeats thousands of times. After training, when a user uploads a **new** image (no label), the model predicts REAL or FAKE based on what it learned.

### Tiny Example
Teaching a child to recognize cats vs. dogs:
1. Show 100 photos: "cat," "dog," "cat," "dog"... (labeled data)
2. The child notices: pointy ears + whiskers = cat; floppy ears + snout = dog
3. Show a **new** photo the child has never seen: "What is it?"
4. Child says "cat!" — that's inference using supervised learning

### Exercise 2
> Our model has two classes: REAL and FAKE. Is this a **classification** or **regression** problem? (Hint: classification = choosing a category; regression = predicting a number like house price.) Explain why.

---

## 3. Image Classification

### Concept
**Image classification** is a specific task: given an image, assign it to one of a fixed set of categories.

- **Binary classification:** 2 categories (cat vs. dog, real vs. fake)
- **Multi-class classification:** 3+ categories (cat vs. dog vs. bird vs. fish)

ImageGuard is a **binary image classifier** at its core (REAL vs. FAKE). The UNCERTAIN label comes from our threshold logic, not from the model itself.

### Analogy
Image classification is like a bouncer at a club looking at IDs:
- The bouncer has seen thousands of real and fake IDs (training).
- A new person shows an ID (input image).
- The bouncer says "real" or "fake" (classification).
- If the bouncer is unsure, they might say "let me check with my manager" (UNCERTAIN — our threshold logic).

### ImageGuard Link
When a user uploads an image:
1. The image goes through preprocessing (resize, normalize)
2. The CNN processes it and outputs a single number: 0.0 (definitely REAL) to 1.0 (definitely FAKE)
3. We apply our thresholds to that number to get REAL / UNCERTAIN / FAKE

### Tiny Example
```
Input: 🖼️ photo.jpg
Model thinks: 0.92 (very high — it looks fake)
Output: FAKE (confidence: 92%)

Input: 🖼️ landscape.jpg
Model thinks: 0.08 (very low — it looks real)
Output: REAL (confidence: 92%)    ← note: confidence = distance from 0.5

Input: 🖼️ tricky.jpg
Model thinks: 0.45 (not sure either way)
Output: UNCERTAIN (confidence: 55%)
```

### Exercise 3
> If the model outputs 0.73 and our UNCERTAIN range is 0.3–0.7, what label would we assign? What if the output is 0.65?

---

## 4. Neural Networks

### Concept
A neural network is a mathematical function inspired (loosely) by how brain neurons work. It's made of:

- **Neurons (nodes):** Each holds a number. It receives inputs, multiplies each by a **weight**, adds them up, adds a **bias**, then passes the result through an **activation function**.
- **Layers:** Neurons are arranged in layers:
  - **Input layer:** receives the raw data (pixel values)
  - **Hidden layers:** intermediate computations (the "thinking")
  - **Output layer:** produces the final answer
- **Weights & biases:** These are the numbers the network **learns** during training. They start random and get adjusted to reduce errors.
- **Activation function:** A mathematical function that introduces non-linearity (without it, stacking layers would be pointless — it would just be a complicated linear equation).

```
Input Layer      Hidden Layer      Output Layer
  (pixels)       (learned)         (prediction)

   x₁ ──────┐
             ├──→ h₁ ──┐
   x₂ ──────┤          ├──→ y (0.0 to 1.0)
             ├──→ h₂ ──┘
   x₃ ──────┘

Each arrow has a weight (w).
Each neuron has a bias (b).
Neuron computes: activation(w₁·x₁ + w₂·x₂ + w₃·x₃ + b)
```

### Analogy
Think of a neural network like a panel of judges scoring a dish:
- **Input:** ingredients and presentation (raw data = pixel values)
- **Each judge (neuron):** looks at different aspects — one focuses on taste, another on appearance, another on texture
- **Weights:** how much each judge's opinion matters
- **Activation function:** each judge gives a "yes/no excited about it" reaction, not just a raw number (non-linearity)
- **Final score:** the judges' combined scores produce a verdict (the prediction)

During training, a coach (the optimizer) says "you scored that dish wrong — it was actually good" and the judges adjust their criteria (weights update).

### ImageGuard Link
Our MobileNetV2 is a neural network with ~88 layers. The input is 224×224×3 = 150,528 pixel values. These flow through millions of learned weights, and the output is a single number: probability that the image is FAKE.

### Tiny Example
Simplest possible neuron (1 input, 1 output):
```
Input: x = 3
Weight: w = 0.5
Bias: b = -1
Before activation: 0.5 × 3 + (-1) = 0.5
Activation (ReLU): max(0, 0.5) = 0.5
Output: 0.5
```
During training, if the correct answer was 1.0, the network adjusts w and b to get closer next time.

### Exercise 4
> A neuron has inputs [2, 3], weights [0.4, 0.6], and bias = -0.5. Compute the value BEFORE activation. Then apply ReLU (which means: if the result is negative, output 0; otherwise, output the result as-is). What's the final output?

---

## 5. Convolutional Neural Networks (CNNs)

### Concept
Regular neural networks treat each input independently. For images, this is wasteful — a pixel's meaning depends on its **neighbors** (edges, textures, shapes).

A **CNN** uses special layers designed for spatial data:

- **Convolutional layer:** Slides a small **filter** (e.g., 3×3 grid of weights) across the image. At each position, it multiplies the filter by the overlapping pixels and sums the result. This detects a **feature** (like an edge or texture). Many filters = many features detected.
- **Pooling layer:** Shrinks the image (e.g., takes the max value in each 2×2 block). This reduces computation and makes detection more robust to small shifts.
- **Fully connected layer:** After convolution/pooling layers extract features, a regular neural network layer combines them for the final classification.

**Key insight:** Early layers detect **simple** patterns (edges, colors). Deeper layers combine those into **complex** patterns (eyes, faces, objects). This hierarchy is what makes CNNs so powerful for images.

```
Image → [Conv → ReLU → Pool] → [Conv → ReLU → Pool] → ... → Flatten → Dense → Output
         detects edges           detects shapes              combines    classifies
         and textures            and patterns                everything
```

### Analogy
Imagine you're looking for Waldo in a Where's Waldo book:
- **Layer 1 (edges):** You first notice red-and-white striped patterns.
- **Layer 2 (parts):** You notice those stripes form a shirt and a hat.
- **Layer 3 (objects):** You recognize the shirt + hat + glasses = a person.
- **Layer 4 (identity):** That person is Waldo!

Each "layer" builds on what the previous one found. A CNN does exactly this — automatically, through learned filters.

### ImageGuard Link
MobileNetV2 is a CNN. Its early layers detect low-level patterns (smooth gradients, unnatural edges, repeating textures that AI generators often produce). Its deeper layers combine those into high-level concepts ("this area has the typical smooth look of AI-generated skin" or "these textures are realistic noise from a camera sensor").

We don't have to tell it WHAT to look for — the convolutional filters are the **weights** that get learned during training.

### Tiny Example
A 3×3 edge-detection filter:
```
Image patch:          Filter:              Convolution result:
[10, 10, 10]         [-1, 0, 1]           (-1×10 + 0×10 + 1×80) +
[10, 10, 80]    ×    [-1, 0, 1]     =     (-1×10 + 0×10 + 1×80) +
[10, 10, 80]         [-1, 0, 1]           (-1×10 + 0×10 + 1×80)
                                         = 70 + 70 + 70 = 210

High value = strong edge detected here (brightness jump from 10 to 80)!
```

### Exercise 5
> Why can't we just flatten an image into a 1D list of pixels and feed it to a regular neural network? Give two reasons (think about neighboring pixels and the number of parameters).

---

## 6. Transfer Learning

### Concept
Training a CNN from scratch requires:
- Millions of labeled images
- Days of GPU time
- Risk of poor results with limited data

**Transfer learning** means: take a model that someone else already trained on a **huge** dataset (like ImageNet — 14 million images, 1,000 categories), and **reuse** its learned features for your own task.

The process:
1. **Take a pre-trained model** (e.g., MobileNetV2 trained on ImageNet)
2. **Freeze the base layers** — keep their learned weights as-is (edges, textures, shapes — these are universal)
3. **Remove the original head** (the part that classifies into 1,000 ImageNet categories)
4. **Add your own head** (a few new layers that classify into YOUR categories: REAL vs. FAKE)
5. **Train only the new head** on your dataset

```
Pre-trained MobileNetV2 (ImageNet):
[Frozen conv layers: edge→texture→shape→object] → [1000-class head] ← REMOVED

Our ImageGuard version:
[Frozen conv layers: edge→texture→shape→object] → [Our head: Dense→Dropout→Sigmoid] ← NEW
                                                    ↑ Only this part trains
```

### Analogy
Transfer learning is like hiring an experienced photographer to become a food inspector:
- The photographer already knows how to analyze images — lighting, composition, texture, color (pre-trained knowledge).
- You don't re-teach them how eyes work. You just teach them: "here's what mold looks like, here's what fresh looks like" (fine-tuning the head).
- They apply their existing visual expertise to your new task.

### ImageGuard Link
We use MobileNetV2 pre-trained on ImageNet. It already knows how to detect edges, textures, patterns, and objects. We freeze those layers and add a small classification head that learns: "which of these visual patterns indicate AI-generated vs. real images?"

This is why we can train with only ~100K images (CIFAKE) instead of millions, and get decent results in minutes on a free GPU.

### Tiny Example
Without transfer learning: Train a network from scratch on 60,000 real/fake images → accuracy maybe 70% after hours of training.

With transfer learning: Take MobileNetV2's visual features, add 2 new layers, train for 10 minutes → accuracy maybe 90%+. The frozen layers already understand images; you're just teaching the last layers what "fake" looks like.

### Exercise 6
> Why do we freeze the base layers instead of training the entire network? What could go wrong if we trained all layers from the start with our relatively small dataset? (Hint: the base has ~2.2 million parameters learned from 14 million images.)

---

## 7. MobileNetV2

### Concept
MobileNetV2 is a specific CNN architecture designed by Google for **mobile and edge devices**. Key features:

- **Lightweight:** ~3.4 million parameters, ~14 MB model file (vs. ResNet-152: 60M params, 230 MB)
- **Fast inference:** Designed for phones — fast enough for our CPU-only server
- **Depthwise separable convolutions:** A clever trick that does the same work as a regular convolution but with far fewer calculations (factorizes the operation into two smaller steps)
- **Inverted residuals:** Layers expand → compute → compress, with skip connections that help gradients flow during training
- **Still accurate:** Competitive with much larger models on ImageNet

**Why MobileNetV2 for ImageGuard:**
1. Fast inference on CPU (~1-3 seconds per image)
2. Small model file (fine for git, fine for deployment)
3. Well-documented and battle-tested
4. Perfect for a student project — easy to explain in viva

### Analogy
If neural networks were cars:
- **ResNet-152:** A big SUV — powerful, can carry a lot, but heavy and uses a lot of fuel
- **MobileNetV2:** A smart compact car — gets you to the same destination nearly as fast, but uses a fraction of the fuel and fits in a small parking spot

For our use case (single image inference on a CPU server), we don't need the SUV.

### ImageGuard Link
Our model architecture:
```
MobileNetV2 base (pre-trained on ImageNet, frozen)
  ↓
GlobalAveragePooling2D — squashes spatial dimensions into a single vector
  ↓
Dropout(0.5) — randomly drops 50% of neurons during training (prevents overfitting)
  ↓
Dense(1, sigmoid) — single output neuron, outputs probability 0.0–1.0
```

Input shape: 224 × 224 × 3 (RGB image resized to 224px square)

### Exercise 7
> Our model head has three layers: GlobalAveragePooling2D → Dropout(0.5) → Dense(1, sigmoid). In your own words, explain what each layer does and why it's there. (Don't worry about math — explain the purpose.)

---

## 8. Train / Validation / Test Splits

### Concept
You NEVER evaluate a model on data it trained on — that's like grading a student using the exact questions from a practice test. You need to know if it can handle **new, unseen** data.

Data is split into three sets:

| Set         | Purpose                                    | Used when?        | Model sees labels? |
|-------------|--------------------------------------------|--------------------|-------------------|
| **Train**   | The model learns from this                 | During training    | Yes               |
| **Validation** | Tune hyperparameters, check for overfitting | During training (each epoch) | Evaluated, but NOT used to update weights |
| **Test**    | Final, honest evaluation                   | ONCE, after training is done | Never seen during training |

```
Full Dataset (100%)
├── Train (64%)     → model learns from this
├── Validation (16%) → we watch this to know when to stop
└── Test (20%)       → untouched until final evaluation
```

### Analogy
Preparing for an exam:
- **Training set** = textbook problems with solutions (you study these)
- **Validation set** = practice exams (you check your progress, adjust your study strategy, but it's not the real exam)
- **Test set** = the final exam (you see it only once, and your score on it is your true ability)

If you studied the final exam questions in advance, your score wouldn't reflect your real understanding. Same with ML — evaluating on training data gives a falsely high accuracy.

### ImageGuard Link
CIFAKE has an official train/test split. We will:
1. Use the official **test set** as our untouched test set
2. Carve **20% of the training set** as validation (with `seed=42` for reproducibility)
3. Train on the remaining 80% of the training set

We also test on an **independent dataset** (not from CIFAKE) to check if the model generalizes.

### Exercise 8
> Why is it important that the validation set is NOT used to update the model's weights, even though the model sees it every epoch? What would happen if we trained on it too?

---

## 9. Preprocessing

### Concept
Raw images come in all shapes and sizes. A neural network needs consistent, numerical input. **Preprocessing** transforms raw images into the format the model expects.

For MobileNetV2, preprocessing means:
1. **Resize** to 224 × 224 pixels (the input shape MobileNetV2 was designed for)
2. **Convert to RGB** (some images might be grayscale or RGBA)
3. **Scale pixel values** using `tf.keras.applications.mobilenet_v2.preprocess_input()` — this rescales pixels from [0, 255] to [-1.0, +1.0] (the range MobileNetV2 was trained on)

```
Raw image:                     After preprocessing:
- 4000×3000 pixels             - 224×224 pixels
- Pixel values: 0–255          - Pixel values: -1.0 to +1.0
- Might be RGBA or grayscale   - Always RGB (3 channels)
```

### Analogy
Preprocessing is like standardizing recipe measurements:
- One recipe says "2 cups flour" (American)
- Another says "250g flour" (metric)
- Before you can follow both, you convert everything to the same unit

Similarly, the model only "speaks" one format: 224×224 RGB images with pixels in [-1, 1]. We convert every image to that format before feeding it in.

### ImageGuard Link
**Critical rule:** Preprocessing in inference MUST exactly match preprocessing in training. If you train with pixels scaled to [-1, 1] but infer with pixels in [0, 255], the model sees completely different numbers and gives garbage results. This is one of the most common bugs in ML projects.

We enforce this by using the **exact same function** (`preprocess_input`) in both the training script and the inference module.

### Exercise 9
> CIFAKE images are 32×32 pixels, but MobileNetV2 expects 224×224. What happens when we resize a tiny 32×32 image to 224×224? Is information created or lost? How might this affect model performance on real-world high-resolution images?

---

## 10. Data Augmentation

### Concept
**Data augmentation** = creating modified versions of your training images to artificially increase dataset size and variety. This helps the model learn features that are **invariant** to these transformations.

Common augmentations:
- **Horizontal flip:** Mirror the image left-right
- **Rotation:** Tilt by a few degrees (±15°)
- **Zoom:** Slight zoom in/out (±10%)
- **Brightness:** Make slightly brighter/darker (±20%)

**Critical rules:**
1. **Augment ONLY the training set** — validation and test sets must be pristine (you evaluate on realistic data, not warped data)
2. **Augmentation happens on-the-fly** during training (a different random augmentation each epoch), so the model never sees the exact same image twice

```
Original image:  [🖼️]
                   ↓ augmentation
Epoch 1 sees:    [🖼️ flipped + rotated 5°]
Epoch 2 sees:    [🖼️ zoomed + darker]
Epoch 3 sees:    [🖼️ rotated -10° + brighter]
```

### Analogy
Teaching a child to recognize cats:
- If you only show cats facing right, the child might not recognize a cat facing left.
- By flipping, rotating, and changing lighting in the photos, the child learns "a cat is a cat regardless of orientation or lighting."
- But when you TEST the child, you show normal, unmodified photos — that's the fair test.

### ImageGuard Link
Our augmentations: horizontal flip, ±15° rotation, ±10% zoom, ±20% brightness. We do NOT use vertical flip (upside-down photos aren't realistic uploads) or extreme distortions (we want the model to learn subtle fake-vs-real differences, not to tolerate heavy distortion).

### Exercise 10
> Why do we NOT augment the validation or test sets? Give a concrete example: if you randomly flipped all test images, how would that affect your reported accuracy?

---

## 11. Epochs, Batches, and Learning Rate

### Concept

**Epoch:** One complete pass through the entire training dataset. If you have 50,000 training images and train for 10 epochs, the model sees each image ~10 times (with different augmentations each time).

**Batch (mini-batch):** You don't feed all 50,000 images at once — you feed them in small groups (e.g., 32 images at a time). After each batch, the model updates its weights. One epoch = many batches.

```
50,000 images, batch size 32:
Epoch 1: batch 1 (images 1-32) → update weights
         batch 2 (images 33-64) → update weights
         ...
         batch 1,563 (last images) → update weights
         → End of Epoch 1. Check validation accuracy.
Epoch 2: shuffle images, repeat with new augmentations...
```

**Learning rate (LR):** How big a step the model takes when updating weights. Think of it as the "speed dial."

- **Too high (LR = 0.1):** The model jumps around wildly and might never settle on a good solution (overshooting).
- **Too low (LR = 0.00001):** The model crawls toward the solution — training takes forever and might get stuck.
- **Just right (LR = 0.001):** The model converges steadily. This is our starting value.

```
Loss landscape (imagine a hilly terrain — lower = better):

   ___      ___
  /   \    /   \
 /     \  /     \___
/       \/          \___  ← goal: reach the lowest valley
         ^
      You are here

High LR:  🏃 jumps over the valley entirely
Low LR:   🐌 creeps toward valley but takes 100 epochs
Good LR:  🚶 walks steadily downhill in reasonable time
```

### Analogy
Imagine tuning a guitar:
- **Epoch** = playing through the whole song once and comparing to the original
- **Batch** = tuning one string at a time, not all 6 at once
- **Learning rate** = how much you turn the tuning peg each time
  - Turn too much → overshoot, the string goes sharp
  - Turn too little → takes forever to get in tune
  - Just right → a few careful turns and it's perfect

### ImageGuard Link
We'll use: batch size = 32, initial LR = 0.001 (Adam optimizer), and we don't pick a fixed number of epochs — we use **early stopping** (see next section on overfitting) which automatically stops when the model stops improving.

### Exercise 11
> You have 48,000 training images and a batch size of 32. How many batches are in one epoch? If you train for 5 epochs, how many weight updates does the model make in total?

---

## 12. Overfitting

### Concept
**Overfitting** = the model memorizes the training data instead of learning general patterns. It performs great on training data but poorly on new, unseen data.

Signs of overfitting:
- Training accuracy goes up, but **validation accuracy stops improving or drops**
- Training loss goes down, but **validation loss stops decreasing or increases**

```
                    Overfitting starts here
                            ↓
Accuracy     ┌─────────────────────────────
  100% ──────┤ Training acc:  ────────────── (keeps rising)
             │ Validation acc: ──────╮
             │                       └───── (plateaus or drops!)
             └──────────────────────────────
                    Epoch →
```

**How we prevent overfitting:**

1. **Dropout (0.5):** During training, randomly "turn off" 50% of neurons in each forward pass. This prevents neurons from co-adapting (relying too heavily on specific other neurons). At inference time, all neurons are active.

2. **Early stopping:** Monitor validation loss. If it doesn't improve for N epochs (patience), stop training. No point training longer — you're just memorizing.

3. **Data augmentation:** More diverse training examples reduce memorization.

4. **Transfer learning:** Pre-trained weights already generalize well. Training fewer parameters means less opportunity to overfit.

### Analogy
Overfitting is like a student who memorizes practice questions word-for-word instead of understanding the concepts:
- Practice test: "What is 2+3?" → Student memorizes: "The answer is 5"
- Real exam: "What is 3+4?" → Student: "I don't know, that wasn't in the practice test!"

The student "learned" the specific examples, not the underlying math. Similarly, an overfit model memorizes pixel patterns in training images instead of learning general features of real vs. fake.

### ImageGuard Link
Our defenses:
- **Dropout(0.5)** in the classification head
- **EarlyStopping(patience=5, monitor='val_loss')** — stops if validation loss doesn't improve for 5 epochs
- **ModelCheckpoint** — saves the best model (lowest val_loss), not the last one
- **Data augmentation** on training set
- **Frozen base** — only ~1,000 parameters train (the head), so there's little room to overfit

### Exercise 12
> You train for 20 epochs. At epoch 8, validation accuracy peaks at 91%. By epoch 20, training accuracy is 99% but validation accuracy dropped to 85%. Is this overfitting? What tool would have prevented the wasted epochs 9–20?

---

## 13. Accuracy, Precision, Recall, F1

### Concept
**Accuracy** alone is not enough. Imagine a dataset with 95% real images and 5% fake. A model that ALWAYS says "REAL" gets 95% accuracy — but it's useless at detecting fakes!

We need four metrics:

**For the FAKE class (what we care most about):**

| | Predicted FAKE | Predicted REAL |
|---|---|---|
| **Actually FAKE** | ✅ True Positive (TP) | ❌ False Negative (FN) — missed a fake |
| **Actually REAL** | ❌ False Positive (FP) — false alarm | ✅ True Negative (TN) |

- **Accuracy** = (TP + TN) / total — overall correctness
- **Precision** = TP / (TP + FP) — "of all images I called FAKE, how many were actually fake?" (reliability of FAKE predictions)
- **Recall** = TP / (TP + FN) — "of all actually fake images, how many did I catch?" (completeness of detection)
- **F1 Score** = 2 × (Precision × Recall) / (Precision + Recall) — harmonic mean, balances precision and recall

### Analogy
Imagine a smoke detector:
- **High precision, low recall:** It beeps only when there's definitely a fire — but sometimes it misses real fires (dangerous!).
- **High recall, low precision:** It catches every fire — but it also beeps when you toast bread (annoying false alarms).
- **F1 score:** Balances both — beeps for real fires, stays quiet for toast.

### ImageGuard Link
For ImageGuard, consider the costs:
- **False Positive** (calling a REAL image FAKE): Annoying to the user, but relatively harmless
- **False Negative** (calling a FAKE image REAL): Dangerous — user trusts a fake image

This means **recall** matters a lot (we want to catch as many fakes as possible), but precision still matters (too many false alarms erode trust). We'll report all four metrics honestly.

### Tiny Example
Model tested on 100 images (50 real, 50 fake):

```
                    Predicted FAKE    Predicted REAL
Actually FAKE           45 (TP)           5 (FN)
Actually REAL            3 (FP)          47 (TN)

Accuracy  = (45+47)/100 = 92%
Precision = 45/(45+3)   = 93.75%  → "93.75% of FAKE predictions were correct"
Recall    = 45/(45+5)   = 90%     → "caught 90% of all fakes"
F1        = 2×(0.9375×0.90)/(0.9375+0.90) = 91.84%
```

### Exercise 13
> From the example above: 5 fake images were predicted as REAL (False Negatives). In the context of ImageGuard, what's the real-world consequence of these 5 errors? Is this worse or better than the 3 False Positives? Why?

---

## 14. Confusion Matrix

### Concept
A **confusion matrix** is a table that shows ALL the prediction outcomes at a glance. For binary classification, it's a 2×2 grid (you already saw it above). The name comes from the fact that it shows where the model gets **confused** between classes.

```
                     Predicted
                  REAL      FAKE
Actual  REAL   [ TN=47     FP=3  ]
        FAKE   [ FN=5      TP=45 ]
```

You read it as:
- **Diagonal (TN, TP):** Correct predictions ✅
- **Off-diagonal (FP, FN):** Errors ❌

A perfect model has zeros off the diagonal. In practice, we look at the off-diagonal to understand WHERE the model fails.

### Analogy
A confusion matrix is like a grade report that shows not just your overall score, but which specific types of questions you got wrong:
- "You aced algebra (TN+TP) but confused multiplication with division in 5 questions (FN) and division with multiplication in 3 questions (FP)."

### ImageGuard Link
After training, we'll generate confusion matrices for:
1. The CIFAKE test set (official evaluation)
2. The independent test set (generalization check)

We'll use `sklearn.metrics.confusion_matrix()` and visualize with `matplotlib` or `seaborn`. The confusion matrix directly shows how many fake images we missed (FN) and how many real images we falsely flagged (FP).

### Exercise 14
> Look at this confusion matrix and compute accuracy, precision, and recall for the FAKE class:
> ```
>                Predicted REAL    Predicted FAKE
> Actually REAL       80               20
> Actually FAKE       10               90
> ```

---

## 15. Inference

### Concept
**Inference** (also called prediction) is using a trained model to make predictions on **new, unseen data**. Training is the learning phase; inference is the using phase.

```
Training (expensive, one-time):       Inference (cheap, repeated):
─────────────────────────────         ───────────────────────────
50,000 images + labels                1 new image (no label)
     ↓                                    ↓
Model adjusts weights                Model uses frozen weights
(hours on GPU)                        (1-3 seconds on CPU)
     ↓                                    ↓
Saved .keras file                     Prediction: REAL/FAKE/UNCERTAIN
```

Key differences:
- **Training:** Weights change. Dropout is active. Augmentation happens. Gradients are computed.
- **Inference:** Weights are frozen. Dropout is off. No augmentation. No gradients (faster).

### Analogy
Training is studying for the exam (time-consuming, effortful). Inference is taking the exam (quick, applying what you learned). You study once; you can take many exams.

### ImageGuard Link
Our inference pipeline:
1. Load model once at Flask startup (not per request — that would be slow)
2. User uploads image → open with Pillow
3. Fix EXIF orientation (cameras sometimes store rotation in metadata)
4. Convert to RGB
5. Resize to 224×224
6. Apply `preprocess_input()` (pixels → [-1, 1])
7. `model.predict(image_array)` → sigmoid output (e.g., 0.87)
8. Apply thresholds → "FAKE" with 87% confidence
9. Return result to user

If the model file is missing, we return HTTP 503 (Service Unavailable) — **never** a random or mocked prediction.

### Exercise 15
> Why do we load the model once at startup instead of loading it on every prediction request? What would happen to response times if we loaded it per-request? (Hint: the .keras file is ~14 MB and TensorFlow initialization takes several seconds.)

---

## Summary Table

| # | Concept | One-liner for your viva |
|---|---------|------------------------|
| 1 | AI/ML/DL | DL is a subset of ML (which is a subset of AI) that uses multi-layer neural networks |
| 2 | Supervised | Model learns from labeled data (input + correct answer) |
| 3 | Image Classification | Assign an image to a category (binary: REAL vs FAKE) |
| 4 | Neural Networks | Layers of neurons with learnable weights, biases, and activation functions |
| 5 | CNNs | Use convolutional filters to detect spatial patterns in images |
| 6 | Transfer Learning | Reuse a model pre-trained on a large dataset, train only the new head |
| 7 | MobileNetV2 | Lightweight CNN by Google, fast inference, ~14 MB, perfect for CPU |
| 8 | Train/Val/Test | Train to learn, validation to tune, test to honestly evaluate |
| 9 | Preprocessing | Resize, RGB, normalize to match training format — MUST match in inference |
| 10 | Augmentation | Randomly modify training images to prevent memorization (train only) |
| 11 | Epochs/Batches/LR | Epoch=full pass, batch=subset, LR=step size for weight updates |
| 12 | Overfitting | Model memorizes training data; prevent with dropout, early stopping, augmentation |
| 13 | Acc/Prec/Rec/F1 | Accuracy=overall, precision=reliability, recall=completeness, F1=balance |
| 14 | Confusion Matrix | 2×2 table showing TP/TN/FP/FN — reveals WHERE the model fails |
| 15 | Inference | Using the trained model to predict on new data (fast, weights frozen) |

---

> **Next:** Once you confirm understanding (answer the exercises, ask questions), we move to **Phase 3: Dataset** — downloading CIFAKE, inspecting it, and preparing splits.
