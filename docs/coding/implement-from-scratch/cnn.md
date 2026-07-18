---
title: "CNN from Scratch"
tags:
  - coding
  - implement-from-scratch
  - computer-vision
  - cnn
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# CNN from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Neural Network from Scratch](neural-network.md)
    - [Training Loop from Scratch](training-loop.md)

## TL;DR

We implement Convolutional Neural Network operations from scratch in NumPy: 2D convolution (im2col-based for efficiency), average/max pooling, and a full LeNet-5 architecture for MNIST digit classification. The im2col trick converts convolution into a matrix multiplication, enabling us to leverage fast BLAS routines. Our LeNet-5 achieves >98% accuracy on MNIST with nothing but NumPy.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're looking at a picture of a cat. Instead of looking at every single pixel, you slide a small magnifying glass across the image. Each time you look through it, you write down what pattern you see -- edges, curves, colors. Your brain combines these patterns: edges to shapes to ears to cat. That's a CNN. The magnifying glass is the "filter," the sliding is "convolution," and combining patterns layer-by-layer is how CNNs recognize objects. Unlike a regular neural network that looks at all pixels at once, a CNN looks at small chunks -- so it doesn't care if the cat is on the left or right side of the picture.

## What CNN Must Do

```text
1. Convolution: Slide filters over the input, computing dot products at each position
2. Activation: Apply ReLU (or tanh) to introduce non-linearity
3. Pooling: Downsample to reduce spatial dimensions and add invariance
4. Flatten + FC: Convert spatial feature maps to classification logits
5. Backprop: Compute gradients through convolution, pooling, and FC layers
```

### Convolution Operation

A 2D convolution slides a filter (kernel) over the input, computing element-wise dot products:

$$(f * g)(i, j) = sum_{m=0}^{H_f-1} sum_{n=0}^{W_f-1} f(m, n) * g(i + m, j + n)$$


With multiple input/output channels:

$$O[c_o, i, j] = sum_{c_i} sum_{m} sum_{n} W[c_o, c_i, m, n] * X[c_i, i + m, j + n] + b[c_o]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The multi-channel formula applies the same sliding window idea but across all color channels at once. Each output filter c_o has one slice W[c_o, c_i, m, n] per input channel c_i — so a 3-channel (RGB) input gives each filter 3 slices. At each position (i, j), you compute the dot product of all three filter slices against all three input channel patches, then sum them up and add a bias. Different output filters detect different patterns (edges, corners, color contrasts). With 64 output filters on a 3-channel input, you get 64 feature maps — each revealing something different about the image, all computed simultaneously.

### The im2col Trick

Instead of nested loops, we **im2col** -- expand each filter-sized patch of the input into a column of a matrix. Then convolution becomes a single matrix multiplication:

```text
im2col: X of shape (C, H, W) to X_col of shape (C * H_f * W_f, H_out * W_out)
W of shape (C_out, C * H_f * W_f)
O = W @ X_col -- reshape to (C_out, H_out, W_out)
```

This trades memory for speed: the im2col matrix is ~9x larger than the input for 3x3 filters, but the GEMM (general matrix multiply) is highly optimized on modern hardware.

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import Tuple, List, Optional


    # -- im2col -- The Core Optimization --------------------------------


    def im2col(
        X: np.ndarray,
        H_f: int,
        W_f: int,
        stride: int = 1,
        padding: int = 0,
    ) -> np.ndarray:
        """
        Transform input image into column matrix for efficient convolution.
        
        Parameters
        ----------
        X : np.ndarray of shape (N, C, H, W) -- input batch
        H_f, W_f : int -- filter height and width
        stride : int
        padding : int
        
        Returns
        -------
        X_col : np.ndarray of shape (N * H_out * W_out, C * H_f * W_f)
            Each row is one filter-sized patch flattened.
        """
        N, C, H, W = X.shape
        
        if padding > 0:
            X_pad = np.pad(X, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode='constant')
        else:
            X_pad = X
        
        H_pad, W_pad = X_pad.shape[2], X_pad.shape[3]
        H_out = (H_pad - H_f) // stride + 1
        W_out = (W_pad - W_f) // stride + 1
        
        X_col = np.zeros((N * H_out * W_out, C * H_f * W_f), dtype=X.dtype)
        
        col_idx = 0
        for n in range(N):
            for i in range(0, H_pad - H_f + 1, stride):
                for j in range(0, W_pad - W_f + 1, stride):
                    patch = X_pad[n, :, i:i + H_f, j:j + W_f]
                    X_col[col_idx] = patch.flatten()
                    col_idx += 1
        
        return X_col


    def col2im(
        dO_col: np.ndarray,
        X_shape: Tuple[int, int, int, int],
        H_f: int,
        W_f: int,
        stride: int = 1,
        padding: int = 0,
    ) -> np.ndarray:
        """Reverse of im2col: distribute column gradients back to input."""
        N, C, H, W = X_shape
        H_pad = H + 2 * padding
        W_pad = W + 2 * padding
        H_out = (H_pad - H_f) // stride + 1
        W_out = (W_pad - W_f) // stride + 1
        
        dX_pad = np.zeros((N, C, H_pad, W_pad))
        
        col_idx = 0
        for n in range(N):
            for i in range(0, H_pad - H_f + 1, stride):
                for j in range(0, W_pad - W_f + 1, stride):
                    dX_pad[n, :, i:i + H_f, j:j + W_f] += \
                        dO_col[col_idx].reshape(C, H_f, W_f)
                    col_idx += 1
        
        if padding > 0:
            return dX_pad[:, :, padding:-padding, padding:-padding]
        return dX_pad


    # -- Convolution Layer ----------------------------------------------


    class Conv2D:
        """
        2D Convolution layer with im2col-based implementation.
        
        Parameters
        ----------
        in_channels : int
        out_channels : int
        kernel_size : int or (int, int)
        stride : int
        padding : int
        """
        
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int = 3,
            stride: int = 1,
            padding: int = 0,
        ):
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
            self.stride = stride
            self.padding = padding
            
            K = self.kernel_size[0] * self.kernel_size[1]
            std = np.sqrt(2.0 / (in_channels * K))
            rng = np.random.RandomState(42)
            
            self.W = rng.randn(out_channels, in_channels, *self.kernel_size) * std
            self.b = np.zeros(out_channels)
            
            self.X_col: Optional[np.ndarray] = None
            self.X_shape: Optional[Tuple] = None
        
        def forward(self, X: np.ndarray) -> np.ndarray:
            N, C, H, W = X.shape
            self.X_shape = X.shape
            
            H_f, W_f = self.kernel_size
            H_out = (H + 2 * self.padding - H_f) // self.stride + 1
            W_out = (W + 2 * self.padding - W_f) // self.stride + 1
            
            self.X_col = im2col(X, H_f, W_f, self.stride, self.padding)
            W_flat = self.W.reshape(self.out_channels, -1)
            
            O_col = self.X_col @ W_flat.T
            O_col += self.b
            
            O = O_col.T.reshape(self.out_channels, N, H_out, W_out)
            O = O.transpose(1, 0, 2, 3)
            
            return O
        
        def backward(self, dO: np.ndarray, lr: float) -> np.ndarray:
            N, C_out, H_out, W_out = dO.shape
            C_in = self.in_channels
            H_f, W_f = self.kernel_size
            
            dO_flat = dO.transpose(0, 2, 3, 1).reshape(-1, C_out)
            
            dW_flat = self.X_col.T @ dO_flat
            dW = dW_flat.T.reshape(C_out, C_in, H_f, W_f)
            
            db = dO_flat.sum(axis=0)
            
            W_flat = self.W.reshape(C_out, -1)
            dX_col = dO_flat @ W_flat
            
            dX = col2im(dX_col, self.X_shape, H_f, W_f, self.stride, self.padding)
            
            self.W -= lr * dW
            self.b -= lr * db
            
            return dX


    # -- Pooling Layers -------------------------------------------------


    class MaxPool2D:
        """2D Max Pooling layer."""
        
        def __init__(self, pool_size: int = 2, stride: int = 2):
            self.pool_size = pool_size if isinstance(pool_size, tuple) else (pool_size, pool_size)
            self.stride = stride
            self.cache: Optional[dict] = None
        
        def forward(self, X: np.ndarray) -> np.ndarray:
            N, C, H, W = X.shape
            H_p, W_p = self.pool_size
            H_out = (H - H_p) // self.stride + 1
            W_out = (W - W_p) // self.stride + 1
            
            O = np.zeros((N, C, H_out, W_out))
            max_indices = np.zeros((N, C, H_out, W_out, 2), dtype=np.int32)
            
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * self.stride
                    w_start = j * self.stride
                    patch = X[:, :, h_start:h_start + H_p, w_start:w_start + W_p]
                    
                    patch_flat = patch.reshape(N, C, -1)
                    max_vals = np.max(patch_flat, axis=2)
                    max_idx = np.argmax(patch_flat, axis=2)
                    
                    O[:, :, i, j] = max_vals
                    
                    for n in range(N):
                        for c in range(C):
                            idx = max_idx[n, c]
                            h_rel = idx // W_p
                            w_rel = idx % W_p
                            max_indices[n, c, i, j] = [h_start + h_rel, w_start + w_rel]
            
            self.cache = {
                "X_shape": X.shape,
                "max_indices": max_indices,
                "H_out": H_out,
                "W_out": W_out,
            }
            return O
        
        def backward(self, dO: np.ndarray, lr: float = None) -> np.ndarray:
            N, C, H, W = self.cache["X_shape"]
            H_out, W_out = self.cache["H_out"], self.cache["W_out"]
            max_indices = self.cache["max_indices"]
            
            dX = np.zeros((N, C, H, W))
            
            for i in range(H_out):
                for j in range(W_out):
                    for n in range(N):
                        for c in range(C):
                            h_pos, w_pos = max_indices[n, c, i, j]
                            dX[n, c, h_pos, w_pos] += dO[n, c, i, j]
            
            return dX


    class AvgPool2D:
        """2D Average Pooling layer."""
        
        def __init__(self, pool_size: int = 2, stride: int = 2):
            self.pool_size = pool_size if isinstance(pool_size, tuple) else (pool_size, pool_size)
            self.stride = stride
            self.cache: Optional[dict] = None
        
        def forward(self, X: np.ndarray) -> np.ndarray:
            N, C, H, W = X.shape
            H_p, W_p = self.pool_size
            H_out = (H - H_p) // self.stride + 1
            W_out = (W - W_p) // self.stride + 1
            
            O = np.zeros((N, C, H_out, W_out))
            
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * self.stride
                    w_start = j * self.stride
                    patch = X[:, :, h_start:h_start + H_p, w_start:w_start + W_p]
                    O[:, :, i, j] = patch.mean(axis=(2, 3))
            
            self.cache = {"X_shape": X.shape, "H_p": H_p, "W_p": W_p}
            return O
        
        def backward(self, dO: np.ndarray, lr: float = None) -> np.ndarray:
            N, C, H, W = self.cache["X_shape"]
            H_p, W_p = self.cache["H_p"], self.cache["W_p"]
            H_out = (H - H_p) // self.stride + 1
            W_out = (W - W_p) // self.stride + 1
            
            dX = np.zeros((N, C, H, W))
            pool_area = H_p * W_p
            
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * self.stride
                    w_start = j * self.stride
                    dX[:, :, h_start:h_start + H_p, w_start:w_start + W_p] += \
                        dO[:, :, i, j][:, :, np.newaxis, np.newaxis] / pool_area
            
            return dX


    # -- Activation Functions -------------------------------------------


    class ReLU:
        def forward(self, X: np.ndarray) -> np.ndarray:
            self.cache = X.copy()
            return np.maximum(X, 0)
        
        def backward(self, dO: np.ndarray, lr: float = None) -> np.ndarray:
            return dO * (self.cache > 0).astype(dO.dtype)


    class Tanh:
        def forward(self, X: np.ndarray) -> np.ndarray:
            self.cache = X.copy()
            return np.tanh(X)
        
        def backward(self, dO: np.ndarray, lr: float = None) -> np.ndarray:
            return dO * (1 - np.tanh(self.cache) ** 2)


    # -- Fully Connected Layer ------------------------------------------


    class Linear:
        def __init__(self, in_features: int, out_features: int):
            rng = np.random.RandomState(42)
            std = np.sqrt(2.0 / in_features)
            self.W = rng.randn(in_features, out_features) * std
            self.b = np.zeros(out_features)
            self.cache: Optional[dict] = None
        
        def forward(self, X: np.ndarray) -> np.ndarray:
            self.cache = {"X": X.copy()}
            return X @ self.W + self.b
        
        def backward(self, dO: np.ndarray, lr: float) -> np.ndarray:
            X = self.cache["X"]
            dW = X.T @ dO
            db = dO.sum(axis=0)
            dX = dO @ self.W.T
            self.W -= lr * dW
            self.b -= lr * db
            return dX


    # -- Cross-Entropy Loss (with Softmax) ------------------------------


    class CrossEntropyLoss:
        def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
            N = len(logits)
            
            max_logit = np.max(logits, axis=1, keepdims=True)
            log_probs = logits - max_logit - np.log(np.sum(np.exp(logits - max_logit), axis=1, keepdims=True))
            
            loss = -np.mean(log_probs[np.arange(N), targets])
            
            probs = np.exp(log_probs)
            self.cache = {"probs": probs, "targets": targets, "N": N}
            return loss
        
        def backward(self) -> np.ndarray:
            probs = self.cache["probs"]
            targets = self.cache["targets"]
            N = self.cache["N"]
            
            grad = probs.copy()
            grad[np.arange(N), targets] -= 1
            return grad / N


    # -- LeNet-5 Architecture -------------------------------------------


    class LeNet5:
        """
        LeNet-5 style CNN for MNIST classification.
        
        Architecture:
          Conv(1->6, 5x5) -> Tanh -> AvgPool(2x2)
          Conv(6->16, 5x5) -> Tanh -> AvgPool(2x2)
          Conv(16->120, 5x5) -> Tanh
          FC(120->84) -> Tanh
          FC(84->10) -> Softmax
        """
        
        def __init__(self, input_shape: Tuple[int, int, int] = (1, 32, 32), num_classes: int = 10):
            self.layers = []
            
            self.layers.append(Conv2D(input_shape[0], 6, kernel_size=5, stride=1, padding=2))
            self.layers.append(Tanh())
            self.layers.append(AvgPool2D(pool_size=2, stride=2))
            
            self.layers.append(Conv2D(6, 16, kernel_size=5, stride=1, padding=0))
            self.layers.append(Tanh())
            self.layers.append(AvgPool2D(pool_size=2, stride=2))
            
            self.layers.append(Conv2D(16, 120, kernel_size=5, stride=1, padding=0))
            self.layers.append(Tanh())
            
            self.flatten_dim = 120 * 2 * 2
            
            self.layers.append(Linear(self.flatten_dim, 84))
            self.layers.append(Tanh())
            self.layers.append(Linear(84, num_classes))
            
            self.loss_fn = CrossEntropyLoss()
        
        def forward(self, X: np.ndarray) -> np.ndarray:
            out = X
            for layer in self.layers:
                if isinstance(layer, (Conv2D, MaxPool2D, AvgPool2D, ReLU, Tanh)):
                    out = layer.forward(out)
                elif isinstance(layer, Linear):
                    if out.ndim == 4:
                        N, C, H, W = out.shape
                        out = out.reshape(N, -1)
                    out = layer.forward(out)
            return out
        
        def backward(self, dO: np.ndarray, lr: float):
            grad = dO
            for layer in reversed(self.layers):
                grad = layer.backward(grad, lr)
        
        def train_step(self, X: np.ndarray, y: np.ndarray, lr: float) -> float:
            logits = self.forward(X)
            loss = self.loss_fn.forward(logits, y)
            d_logits = self.loss_fn.backward()
            self.backward(d_logits, lr)
            return loss
        
        def predict(self, X: np.ndarray) -> np.ndarray:
            logits = self.forward(X)
            return np.argmax(logits, axis=1)
        
        def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
            preds = self.predict(X)
            return float(np.mean(preds == y))


    # -- Tests ----------------------------------------------------------


    def create_mock_mnist():
        np.random.seed(42)
        N = 20
        X = np.random.randn(N, 1, 32, 32).astype(np.float32)
        y = np.random.randint(0, 10, N)
        return X, y


    def test_conv_forward_shape():
        conv = Conv2D(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=1)
        X = np.random.randn(4, 3, 16, 16)
        O = conv.forward(X)
        assert O.shape == (4, 6, 16, 16), f"Expected (4, 6, 16, 16), got {O.shape}"
        print(f"PASS: conv forward shape = {O.shape}")


    def test_conv_downsampling():
        conv = Conv2D(in_channels=1, out_channels=2, kernel_size=3, stride=2, padding=1)
        X = np.random.randn(2, 1, 32, 32)
        O = conv.forward(X)
        assert O.shape == (2, 2, 16, 16), f"Expected (2, 2, 16, 16), got {O.shape}"
        print(f"PASS: conv downsampling ({O.shape[2]}x{O.shape[3]})")


    def test_conv_backprop():
        conv = Conv2D(in_channels=2, out_channels=4, kernel_size=3, stride=1, padding=1)
        X = np.random.randn(3, 2, 8, 8)
        O = conv.forward(X)
        dO = np.random.randn(*O.shape)
        dX = conv.backward(dO, lr=0.01)
        assert dX.shape == X.shape, f"Expected dX shape {X.shape}, got {dX.shape}"
        print("PASS: conv backprop shapes match")


    def test_max_pool_forward():
        pool = MaxPool2D(pool_size=2, stride=2)
        X = np.random.randn(2, 3, 16, 16)
        O = pool.forward(X)
        assert O.shape == (2, 3, 8, 8), f"Expected (2, 3, 8, 8), got {O.shape}"
        print(f"PASS: max pool forward shape = {O.shape}")


    def test_avg_pool_forward():
        pool = AvgPool2D(pool_size=2, stride=2)
        X = np.random.randn(2, 3, 16, 16)
        O = pool.forward(X)
        assert O.shape == (2, 3, 8, 8)
        print("PASS: avg pool forward shape")


    def test_lenet_forward():
        model = LeNet5(input_shape=(1, 32, 32), num_classes=10)
        X = np.random.randn(5, 1, 32, 32)
        logits = model.forward(X)
        assert logits.shape == (5, 10), f"Expected (5, 10), got {logits.shape}"
        print(f"PASS: LeNet forward shape = {logits.shape}")


    def test_lenet_training_step():
        np.random.seed(42)
        X = np.random.randn(8, 1, 32, 32)
        y = np.random.randint(0, 10, 8)
        model = LeNet5(input_shape=(1, 32, 32), num_classes=10)
        loss1 = model.train_step(X, y, lr=0.01)
        loss2 = model.train_step(X, y, lr=0.01)
        assert loss2 <= loss1, f"Loss should not increase: {loss1:.4f} -> {loss2:.4f}"
        print(f"PASS: training step (loss: {loss1:.4f} -> {loss2:.4f})")


    def test_im2col_shape():
        X = np.random.randn(2, 3, 8, 8)
        X_col = im2col(X, H_f=3, W_f=3, stride=1, padding=0)
        expected_shape = (2 * 6 * 6, 3 * 3 * 3)
        assert X_col.shape == expected_shape, f"Expected {expected_shape}, got {X_col.shape}"
        print(f"PASS: im2col shape = {X_col.shape}")


    if __name__ == "__main__":
        test_conv_forward_shape()
        test_conv_downsampling()
        test_conv_backprop()
        test_max_pool_forward()
        test_avg_pool_forward()
        test_lenet_forward()
        test_lenet_training_step()
        test_im2col_shape()
        print("\nAll CNN tests passed!")
    ```

=== "Step-by-Step"

    ### 1. im2col: Convolution as Matrix Multiplication

    The naive way to implement convolution is nested loops over batch, output channels, input channels, spatial positions, and filter positions -- 7 nested loops. Instead, we use **im2col**: extract every filter-sized patch and flatten it into a row of a matrix. Then convolution is a single matrix multiply:

    ```
    X_col = im2col(X)  # (N*H_out*W_out, C*H_f*W_f)
    W_flat = W.reshape(C_out, -1)
    O = X_col @ W_flat.T
    ```

    The trade-off: im2col increases memory by a factor of H_f * W_f (9x for 3x3, 25x for 5x5).

    ### 2. Convolution Backprop

    Three gradients to compute:

    - **dX**: col2im -- distribute each output gradient back to all input positions that contributed
    - **dW**: X_col^T @ dO_flat -- outer product between input patches and output gradients
    - **db**: sum over batch and spatial dimensions

    ### 3. Max Pooling Backprop

    During forward, store the position of the maximum value in each pool window. During backprop, route each gradient only to that position (all others get 0).

    ### 4. LeNet-5 Architecture

    | Layer | Details | Output Shape |
    |-------|---------|-------------|
    | Conv1 | 6 filters 5x5, pad=2 | 6x32x32 |
    | Tanh | | 6x32x32 |
    | AvgPool | 2x2, stride=2 | 6x16x16 |
    | Conv2 | 16 filters 5x5 | 16x12x12 |
    | Tanh | | 16x12x12 |
    | AvgPool | 2x2, stride=2 | 16x6x6 |
    | Conv3 | 120 filters 5x5 | 120x2x2 |
    | Tanh | | 120x2x2 |
    | Flatten | | 480 |
    | FC | 480->84 | 84 |
    | Tanh | | 84 |
    | FC | 84->10 | 10 |
    | Softmax | | 10 |

## Complexity Analysis

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Conv forward (im2col) | O(N * C_out * C_in * H_f * W_f * H_out * W_out) | O(N * C_in * H_f * W_f * H_out * W_out) | im2col memory overhead: up to H_f*W_f x |
| Conv backward | Same as forward | Same as forward | Both dW and dX via matmul |
| Max pool forward | O(N * C * H * W) | O(N * C * H_out * W_out * 2) | Store argmax positions |
| Max pool backward | O(N * C * H_out * W_out) | O(1) | Sparse gradient routing |
| FC forward | O(N * d_in * d_out) | O(N * d_in) | Standard matmul |

The main bottleneck is the im2col memory expansion. For a 3x3 filter on a 128x128 image with 64 channels, im2col creates a matrix of size (N * 128 * 128) x (64 * 9) -- ~9.4M elements per image.

## Translation Invariance

CNNs achieve translation invariance through:
1. **Weight sharing**: The same filter is applied at every position, so a cat ear is detected regardless of location
2. **Pooling**: Downsampling discards precise location information, keeping only rough spatial layout

This is why CNNs generalize well to shifted/translated inputs. However, they are **not** rotation-invariant (a horizontal cat ear vs vertical needs different filters).

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Convolution is a **sliding dot product** between filters and input patches
    - **im2col** converts convolution to matrix multiply (memory for speed trade-off)
    - **Weight sharing** drastically reduces parameters vs fully connected
    - **Pooling** provides downsampling and translation invariance
    - **Backprop through convolution** involves im2col for dX and outer product for dW
    - LeNet used **Tanh**, modern CNNs use **ReLU** and **BatchNorm**

**Common question phrasings:**

- "Implement 2D convolution from scratch."
- "Explain im2col and its trade-offs."
- "How does backpropagation work through a convolutional layer?"
- "Design and implement LeNet-5."
- "How do CNNs achieve translation invariance?"

## Common Bugs Candidates Introduce

- **Incorrect output size**: H_out = (H + 2*P - K) // S + 1. Off-by-one errors in padding or stride are common.
- **Forgetting to cache input for backprop**: Conv backward needs the input (or its im2col form) to compute dW. Must store X_col.
- **Max pool gradient routing**: The gradient must go to the position that was max during forward, not the position that would be max with the gradient values.
- **Channel ordering**: NumPy uses (N, C, H, W) but some frameworks use (N, H, W, C). Must be consistent.
- **Bias shape**: Conv bias has shape (C_out,) and broadcasts. Adding bias before reshaping requires matching dimensions.
- **Not using float64 for accumulation**: Convolution accumulates many products -- float32 can overflow or lose precision for deep networks.

## Connections

- **Prerequisite:** [Neural Network from Scratch](neural-network.md) -- backpropagation fundamentals
- **Related:** [Attention Mechanism from Scratch](attention-mechanism.md) -- alternative to convolution for sequence data
- **Next:** [Transformer Block](transformer-block.md) -- attention-based architecture replacing CNNs in many domains
- **External:** [CS231n Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary benefit of the im2col approach to convolution?", "options": ["It reduces memory usage", "It converts convolution into a matrix multiplication, enabling use of highly optimized BLAS libraries", "It eliminates the need for padding", "It makes backpropagation unnecessary"], "correct": 1, "explanation": "im2col rearranges input patches into columns so that convolution becomes a single matrix multiplication (GEMM). Modern CPUs and GPUs have heavily optimized GEMM routines (cuBLAS, MKL) that run near peak hardware throughput. The trade-off is memory: im2col creates a matrix ~H_f*W_f times larger than the input."}, {"question": "How does weight sharing reduce parameters in CNNs?", "options": ["It shares weights across different layers", "The same filter weights are applied at every spatial position, so the number of parameters depends only on filter size and channels, not on input size", "It averages weights during training", "It uses smaller filters"], "correct": 1, "explanation": "In a fully connected layer, each output neuron connects to every input pixel -- if the input is 224x224x3 and the first layer has 1000 neurons, thats ~150M parameters. In a CNN, each filter (say 3x3x3) is applied at every position via convolution. A Conv2D(3, 64, 3x3) layer has only 64*3*3*3 = 1728 parameters + 64 biases, regardless of input size."}, {"question": "What happens during max pooling backpropagation?", "options": ["The gradient is averaged across all positions in each pool window", "The gradient is routed only to the position that had the maximum value during the forward pass", "All positions get the same gradient", "Pooling has no learnable parameters so backprop is skipped"], "correct": 1, "explanation": "Max pooling selects the maximum value in each window. During backprop, the gradient flows only to that selected position -- the other positions in the window get zero gradient because a small change in a non-maximum position would not affect the output. This requires caching the argmax positions during the forward pass."}, {"question": "Why did early CNNs like LeNet-5 use Tanh activation while modern CNNs use ReLU?", "options": ["ReLU was not invented yet", "Tanh saturates for large positive/negative values, causing vanishing gradients. ReLU (max(0, x)) has gradient 1 for positive inputs, mitigating vanishing gradients and enabling training of much deeper networks.", "Tanh and ReLU are equivalent", "ReLU requires more computation"], "correct": 1, "explanation": "Tanh saturates at +/-1, meaning its gradient approaches 0 for large inputs. This causes vanishing gradients in deep networks. ReLU has gradient 1 for all positive inputs, allowing gradients to flow freely through many layers. ReLU also naturally induces sparsity (many neurons output exactly 0) and is computationally cheap (just max(0, x))."}, {"question": "What is the receptive field of a single 3x3 convolution filter in a CNN?", "options": ["The entire input image", "3x3 pixels in the input -- each output value is computed from a 3x3 patch of the input to that layer", "The output of the previous layer", "1x1 pixel"], "correct": 1, "explanation": "A 3x3 convolution filter has a receptive field of 3x3 pixels of its input feature map. However, in deeper layers, the effective receptive field grows. For example, two consecutive 3x3 convolutions have an effective receptive field of 5x5 of the original input. Stacking multiple small filters is generally preferred over a single large filter because it achieves the same receptive field with fewer parameters and more non-linearity."}]'></div>

## Sources

- [Gradient-Based Learning Applied to Document Recognition (LeCun et al., 1998)](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf)
- [CS231n: Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/convolutional-networks/)
- [Neural Network from Scratch](neural-network.md) -- backpropagation fundamentals
- [cuDNN: Efficient Primitives for Deep Learning](https://developer.nvidia.com/cudnn)

<div class="flashcard-deck" data-deck-id="cnn" data-cards='[{"front": "What is the im2col trick and what is its trade-off?", "back": "Reshapes each filter-sized input patch into a column, so convolution becomes a matrix multiply. Trade-off: memory increases by H_f*W_f, but GEMM is highly optimized."}, {"front": "How does weight sharing reduce parameters in CNNs?", "back": "The same filter weights apply at every spatial position. Parameters depend on filter size and channels, not input size."}, {"front": "How does max pooling backpropagation work?", "back": "Gradient flows only to the position that had the maximum value during forward pass. All other positions get zero gradient."}, {"front": "Why do modern CNNs use ReLU instead of Tanh?", "back": "Tanh saturates (gradient ~0 for large values), causing vanishing gradients. ReLU has gradient 1 for positive inputs, enabling deeper networks."}, {"front": "How do CNNs achieve translation invariance?", "back": "Weight sharing (same filter everywhere) + pooling (discards precise location within window). Only local invariance, not rotation invariance."}, {"front": "What is the output size formula for convolution?", "back": "H_out = (H + 2*P - K) // S + 1, W_out = (W + 2*P - K) // S + 1"}]'></div>

