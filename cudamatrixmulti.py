import torch

# create matrices on GPU
A = torch.tensor([[1, 2],
                  [3, 4]], device="cuda")

B = torch.tensor([[5, 6],
                  [7, 8]], device="cuda")

# matrix multiplication
C = torch.matmul(A, B)

print(C)



#mpi matrix multiplication using numba
from numba import cuda
import numpy as np

@cuda.jit
def matmul(A, B, C):
    row = cuda.threadIdx.y
    col = cuda.threadIdx.x

    sum = 0
    for k in range(A.shape[1]):
        sum += A[row][k] * B[k][col]

    C[row][col] = sum

# Input matrices
A = np.array([[1,2],
              [3,4]])

B = np.array([[5,6],
              [7,8]])

C = np.zeros((2,2))

# Copy to GPU
d_A = cuda.to_device(A)
d_B = cuda.to_device(B)
d_C = cuda.device_array((2,2))

# Launch kernel (1 block, 2x2 threads)
matmul[(1,1), (2,2)](d_A, d_B, d_C)

# Copy result back
C = d_C.copy_to_host()

print(C)
