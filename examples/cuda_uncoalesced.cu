// Anti-pattern: column-major access on a row-major array → uncoalesced global reads.
// Also: missing __syncthreads before shared-memory read; block dim not a multiple of warp size.

__global__ void transpose_bad(const float* in, float* out, int N) {
    __shared__ float tile[17][17];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Uncoalesced: threads in a warp read down a column of a row-major array.
    if (row < N && col < N) {
        tile[threadIdx.x][threadIdx.y] = in[col * N + row];
    }

    // Missing __syncthreads() here before the read below.
    if (row < N && col < N) {
        out[row * N + col] = tile[threadIdx.y][threadIdx.x];
    }
}

void launch(const float* in, float* out, int N) {
    // Block 17x17 — not a warp multiple, hurts occupancy.
    dim3 block(17, 17);
    dim3 grid((N + 16) / 17, (N + 16) / 17);
    transpose_bad<<<grid, block>>>(in, out, N);
}
